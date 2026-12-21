/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file async_initialization.cpp
 * @brief Single-worker initialization ownership and epoch cancellation.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/async_initialization.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "vio/backend_affinity.h"
#include "vio/frontend.h"
#include "vio/online.h"

namespace vio {
namespace {
std::int64_t MonotonicNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

InitializationCompletion::InitializationCompletion() = default;
InitializationCompletion::~InitializationCompletion() = default;
InitializationCompletion::InitializationCompletion(InitializationCompletion&&) noexcept = default;
InitializationCompletion& InitializationCompletion::operator=(
    InitializationCompletion&&) noexcept = default;

struct AsyncInitialization::Impl {
    struct Job {
        std::uint64_t epoch;
        Task task;
        std::int64_t queued_monotonic_ns;
    };

    mutable std::mutex mutex_;
    std::condition_variable condition_;
    std::optional<Job> queued_;
    std::unique_ptr<InitializationCompletion> completed_;
    std::uint64_t epoch_ = 0, running_epoch_ = 0;
    bool running_ = false, stopping_ = false;
    std::thread worker_;

    Impl() : worker_([this] { RunWorker(); }) {}

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            queued_.reset();
            completed_.reset();
        }
        condition_.notify_all();
        worker_.join();
    }

    void RunWorker() {
        ConfigureBackendAffinity("vio_sba");
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [&] { return stopping_ || queued_.has_value(); });
                if (stopping_)
                    return;
                job = std::move(*queued_);
                queued_.reset();
                running_ = true;
                running_epoch_ = job.epoch;
            }
            const auto started_monotonic_ns = MonotonicNs();
            auto result = std::make_unique<InitializationCompletion>();
            try {
                *result = job.task();
            } catch (...) {
                result->error = std::current_exception();
            }
            result->epoch = job.epoch;
            result->queued_monotonic_ns = job.queued_monotonic_ns;
            result->started_monotonic_ns = started_monotonic_ns;
            result->completed_monotonic_ns = MonotonicNs();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                running_ = false;
                if (!stopping_ && job.epoch == epoch_)
                    completed_ = std::move(result);
            }
            condition_.notify_all();
        }
    }
};

AsyncInitialization::AsyncInitialization() : impl_(std::make_unique<Impl>()) {}

AsyncInitialization::~AsyncInitialization() = default;

void AsyncInitialization::Submit(std::uint64_t epoch, Task task) {
    if (!task)
        throw std::runtime_error("empty initialization task");
    {
        std::lock_guard<std::mutex> lock(impl_->mutex_);
        if (epoch != impl_->epoch_ || impl_->stopping_ || impl_->queued_ || impl_->completed_ ||
            (impl_->running_ && impl_->running_epoch_ == epoch))
            throw std::runtime_error("initialization epoch already occupied or stale");
        impl_->queued_ = Impl::Job{epoch, std::move(task), MonotonicNs()};
    }
    impl_->condition_.notify_all();
}

void AsyncInitialization::Reset(std::uint64_t epoch) {
    {
        std::lock_guard<std::mutex> lock(impl_->mutex_);
        if (epoch <= impl_->epoch_)
            throw std::runtime_error("initialization epoch must increase");
        impl_->epoch_ = epoch;
        impl_->queued_.reset();
        impl_->completed_.reset();
    }
    impl_->condition_.notify_all();
}

std::unique_ptr<InitializationCompletion> AsyncInitialization::Take() {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    return std::move(impl_->completed_);
}

bool AsyncInitialization::HasPending() const {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    return impl_->queued_.has_value() || impl_->completed_ ||
        (impl_->running_ && impl_->running_epoch_ == impl_->epoch_);
}
}  // namespace vio
