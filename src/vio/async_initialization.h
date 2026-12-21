/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * @file async_initialization.h
 * @brief Epoch-cancelled, bounded initialization worker.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ASYNC_INITIALIZATION_H
#define ASYNC_INITIALIZATION_H
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>

namespace vio {
class OnlineEstimator;
struct OnlineResult;
struct FrontendFrameCompletion;

struct InitializationCompletion {
    InitializationCompletion();
    ~InitializationCompletion();
    InitializationCompletion(InitializationCompletion&&) noexcept;
    InitializationCompletion& operator=(InitializationCompletion&&) noexcept;
    std::uint64_t epoch = 0;
    std::int64_t timestamp_ns = 0;
    // Worker-owned steady-clock diagnostics, never sensor timestamps or policy inputs.
    std::int64_t queued_monotonic_ns = 0, started_monotonic_ns = 0;
    std::int64_t completed_monotonic_ns = 0;
    std::unique_ptr<OnlineEstimator> estimator;
    std::unique_ptr<OnlineResult> result;
    // Optional real stereo task paired with this exact estimator snapshot.
    bool prepared_stereo = false;
    std::unique_ptr<FrontendFrameCompletion> frontend;
    std::exception_ptr error;
};

class AsyncInitialization {
public:
    using Task = std::function<InitializationCompletion()>;
    AsyncInitialization();
    ~AsyncInitialization();
    AsyncInitialization(const AsyncInitialization&) = delete;
    AsyncInitialization& operator=(const AsyncInitialization&) = delete;
    /** Submit one value-owned task. Reject duplicate work for the current epoch.
     * Tasks must not access caller-owned mutable state and must eventually return.
     * Submission, reset and retrieval do not wait for task execution.
     */
    void Submit(std::uint64_t epoch, Task task);
    // Advance epoch and discard queued/results from the previous epoch. The
    // running task finishes privately; its completion will never be published.
    void Reset(std::uint64_t epoch);
    std::unique_ptr<InitializationCompletion> Take();
    bool HasPending() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace vio
#endif  // ASYNC_INITIALIZATION_H
