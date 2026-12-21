/**
 * @file runtime_metrics.cpp
 * @brief Summarize stage timings and counters for diagnostic output.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "vio/runtime_metrics.h"

#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace vio {
namespace {
double WallMs(RuntimeStamp begin, RuntimeStamp end) {
    return std::chrono::duration<double, std::milli>(end.wall - begin.wall).count();
}

double CpuMs(RuntimeStamp begin, RuntimeStamp end) {
    return 1000.0 * static_cast<double>(end.cpu - begin.cpu) / CLOCKS_PER_SEC;
}

double Quantile(std::vector<double> sorted, double quantile) {
    if (sorted.empty())
        return 0;
    std::sort(sorted.begin(), sorted.end());
    return sorted[static_cast<std::size_t>(std::ceil(quantile * sorted.size())) - 1];
}
}  // namespace

RuntimeStamp RuntimeNow() {
    RuntimeStamp stamp{std::chrono::steady_clock::now(), std::clock()};
    if (stamp.cpu == static_cast<std::clock_t>(-1))
        throw std::runtime_error("process CPU clock unavailable");
    return stamp;
}

RuntimeMetrics::RuntimeMetrics() : start_(RuntimeNow()) {}

void RuntimeMetrics::Observe(RuntimeStamp begin, RuntimeStamp compute_begin,
    RuntimeStamp compute_end, RuntimeStamp output_end, bool fused) {
    FrameTiming timing{WallMs(compute_begin, compute_end), CpuMs(compute_begin, compute_end),
        WallMs(begin, output_end), fused};
    if (begin.wall < start_.wall || compute_begin.wall < begin.wall ||
        compute_end.wall < compute_begin.wall || output_end.wall < compute_end.wall ||
        timing.compute_cpu_ms < 0 || !std::isfinite(timing.compute_ms) ||
        !std::isfinite(timing.compute_cpu_ms) || !std::isfinite(timing.pipeline_ms))
        throw std::runtime_error("invalid runtime timing interval");
    frames_.push_back(timing);
}

void RuntimeMetrics::WriteMetrics(
    std::ostream& output, bool complete, std::size_t input_frames) const {
    const auto end = RuntimeNow();
    const double elapsed = WallMs(start_, end), cpu = CpuMs(start_, end);
    if (complete && frames_.size() != input_frames)
        throw std::runtime_error("complete runtime metrics require full frame coverage");
    double compute = 0, compute_cpu = 0, fused_compute = 0;
    std::size_t fused = 0;
    std::vector<double> compute_samples, pipeline_samples, fused_samples;
    for (const auto& frame : frames_) {
        compute += frame.compute_ms;
        compute_cpu += frame.compute_cpu_ms;
        compute_samples.push_back(frame.compute_ms);
        pipeline_samples.push_back(frame.pipeline_ms);
        if (frame.fused_update) {
            ++fused;
            fused_compute += frame.compute_ms;
            fused_samples.push_back(frame.compute_ms);
        }
    }
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0)
        throw std::runtime_error("cannot read process peak RSS");
    auto ratio = [](double numerator, double denominator) {
        return denominator > 0 ? numerator / denominator : 0.0;
    };
    const auto old_flags = output.flags();
    const auto old_precision = output.precision();
    output << std::setprecision(17)
            << "{\"scope\":\"playback_process\",\"complete\":" << (complete ? "true" : "false")
            << ",\"input_frames\":" << input_frames << ",\"completed_frames\":" << frames_.size()
            << ",\"fused_updates\":" << fused << ",\"process_wall_ms\":" << elapsed
            << ",\"process_cpu_ms\":" << cpu << ",\"compute_ms\":" << compute
            << ",\"compute_cpu_ms\":" << compute_cpu
            << ",\"compute_fps\":" << ratio(1000.0 * frames_.size(), compute)
            << ",\"end_to_end_fps\":" << ratio(1000.0 * frames_.size(), elapsed)
            << ",\"fused_compute_fps\":" << ratio(1000.0 * fused, fused_compute)
            << ",\"cpu_ms_per_frame\":" << ratio(cpu, frames_.size())
            << ",\"compute_cpu_ms_per_frame\":" << ratio(compute_cpu, frames_.size())
            << ",\"core_eq\":" << ratio(cpu, elapsed)
            << ",\"compute_core_eq\":" << ratio(compute_cpu, compute)
            << ",\"peak_rss_bytes\":" << usage.ru_maxrss * 1024LL
            << ",\"compute_p50_ms\":" << Quantile(compute_samples, .5)
            << ",\"compute_p95_ms\":" << Quantile(compute_samples, .95)
            << ",\"compute_p99_ms\":" << Quantile(compute_samples, .99)
            << ",\"fused_compute_p95_ms\":" << Quantile(fused_samples, .95)
            << ",\"pipeline_p95_ms\":" << Quantile(pipeline_samples, .95)
            << ",\"pipeline_p99_ms\":" << Quantile(pipeline_samples, .99)
            << ",\"sensor_to_pose_latency_measured\":false,\"performance_acceptance\":false}";
    output.flags(old_flags);
    output.precision(old_precision);
}
}  // namespace vio
