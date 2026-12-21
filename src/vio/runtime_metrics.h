/**
 * @file runtime_metrics.h
 * @brief Summarize stage timings and counters for diagnostic output.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef RUNTIME_METRICS_H
#define RUNTIME_METRICS_H
#include <chrono>
#include <ctime>
#include <ostream>
#include <vector>

namespace vio {
struct RuntimeStamp {
    std::chrono::steady_clock::time_point wall;
    std::clock_t cpu;
};

RuntimeStamp RuntimeNow();

struct FrameTiming {
    double compute_ms = 0, compute_cpu_ms = 0, pipeline_ms = 0;
    bool fused_update = false;
};

class RuntimeMetrics {
public:
    RuntimeMetrics();
    void Observe(RuntimeStamp frame_begin, RuntimeStamp compute_begin, RuntimeStamp compute_end,
        RuntimeStamp pose_output_end, bool fused_update);
    // JSON record only; caller decides destination. All timings are playback
    // process durations, never sensor-to-pose latency or a performance pass.
    void WriteMetrics(std::ostream& output, bool complete, std::size_t input_frames) const;

private:
    RuntimeStamp start_;
    std::vector<FrameTiming> frames_;
};
}  // namespace vio

#endif  // RUNTIME_METRICS_H
