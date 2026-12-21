/**
 * @file imu_interval.cpp
 * @brief Extract an IMU interval with samples interpolated to the requested endpoints.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
std::vector<ImuSample> ExtractImuInterval(
    const std::vector<ImuSample>& samples, TimeNs begin, TimeNs end, TimeNs max_gap_ns) {
    if (begin < 0 || begin >= end || max_gap_ns <= 0 || samples.size() < 2)
        throw std::runtime_error("invalid IMU interval request");
    TimeNs previous = -1;
    for (const auto& sample : samples) {
        if (sample.time_ns <= previous || !sample.angular_velocity.allFinite() ||
            !sample.acceleration.allFinite())
            throw std::runtime_error("invalid or unordered IMU samples");
        previous = sample.time_ns;
    }
    if (begin < samples.front().time_ns || end > samples.back().time_ns)
        throw std::runtime_error("IMU samples do not bracket interval");
    for (std::size_t i = 1; i < samples.size(); ++i)
        if (samples[i - 1].time_ns < end && samples[i].time_ns > begin &&
            samples[i].time_ns - samples[i - 1].time_ns > max_gap_ns)
            throw std::runtime_error("IMU sampling gap exceeds limit");
    auto at = [&](TimeNs time) -> ImuSample {
        const auto hi = std::lower_bound(samples.begin(), samples.end(), time,
            [](const ImuSample& sample, TimeNs time_ns) { return sample.time_ns < time_ns; });
        if (hi->time_ns == time)
            return *hi;
        const auto& lo = *(hi - 1);
        const double alpha =
            static_cast<double>(time - lo.time_ns) / static_cast<double>(hi->time_ns - lo.time_ns);
        return {time, (1 - alpha) * lo.angular_velocity + alpha * hi->angular_velocity,
            (1 - alpha) * lo.acceleration + alpha * hi->acceleration};
    };
    std::vector<ImuSample> interval{at(begin)};
    for (const auto& sample : samples)
        if (sample.time_ns > begin && sample.time_ns < end)
            interval.push_back(sample);
    interval.push_back(at(end));
    return interval;
}
}  // namespace vio
