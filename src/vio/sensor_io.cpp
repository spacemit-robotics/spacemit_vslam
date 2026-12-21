/**
 * @file sensor_io.cpp
 * @brief Parse EuRoC camera and IMU records and read or write TUM trajectories.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>  // NOLINT(build/c++17): This target requires C++17.
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "vio/foundation.h"

namespace vio {
namespace {
std::string Trim(const std::string& text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    return start == std::string::npos
        ? ""
        : text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
}

TimeNs ParseNanoseconds(const std::string& text) {
    TimeNs value;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() || value < 0)
        throw std::runtime_error("invalid nonnegative nanosecond timestamp: " + text);
    return value;
}

template <typename T>
void RequireIncreasingTime(const std::vector<T>& values, TimeNs time) {
    if (!values.empty() && time <= values.back().time_ns)
        throw std::runtime_error("timestamps must be strictly increasing");
}

template <typename Fn>
void ReadLines(std::istream& input, Fn consume) {
    std::string line;
    std::size_t number = 0;
    while (std::getline(input, line)) {
        ++number;
        line = Trim(line);
        if (line.empty() || line[0] == '#')
            continue;
        try {
            consume(line);
        } catch (const std::exception& error) {
            throw std::runtime_error("line " + std::to_string(number) + ": " + error.what());
        }
    }
    if (input.bad())
        throw std::runtime_error("input read failure");
}

void RequireEndOfRow(std::istringstream& row) {
    std::string extra;
    if (row >> extra)
        throw std::runtime_error("unexpected extra column");
}
}  // namespace

TimeNs ParseSeconds(const std::string& value) {
    if (value.empty())
        throw std::runtime_error("empty timestamp");
    const auto dot = value.find('.');
    const std::string whole = value.substr(0, dot);
    const TimeNs seconds = ParseNanoseconds(whole);
    std::string fraction = dot == std::string::npos ? "" : value.substr(dot + 1);
    if ((dot != std::string::npos && fraction.empty()) || fraction.size() > 9)
        throw std::runtime_error("timestamp needs 1..9 fractional digits");
    for (const char digit : fraction)
        if (digit < '0' || digit > '9')
            throw std::runtime_error("invalid fractional timestamp");
    fraction.append(9 - fraction.size(), '0');
    const TimeNs nanos = ParseNanoseconds(fraction);
    const auto limit = std::numeric_limits<TimeNs>::max();
    if (seconds > (limit - nanos) / 1000000000LL)
        throw std::runtime_error("timestamp overflow");
    return seconds * 1000000000LL + nanos;
}

std::string FormatSeconds(TimeNs time) {
    if (time < 0)
        throw std::runtime_error("negative timestamp");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << time / 1000000000LL << '.' << std::setw(9) << std::setfill('0') << time % 1000000000LL;
    return out.str();
}

std::vector<PoseSample> ReadTum(std::istream& input) {
    std::vector<PoseSample> poses;
    ReadLines(input, [&](const std::string& line) {
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        PoseSample pose;
        std::string time;
        double x, y, z, w;
        if (!(row >> time >> pose.position.x() >> pose.position.y() >> pose.position.z() >> x >>
                y >> z >> w))
            throw std::runtime_error("expected timestamp tx ty tz qx qy qz qw");
        RequireEndOfRow(row);
        pose.time_ns = ParseSeconds(time);
        pose.orientation = Eigen::Quaterniond(w, x, y, z);
        if (!pose.position.allFinite() || !pose.orientation.coeffs().allFinite() ||
            std::abs(pose.orientation.norm() - 1.0) > 1e-3)
            throw std::runtime_error("nonfinite pose or nonunit quaternion");
        pose.orientation.normalize();
        RequireIncreasingTime(poses, pose.time_ns);
        poses.push_back(pose);
    });
    if (poses.empty())
        throw std::runtime_error("empty TUM trajectory");
    return poses;
}

void WriteTum(std::ostream& output, const std::vector<PoseSample>& poses) {
    output.imbue(std::locale::classic());
    output << std::setprecision(17);
    TimeNs previous = -1;
    for (const auto& pose : poses) {
        if (pose.time_ns <= previous || !pose.position.allFinite() ||
            !pose.orientation.coeffs().allFinite() ||
            std::abs(pose.orientation.norm() - 1.0) > 1e-3)
            throw std::runtime_error("invalid pose for TUM output");
        const auto orientation = pose.orientation.normalized();
        output << FormatSeconds(pose.time_ns) << ' ' << pose.position.x() << ' '
                << pose.position.y() << ' ' << pose.position.z() << ' ' << orientation.x() << ' '
                << orientation.y() << ' ' << orientation.z() << ' ' << orientation.w() << '\n';
        previous = pose.time_ns;
    }
    if (!output)
        throw std::runtime_error("TUM output write failure");
}

std::vector<ImuSample> ReadEurocImu(std::istream& input) {
    std::vector<ImuSample> samples;
    ReadLines(input, [&](std::string line) {
        if (std::count(line.begin(), line.end(), ',') != 6)
            throw std::runtime_error("expected 7 IMU CSV columns");
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        ImuSample sample;
        std::string time;
        if (!(row >> time >> sample.angular_velocity.x() >> sample.angular_velocity.y() >>
                sample.angular_velocity.z() >> sample.acceleration.x() >> sample.acceleration.y() >>
                sample.acceleration.z()))
            throw std::runtime_error("invalid IMU row");
        RequireEndOfRow(row);
        sample.time_ns = ParseNanoseconds(time);
        if (!sample.angular_velocity.allFinite() || !sample.acceleration.allFinite())
            throw std::runtime_error("nonfinite IMU measurement");
        RequireIncreasingTime(samples, sample.time_ns);
        samples.push_back(sample);
    });
    if (samples.empty())
        throw std::runtime_error("empty IMU stream");
    return samples;
}

std::vector<CameraSample> ReadEurocCamera(std::istream& input) {
    std::vector<CameraSample> samples;
    ReadLines(input, [&](const std::string& line) {
        const auto comma = line.find(',');
        if (comma == std::string::npos || line.find(',', comma + 1) != std::string::npos)
            throw std::runtime_error("expected timestamp,filename");
        CameraSample sample{
            ParseNanoseconds(Trim(line.substr(0, comma))), Trim(line.substr(comma + 1))};
        const std::filesystem::path path(sample.filename);
        if (path.empty() || path.is_absolute() || path.has_parent_path() ||
            sample.filename == "." || sample.filename == ".." ||
            sample.filename.find('\\') != std::string::npos)
            throw std::runtime_error("camera filename must be a basename");
        RequireIncreasingTime(samples, sample.time_ns);
        samples.push_back(sample);
    });
    if (samples.empty())
        throw std::runtime_error("empty camera stream");
    return samples;
}
}  // namespace vio
