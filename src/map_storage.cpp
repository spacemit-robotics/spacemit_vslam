/**
 * @file map_storage.cpp
 * @brief Persist calibrated keyframe views and search descriptors for relocalization.
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "map_storage.h"

#include "vio/descriptor_matcher.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace spacemit_vslam::localization {
namespace {

// Both the mapping adapter and externally supplied query features use this profile.
constexpr const char* kLearnedProfile = "aliked500_las2_rectified_v1";
constexpr int kLearnedDimension = 128;
// Matches the ALIKED verification tier: L2 mutual nearest neighbour ratio.
constexpr double kLearnedRatio = 0.72;
// 1024 views of 2400 learned landmarks is the largest map the per-view validation
// below admits, so this bound matches that geometry instead of an arbitrary size.
constexpr std::uintmax_t kMaximumMapBytes = 512ULL * 1024 * 1024;

cv::Mat IsValidMatrix(const Eigen::Isometry3d& pose) {
    cv::Mat matrix(4, 4, CV_64F);
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            matrix.at<double>(row, column) = pose.matrix()(row, column);
    return matrix;
}

Eigen::Isometry3d ReadPose(const cv::FileNode& entry) {
    cv::Mat matrix;
    entry >> matrix;
    if (matrix.type() != CV_64F || matrix.rows != 4 || matrix.cols != 4 || !cv::checkRange(matrix))
        throw std::runtime_error("Invalid map pose");
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            pose.matrix()(row, column) = matrix.at<double>(row, column);
    if (!pose.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
        !(pose.linear().transpose() * pose.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-7) ||
        std::abs(pose.linear().determinant() - 1) > 1e-7)
        throw std::runtime_error("Map pose is not rigid");
    return pose;
}

cv::Mat Intrinsics(const MapCalibration& calibration) {
    const auto& intrinsics = calibration.intrinsics;
    return (cv::Mat_<double>(3, 3) << intrinsics.fx, 0, intrinsics.cx, 0, intrinsics.fy,
        intrinsics.cy, 0, 0, 1);
}

struct View {
    Eigen::Isometry3d map_from_camera;
    cv::Mat points, descriptors;
    std::vector<cv::DMatch> matches;
};

// A verified candidate carries its own support so the arbitration step can weigh
// hypotheses instead of trusting whichever one was verified first.
struct VerifiedPose {
    Eigen::Isometry3d pose;
    std::size_t inliers = 0;
};

std::optional<VerifiedPose> Verify(
    const View& view, const std::vector<cv::KeyPoint>& query, const MapCalibration& calibration) {
    std::vector<Eigen::Vector3d> points;
    std::vector<cv::Point2f> pixels;
    for (const auto& match : view.matches) {
        const auto* point = view.points.ptr<float>(match.queryIdx);
        points.emplace_back(point[0], point[1], point[2]);
        pixels.push_back(query[match.trainIdx].pt);
    }
    if (points.size() < 20)
        return std::nullopt;
    const auto motion = vio::EstimateCameraMotion(points, pixels, calibration.intrinsics);
    if (motion.inlier_indices.size() < 20 || motion.inlier_indices.size() < 0.4 * points.size())
        return std::nullopt;
    double squared_error = 0.0;
    std::set<std::pair<int, int>> cells;
    const auto& intrinsics = calibration.intrinsics;
    for (auto index : motion.inlier_indices) {
        const Eigen::Vector3d point = motion.rotation * points[index] + motion.translation;
        if (point.z() <= 0)
            return std::nullopt;
        squared_error +=
            std::pow(intrinsics.fx * point.x() / point.z() + intrinsics.cx - pixels[index].x, 2) +
            std::pow(intrinsics.fy * point.y() / point.z() + intrinsics.cy - pixels[index].y, 2);
        cells.emplace(4 * pixels[index].x / calibration.image_size.width,
            4 * pixels[index].y / calibration.image_size.height);
    }
    if (cells.size() < 4 || squared_error > 2.25 * motion.inlier_indices.size())
        return std::nullopt;
    Eigen::Isometry3d query_from_source = Eigen::Isometry3d::Identity();
    query_from_source.linear() = motion.rotation;
    query_from_source.translation() = motion.translation;
    VerifiedPose verified;
    verified.pose =
        view.map_from_camera * query_from_source.inverse() * calibration.rig_from_camera.inverse();
    verified.inliers = motion.inlier_indices.size();
    return verified;
}

}  // namespace

namespace {

// Header identity of the flat artifact. Both directions of the format live here so a
// writer and a reader cannot drift apart.
constexpr char kBinaryMagic[8] = {'V', 'S', 'M', 'A', 'P', 'B', '1', '\0'};
constexpr std::uint32_t kBinarySchema = 1;
// Schema 2 appends an optional per-view global place embedding after the descriptors.
constexpr std::uint32_t kBinarySchemaWithPlace = 2;
constexpr std::uint32_t kPlaceDimension = 512;
constexpr std::uint8_t kDescriptorFloat32 = 0;
constexpr std::uint8_t kDescriptorUint8 = 1;

void WriteDouble(std::ostream& stream, double value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void WriteUint32(std::ostream& stream, std::uint32_t value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

// Same fields as the text artifact, encoded flat. A text map costs a parse per query
// on the target, which is what bounds how dense a map can be; this removes that cost
// without changing a single geometric quantity.
void WriteMapBinary(const std::filesystem::path& staging, const std::string& revision,
    const MapCalibration& calibration,
    const std::vector<const vio::GlobalLocalizationView*>& views) {
    std::ofstream stream(staging, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot create map artifact");
    const std::string profile = kLearnedProfile;
    // Embeddings are optional: a map built without a place encoder keeps schema 1.
    std::uint32_t place_dimension = 0;
    for (const auto* view : views)
        if (!view->embedding.empty()) {
            if (view->embedding.size() != kPlaceDimension)
                throw std::runtime_error("Invalid place embedding dimension");
            place_dimension = kPlaceDimension;
            break;
        }
    if (place_dimension)
        for (const auto* view : views)
            if (view->embedding.size() != kPlaceDimension)
                throw std::runtime_error("Partial place embedding set");
    stream.write(kBinaryMagic, sizeof(kBinaryMagic));
    WriteUint32(stream, place_dimension ? kBinarySchemaWithPlace : kBinarySchema);
    WriteUint32(stream, static_cast<std::uint32_t>(calibration.image_size.width));
    WriteUint32(stream, static_cast<std::uint32_t>(calibration.image_size.height));
    WriteUint32(stream, static_cast<std::uint32_t>(profile.size()));
    WriteUint32(stream, static_cast<std::uint32_t>(revision.size()));
    WriteUint32(stream, static_cast<std::uint32_t>(views.size()));
    WriteUint32(stream, static_cast<std::uint32_t>(kLearnedDimension));
    const char descriptor_type = static_cast<char>(kDescriptorFloat32);
    stream.write(&descriptor_type, 1);
    const char padding[7] = {};
    stream.write(padding, sizeof(padding));
    if (place_dimension)
        WriteUint32(stream, place_dimension);
    WriteDouble(stream, calibration.intrinsics.baseline_m);
    const auto intrinsics = Intrinsics(calibration);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            WriteDouble(stream, intrinsics.at<double>(row, column));
    const auto rig = IsValidMatrix(calibration.rig_from_camera);
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            WriteDouble(stream, rig.at<double>(row, column));
    stream.write(profile.data(), static_cast<std::streamsize>(profile.size()));
    stream.write(revision.data(), static_cast<std::streamsize>(revision.size()));
    for (const auto* selected : views) {
        const auto& view = *selected;
        const auto count = static_cast<std::uint32_t>(view.learned_points.size());
        const auto stamp = static_cast<std::int64_t>(view.timestamp_ns);
        stream.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
        const auto pose = IsValidMatrix(view.map_from_camera);
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                WriteDouble(stream, pose.at<double>(row, column));
        WriteUint32(stream, count);
        WriteUint32(stream, 0);
        for (const auto& point : view.learned_points) {
            const float coordinates[3] = {point.x(), point.y(), point.z()};
            stream.write(reinterpret_cast<const char*>(coordinates), sizeof(coordinates));
        }
        stream.write(reinterpret_cast<const char*>(view.learned_descriptors.data()),
            static_cast<std::streamsize>(count) * kLearnedDimension * sizeof(float));
        if (place_dimension)
            stream.write(reinterpret_cast<const char*>(view.embedding.data()),
                static_cast<std::streamsize>(place_dimension) * sizeof(float));
    }
    stream.close();
    if (!stream)
        throw std::runtime_error("Cannot write map artifact");
}

void WriteMapYaml(const std::filesystem::path& staging, const std::string& revision,
    const MapCalibration& calibration, const vio::GlobalLocalizationMap& views) {
    cv::FileStorage file(staging.string(), cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML);
    if (!file.isOpened())
        throw std::runtime_error("Cannot create map artifact");
    file << "schema" << 1 << "revision" << revision << "descriptor_profile" << "orb384"
        << "width" << calibration.image_size.width << "height" << calibration.image_size.height
        << "intrinsics" << Intrinsics(calibration) << "baseline"
        << calibration.intrinsics.baseline_m << "rig_from_camera"
        << IsValidMatrix(calibration.rig_from_camera) << "views" << "[";
    for (const auto& view : views) {
        if (view.camera_points.size() < 20 || view.camera_points.size() > 2400 ||
            view.descriptors.size() != view.camera_points.size())
            throw std::runtime_error("Invalid ORB landmark geometry");
        const auto count = static_cast<int>(view.camera_points.size());
        cv::Mat points(count, 3, CV_32F);
        cv::Mat descriptors(count, 32, CV_8U);
        for (int i = 0; i < count; ++i) {
            std::copy_n(view.camera_points[i].data(), 3, points.ptr<float>(i));
            std::copy_n(view.descriptors[i].data(), 32, descriptors.ptr<unsigned char>(i));
        }
        file << "{" << "timestamp_ns" << std::to_string(view.timestamp_ns) << "map_from_camera"
            << IsValidMatrix(view.map_from_camera) << "points" << points << "descriptors"
            << descriptors;
        if (!view.embedding.empty()) {
            cv::Mat embedding(1, static_cast<int>(view.embedding.size()), CV_32F,
                const_cast<float*>(view.embedding.data()));
            file << "embedding" << embedding;
        }
        file << "}";
    }
    // OpenCV's file-backed writer does not report a failed flush. Verify a final
    // YAML comment before publication without buffering the entire encoded map.
    constexpr char kEndMarker[] = "end of map";
    file << "]";
    file.writeComment(kEndMarker);
    file.release();
    std::ifstream saved(staging, std::ios::binary);
    constexpr std::streamoff kTailBytes = 32;
    char tail[kTailBytes];
    saved.seekg(-kTailBytes, std::ios::end);
    if (!saved.read(tail, kTailBytes) ||
        std::string_view(tail, kTailBytes).find(kEndMarker) == std::string_view::npos)
        throw std::runtime_error("Cannot finish writing map artifact");
}

}  // namespace

void WriteMap(const std::filesystem::path& destination, const std::string& revision,
    const MapCalibration& calibration, const vio::GlobalLocalizationMap& views) {
    if (views.empty())
        throw std::runtime_error("Map has no keyframe with usable geometry");

    // Depth filtering can discard all learned landmarks in early views. Keep the
    // configured profile even when no view passes, so callers can retry later.
    bool learned = false;
    std::vector<const vio::GlobalLocalizationView*> usable;
    for (const auto& view : views) {
        if (!view.learned_profile.empty() && view.learned_profile != kLearnedProfile)
            throw std::runtime_error("Unsupported map descriptor profile");
        if (view.learned_profile.empty() && view.learned_points.empty() &&
            view.learned_descriptors.empty())
            continue;
        learned = true;
        const auto count = view.learned_points.size();
        if (count >= 20 && count <= 2400 &&
            view.learned_descriptors.size() == count * kLearnedDimension)
            usable.push_back(&view);
    }
    if (learned && usable.empty())
        throw std::runtime_error("Map has no keyframe with usable learned geometry");

    // Only the writer that created the directory may roll it back. A hard link
    // publishes a complete file without replacing any prior publication.
    const auto staging = destination / (learned ? ".pending.bin" : ".pending.yaml");
    const auto artifact = destination / (learned ? "map.bin" : "map.yaml");
    if (!std::filesystem::create_directory(destination))
        throw std::runtime_error("Map destination already exists");
    std::error_code cleanup_error;
    try {
        if (learned)
            WriteMapBinary(staging, revision, calibration, usable);
        else
            WriteMapYaml(staging, revision, calibration, views);
        std::filesystem::create_hard_link(staging, artifact);
    } catch (...) {
        std::filesystem::remove(staging, cleanup_error);
        std::filesystem::remove(destination, cleanup_error);
        throw;
    }
    std::filesystem::remove(staging, cleanup_error);
}

class MapArchive {
public:
    struct StoredView {
        Eigen::Isometry3d map_from_camera;
        cv::Mat points, descriptors;
        // Optional global place embedding; empty on maps saved without a place encoder.
        std::vector<float> embedding;
    };

    std::string profile_;
    bool legacy_ = true;
    int dimension_ = 32;
    std::vector<StoredView> views_;
};

bool IsLearnedArchive(const std::shared_ptr<const MapArchive>& archive) {
    return archive && !archive->legacy_;
}

std::filesystem::path MapArtifact(const std::filesystem::path& source) {
    // map.bin wins when present: same content, no text parse.
    const auto binary = source / "map.bin";
    std::error_code ignored;
    if (std::filesystem::exists(binary, ignored))
        return binary;
    return source / "map.yaml";
}

std::string MapArchiveKey(const std::filesystem::path& source, const std::string& revision) {
    const auto path = MapArtifact(source);
    std::error_code ignored;
    const auto size = std::filesystem::file_size(path, ignored);
    if (ignored)
        return path.string() + "|missing";
    const auto stamp = std::filesystem::last_write_time(path, ignored);
    return path.string() + "|" + revision + "|" + std::to_string(size) + "|" +
        std::to_string(stamp.time_since_epoch().count());
}

// Binary artifact. The header mirrors the YAML fields one-for-one so the same
// validation applies; only the encoding differs. Text parsing dominates a YAML
// search on the target, so this exists to remove that cost, not to change geometry.
namespace {

template <class T>
T ReadExact(std::istream& stream, const char* what) {
    T value{};
    if (!stream.read(reinterpret_cast<char*>(&value), sizeof(T)))
        throw std::runtime_error(std::string("Truncated binary map: ") + what);
    return value;
}

void ReadExactly(std::istream& stream, void* buffer, std::size_t size, const char* what) {
    if (!stream.read(static_cast<char*>(buffer), static_cast<std::streamsize>(size)))
        throw std::runtime_error(std::string("Truncated binary map: ") + what);
}

}  // namespace

std::shared_ptr<const MapArchive> LoadMapBinary(const std::filesystem::path& path,
    const std::string& revision, const MapCalibration& calibration) {
    const auto size = std::filesystem::file_size(path);
    if (size > kMaximumMapBytes)
        throw std::runtime_error("Map file exceeds the parse budget");
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot open binary map");
    char magic[8] = {};
    ReadExactly(stream, magic, sizeof(magic), "magic");
    if (std::memcmp(magic, kBinaryMagic, sizeof(magic)) != 0)
        throw std::runtime_error("Binary map magic mismatch");
    const auto schema = ReadExact<std::uint32_t>(stream, "schema");
    const auto width = ReadExact<std::uint32_t>(stream, "width");
    const auto height = ReadExact<std::uint32_t>(stream, "height");
    const auto profile_size = ReadExact<std::uint32_t>(stream, "profile size");
    const auto revision_size = ReadExact<std::uint32_t>(stream, "revision size");
    const auto view_count = ReadExact<std::uint32_t>(stream, "view count");
    const auto dimension = ReadExact<std::uint32_t>(stream, "descriptor dimension");
    const auto descriptor_type = ReadExact<std::uint8_t>(stream, "descriptor type");
    char padding[7] = {};
    ReadExactly(stream, padding, sizeof(padding), "header padding");
    const std::uint32_t place_dimension =
        schema >= kBinarySchemaWithPlace ? ReadExact<std::uint32_t>(stream, "place dimension") : 0;
    const auto baseline = ReadExact<double>(stream, "baseline");
    double intrinsics_values[9] = {};
    ReadExactly(stream, intrinsics_values, sizeof(intrinsics_values), "intrinsics");
    double rig_values[16] = {};
    ReadExactly(stream, rig_values, sizeof(rig_values), "rig");
    if (profile_size > 128 || revision_size > 256 || view_count == 0 || view_count > 1024)
        throw std::runtime_error("Map version, calibration or capacity mismatch");
    std::string profile(profile_size, '\0');
    ReadExactly(stream, profile.data(), profile_size, "profile");
    std::string stored_revision(revision_size, '\0');
    ReadExactly(stream, stored_revision.data(), revision_size, "revision");
    cv::Mat intrinsics(3, 3, CV_64F, intrinsics_values);
    Eigen::Isometry3d rig = Eigen::Isometry3d::Identity();
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            rig.matrix()(row, column) = rig_values[row * 4 + column];
    if ((schema != kBinarySchema && schema != kBinarySchemaWithPlace) || stored_revision.empty() ||
        (!revision.empty() && revision != stored_revision) ||
        static_cast<int>(width) != calibration.image_size.width ||
        static_cast<int>(height) != calibration.image_size.height || !cv::checkRange(intrinsics) ||
        cv::norm(intrinsics, Intrinsics(calibration), cv::NORM_INF) > 1e-4 ||
        !std::isfinite(baseline) || std::abs(baseline - calibration.intrinsics.baseline_m) > 1e-7 ||
        !rig.matrix().isApprox(calibration.rig_from_camera.matrix(), 1e-7))
        throw std::runtime_error("Map version, calibration or capacity mismatch");
    auto archive = std::make_shared<MapArchive>();
    archive->profile_ = profile;
    archive->legacy_ = profile.empty() || profile == "orb1200" || profile == "orb384";
    if (!archive->legacy_ && profile != kLearnedProfile)
        throw std::runtime_error("Unsupported map descriptor profile");
    archive->dimension_ = static_cast<int>(dimension);
    const int expected_dimension = archive->legacy_ ? 32 : kLearnedDimension;
    const auto expected_type = archive->legacy_ ? kDescriptorUint8 : kDescriptorFloat32;
    if (archive->dimension_ != expected_dimension || descriptor_type != expected_type)
        throw std::runtime_error("Map descriptor encoding mismatch");
    archive->views_.reserve(view_count);
    for (std::uint32_t index = 0; index < view_count; ++index) {
        MapArchive::StoredView view;
        (void)ReadExact<std::int64_t>(stream, "view timestamp");
        double pose_values[16] = {};
        ReadExactly(stream, pose_values, sizeof(pose_values), "view pose");
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 4; ++column)
                view.map_from_camera.matrix()(row, column) = pose_values[row * 4 + column];
        const auto count = ReadExact<std::uint32_t>(stream, "view point count");
        (void)ReadExact<std::uint32_t>(stream, "view point padding");
        if (count < 20 || count > 2400)
            throw std::runtime_error("Invalid saved landmark geometry");
        view.points = cv::Mat(static_cast<int>(count), 3, CV_32F);
        ReadExactly(stream, view.points.data, static_cast<std::size_t>(count) * 3 * sizeof(float),
            "view points");
        view.descriptors = cv::Mat(
            static_cast<int>(count), archive->dimension_, archive->legacy_ ? CV_8U : CV_32F);
        ReadExactly(stream, view.descriptors.data,
            static_cast<std::size_t>(count) * archive->dimension_ *
                (archive->legacy_ ? 1 : sizeof(float)),
            "view descriptors");
        if (!cv::checkRange(view.points))
            throw std::runtime_error("Invalid saved landmark geometry");
        if (place_dimension) {
            if (place_dimension != kPlaceDimension)
                throw std::runtime_error("Invalid saved place embedding dimension");
            view.embedding.resize(place_dimension);
            ReadExactly(
                stream, view.embedding.data(), place_dimension * sizeof(float), "place embedding");
            for (const auto value : view.embedding)
                if (!std::isfinite(value))
                    throw std::runtime_error("Invalid saved place embedding");
        }
        archive->views_.push_back(std::move(view));
    }
    return archive;
}

std::shared_ptr<const MapArchive> LoadMap(const std::filesystem::path& source,
    const std::string& revision, const MapCalibration& calibration) {
    const auto path = MapArtifact(source);
    if (path.extension() == ".bin")
        return LoadMapBinary(path, revision, calibration);
    // Guards the parse tree cv::FileStorage builds for the whole file, not any
    // repository or disk quota. The binding limit is the search deadline, which is
    // measured on the target; this only rejects a pathological file before the
    // allocator does.
    if (std::filesystem::file_size(path) > kMaximumMapBytes)
        throw std::runtime_error("Map file exceeds the parse budget");
    cv::FileStorage file(path.string(), cv::FileStorage::READ);
    cv::Mat intrinsics;
    file["intrinsics"] >> intrinsics;
    const auto entries = file["views"];
    const auto stored_revision = static_cast<std::string>(file["revision"]);
    if (static_cast<int>(file["schema"]) != 1 || stored_revision.empty() ||
        (!revision.empty() && revision != stored_revision) ||
        static_cast<int>(file["width"]) != calibration.image_size.width ||
        static_cast<int>(file["height"]) != calibration.image_size.height ||
        intrinsics.type() != CV_64F || intrinsics.size() != cv::Size(3, 3) ||
        !cv::checkRange(intrinsics) ||
        cv::norm(intrinsics, Intrinsics(calibration), cv::NORM_INF) > 1e-4 ||
        !std::isfinite(static_cast<double>(file["baseline"])) ||
        std::abs(static_cast<double>(file["baseline"]) - calibration.intrinsics.baseline_m) >
            1e-7 ||
        !ReadPose(file["rig_from_camera"])
            .matrix()
            .isApprox(calibration.rig_from_camera.matrix(), 1e-7) ||
        !entries.isSeq() || entries.empty() || entries.size() > 1024)
        throw std::runtime_error("Map version, calibration or capacity mismatch");
    auto archive = std::make_shared<MapArchive>();
    archive->profile_ = static_cast<std::string>(file["descriptor_profile"]);
    // Hand-crafted maps predate injected features and keep the built-in detector.
    // Learned profiles are matched only with the descriptors the caller supplies.
    archive->legacy_ = archive->profile_.empty() || archive->profile_ == "orb1200" ||
        archive->profile_ == "orb384";
    if (!archive->legacy_ && archive->profile_ != kLearnedProfile)
        throw std::runtime_error("Unsupported map descriptor profile");
    archive->dimension_ = archive->legacy_ ? 32 : kLearnedDimension;
    archive->views_.reserve(entries.size());
    for (const auto& item : entries) {
        MapArchive::StoredView view;
        view.map_from_camera = ReadPose(item["map_from_camera"]);
        item["points"] >> view.points;
        item["descriptors"] >> view.descriptors;
        if (!item["embedding"].empty()) {
            cv::Mat embedding;
            item["embedding"] >> embedding;
            if (embedding.type() != CV_32F || embedding.total() != 512 ||
                !embedding.isContinuous() || !cv::checkRange(embedding))
                throw std::runtime_error("Invalid saved place embedding");
            view.embedding.assign(
                embedding.ptr<float>(), embedding.ptr<float>() + embedding.total());
        }
        if (view.points.rows < 20 || view.points.rows > 2400 || view.points.cols != 3 ||
            view.points.type() != CV_32F || !cv::checkRange(view.points) ||
            view.descriptors.type() != (archive->legacy_ ? CV_8U : CV_32F) ||
            view.descriptors.cols != archive->dimension_ ||
            view.descriptors.rows != view.points.rows)
            throw std::runtime_error("Invalid saved landmark geometry");
        archive->views_.push_back(std::move(view));
    }
    return archive;
}

SearchOutcome SearchArchive(const std::shared_ptr<const MapArchive>& archive,
    const cv::Mat& rectified, const LocalFeatureSet& features, const MapCalibration& calibration,
    const std::optional<Eigen::Isometry3d>& prior, const Eigen::Vector3d& half_extent,
    std::chrono::steady_clock::time_point deadline, const std::vector<char>* allowed) {
    using Clock = std::chrono::steady_clock;
    SearchOutcome outcome;
    if (!archive) {
        outcome.error = "map archive unavailable";
        return outcome;
    }
    const bool legacy = archive->legacy_;
    const int dimension = archive->dimension_;
    std::vector<cv::KeyPoint> query;
    cv::Mat descriptor;
    const auto timing_begin = Clock::now();
    const bool timing = std::getenv("SPACEMIT_VSLAM_SEARCH_TIMING") != nullptr;
    // A caller that injects features expects them to be matched. Hand-crafted maps
    // cannot use them, so say so instead of silently detecting its own descriptors.
    if (legacy && (!features.features.empty() || !features.profile.empty())) {
        outcome.error = "injected features require a learned descriptor profile";
        return outcome;
    }
    if (legacy) {
        auto detector = cv::ORB::create(archive->profile_ == "orb1200" ? 1200 : 576, 1.2F, 8,
            archive->profile_ == "orb1200" ? 19 : 31, 0, 2, cv::ORB::HARRIS_SCORE, 31,
            archive->profile_ == "orb1200" ? 12 : 20);
        detector->detectAndCompute(rectified, cv::noArray(), query, descriptor);
    } else {
        if (features.profile != archive->profile_) {
            outcome.error = "query descriptor profile mismatch";
            return outcome;
        }
        if (features.features.size() < 20) {
            outcome.error = "too few query features";
            return outcome;
        }
        descriptor = cv::Mat(static_cast<int>(features.features.size()), dimension, CV_32F);
        query.reserve(features.features.size());
        for (std::size_t index = 0; index < features.features.size(); ++index) {
            const auto& feature = features.features[index];
            if (feature.descriptor.size() != static_cast<std::size_t>(dimension) ||
                !std::isfinite(feature.pixel[0]) || !std::isfinite(feature.pixel[1])) {
                outcome.error = "invalid query feature";
                return outcome;
            }
            std::copy(feature.descriptor.begin(), feature.descriptor.end(),
                descriptor.ptr<float>(static_cast<int>(index)));
            query.emplace_back(cv::Point2f(feature.pixel[0], feature.pixel[1]), 1.0F);
        }
    }
    if (descriptor.rows < 20) {
        outcome.error = "too few query descriptors";
        return outcome;
    }
    const auto timing_orb_done = Clock::now();
    const double ratio = legacy ? 0.75 : kLearnedRatio;
    // Views are scanned serially on purpose. Matching already runs on OpenCV's own
    // worker pool, so adding an outer pool oversubscribes the cores and makes the scan
    // slower, not faster: measured 1.67 s serial versus a stall at eight workers on the
    // target board. Latency is bought by scanning fewer views (a supplied prior), not
    // by adding threads.
    // Hand-crafted descriptors stay on the generic matcher: Hamming distance has no
    // product form. Learned descriptors take the dense-product path below.
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    if (!legacy && !descriptor.isContinuous())
        descriptor = descriptor.clone();
    // Reused across views so a dense map does not pay an allocation per view.
    std::vector<float> distance_scratch;
    std::vector<View> candidates;
    std::size_t scanned = 0;
    for (std::size_t view_index = 0; view_index < archive->views_.size(); ++view_index) {
        if (allowed && !(*allowed)[view_index])
            continue;
        const auto& stored = archive->views_[view_index];
        if (Clock::now() >= deadline) {
            outcome.error = "search deadline exhausted";
            return outcome;
        }
        View view;
        view.map_from_camera = stored.map_from_camera;
        if (prior) {
            const auto rig = view.map_from_camera * calibration.rig_from_camera.inverse();
            if (((rig.translation() - prior->translation()).cwiseAbs().array() >
                    (half_extent.array() + 1.0))
                    .any())
                continue;
        }
        ++scanned;
        view.points = stored.points;
        view.descriptors = stored.descriptors;
        if (legacy) {
            std::vector<std::vector<cv::DMatch>> forward, reverse;
            matcher.knnMatch(view.descriptors, descriptor, forward, 2);
            matcher.knnMatch(descriptor, view.descriptors, reverse, 2);
            for (const auto& pair : forward)
                if (pair.size() == 2 && pair[0].distance < 64 &&
                    pair[0].distance < ratio * pair[1].distance &&
                    !reverse[pair[0].trainIdx].empty() &&
                    reverse[pair[0].trainIdx][0].trainIdx == pair[0].queryIdx &&
                    view.points.at<float>(pair[0].queryIdx, 2) > 0.15F)
                    view.matches.push_back(pair[0]);
        } else {
            if (!view.descriptors.isContinuous())
                view.descriptors = view.descriptors.clone();
            const auto matched =
                MatchDescriptors(descriptor.ptr<float>(), static_cast<std::size_t>(descriptor.rows),
                    view.descriptors.ptr<float>(), static_cast<std::size_t>(view.descriptors.rows),
                    static_cast<std::size_t>(dimension), ratio, distance_scratch);
            for (const auto& pair : matched)
                if (view.points.at<float>(pair.view_index, 2) > 0.15F)
                    view.matches.emplace_back(static_cast<int>(pair.view_index),
                        static_cast<int>(pair.query_index), pair.distance);
        }
        if (view.matches.size() >= 20)
            candidates.push_back(std::move(view));
    }
    const auto timing_scan_done = Clock::now();
    std::stable_sort(
        candidates.begin(), candidates.end(), [](const View& first, const View& second) {
            return first.matches.size() > second.matches.size();
        });

    // Candidates are clustered and the best-supported cluster wins. Previously a single
    // divergent candidate aborted the whole query, which meant that retaining more
    // keyframes made relocalization worse: a dense map offers several valid views of
    // the same place, and each extra view was another chance to veto. Support now
    // decides, and only two equally supported places are treated as ambiguous.
    struct Cluster {
        Eigen::Isometry3d pose;
        std::size_t votes = 0;
        std::size_t support = 0;
    };

    // How many of the shortlisted views a query may verify. The RANSAC pass dominates the
    // rest of the search once the shortlist is small, so the bound is tunable per process:
    // SPACEMIT_VSLAM_VERIFIED_CANDIDATES in [1,64], default 16 (unchanged behaviour).
    const std::size_t kVerifiedCandidateLimit = [] {
        static const std::size_t kConfiguredLimit = [] {
            const char* text = std::getenv("SPACEMIT_VSLAM_VERIFIED_CANDIDATES");
            if (!text || !*text)
                return std::size_t{16};
            char* end = nullptr;
            const long parsed = std::strtol(text, &end, 10);
            if (!end || *end || parsed < 1 || parsed > 64)
                return std::size_t{16};
            return static_cast<std::size_t>(parsed);
        }();
        return kConfiguredLimit;
    }();
    constexpr double kClusterTranslationM = 0.3;
    constexpr double kClusterRotationRad = 0.12;
    std::vector<Cluster> clusters;
    for (std::size_t i = 0; i < std::min(candidates.size(), kVerifiedCandidateLimit); ++i) {
        // Running out of budget with a usable cluster is a result, not a failure.
        if (Clock::now() >= deadline)
            break;
        std::optional<VerifiedPose> verified;
        try {
            verified = Verify(candidates[i], query, calibration);
        } catch (const vio::TrackingFailure&) {
            continue;
        }
        if (!verified)
            continue;
        if (prior &&
            ((verified->pose.translation() - prior->translation()).cwiseAbs().array() >
                half_extent.array())
                .any())
            continue;
        bool joined = false;
        for (auto& cluster : clusters) {
            if ((cluster.pose.translation() - verified->pose.translation()).norm() >
                    kClusterTranslationM ||
                Eigen::AngleAxisd(cluster.pose.linear().transpose() * verified->pose.linear())
                        .angle() > kClusterRotationRad)
                continue;
            ++cluster.votes;
            cluster.support += verified->inliers;
            // The most supported member represents the cluster, so the reported pose is
            // never the one that merely happened to arrive first.
            if (verified->inliers > cluster.support - verified->inliers)
                cluster.pose = verified->pose;
            joined = true;
            break;
        }
        if (!joined)
            clusters.push_back({verified->pose, 1, verified->inliers});
        // Arbitration stops once one place holds a clear majority. Without this the
        // extra budget spent on a dense map's redundant candidates is enough to cross
        // the deadline and turn a decided query into a failure.
        std::size_t leader = 0, runner_up = 0;
        for (const auto& cluster : clusters) {
            if (cluster.votes > leader) {
                runner_up = leader;
                leader = cluster.votes;
            } else if (cluster.votes > runner_up) {
                runner_up = cluster.votes;
            }
        }
        if (leader >= 3 && leader > runner_up)
            break;
    }
    const auto timing_verify_done = Clock::now();
    std::optional<Eigen::Isometry3d> best;
    if (!clusters.empty()) {
        std::stable_sort(
            clusters.begin(), clusters.end(), [](const Cluster& first, const Cluster& second) {
                if (first.votes != second.votes)
                    return first.votes > second.votes;
                return first.support > second.support;
            });
        if (clusters.size() > 1 && clusters[0].votes == clusters[1].votes &&
            clusters[0].support == clusters[1].support) {
            outcome.error = "ambiguous candidate poses";
            return outcome;
        }
        best = clusters.front().pose;
    }
    // A geometrically verified pose is a result even if the budget ran out while
    // arbitrating: discarding it costs the caller a usable answer for no safety gain,
    // because the caller already bounds staleness by observation time.
    if (timing) {
        const auto ms = [](auto first, auto second) {
            return std::chrono::duration<double, std::milli>(second - first).count();
        };
        std::fprintf(stderr,
            "search_timing views=%zu scanned=%zu candidates=%zu clusters=%zu orb_ms=%.1f "
            "scan_ms=%.1f "
            "verify_ms=%.1f total_ms=%.1f\n",
            archive->views_.size(), scanned, candidates.size(), clusters.size(),
            ms(timing_begin, timing_orb_done), ms(timing_orb_done, timing_scan_done),
            ms(timing_scan_done, timing_verify_done), ms(timing_begin, Clock::now()));
    }
    if (!best) {
        outcome.error = Clock::now() < deadline ? "no view passed geometric verification"
                                                : "search deadline exhausted";
        return outcome;
    }
    outcome.pose = best;
    return outcome;
}

std::vector<char> ShortlistByEmbedding(const std::shared_ptr<const MapArchive>& archive,
    const std::vector<float>& query_embedding, std::size_t top_k) {
    if (!archive || top_k == 0 || query_embedding.size() != 512)
        return {};
    if (archive->views_.size() <= top_k)
        return {};
    std::vector<double> scores(archive->views_.size(), 0.0);
    for (std::size_t index = 0; index < archive->views_.size(); ++index) {
        const auto& embedding = archive->views_[index].embedding;
        // A partially encoded map cannot be shortlisted safely; fall back to a full scan.
        if (embedding.size() != query_embedding.size())
            return {};
        double dot = 0;
        for (std::size_t axis = 0; axis < embedding.size(); ++axis)
            dot += static_cast<double>(embedding[axis]) * query_embedding[axis];
        scores[index] = dot;
    }
    std::vector<std::size_t> order(scores.size());
    for (std::size_t index = 0; index < order.size(); ++index)
        order[index] = index;
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k),
        order.end(), [&scores](std::size_t first, std::size_t second) {
            return scores[first] > scores[second];
        });
    std::vector<char> allowed(archive->views_.size(), 0);
    for (std::size_t rank = 0; rank < top_k; ++rank)
        allowed[order[rank]] = 1;
    return allowed;
}

SearchOutcome SearchMap(const std::filesystem::path& source, const std::string& revision,
    const MapCalibration& calibration, const cv::Mat& rectified, const LocalFeatureSet& features,
    const std::optional<Eigen::Isometry3d>& prior, const Eigen::Vector3d& half_extent,
    std::chrono::steady_clock::time_point deadline) {
    return SearchArchive(LoadMap(source, revision, calibration), rectified, features, calibration,
        prior, half_extent, deadline);
}

}  // namespace spacemit_vslam::localization
