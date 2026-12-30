cmake_minimum_required(VERSION 3.20)
project(spacemit_vslam VERSION 0.1.0 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc video imgcodecs calib3d features2d)
find_package(Threads REQUIRED)

set(k3_default OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    set(k3_default ON)
    if(NOT CMAKE_CXX_FLAGS MATCHES "-m(arch|cpu)=")
        add_compile_options(-march=rv64gcv -mabi=lp64d)
    endif()
endif()
option(SPACEMIT_VSLAM_WITH_COSPLACE "Build the K3 place retrieval library" ${k3_default})
option(SPACEMIT_VSLAM_WITH_ALIKED "Build the K3 ALIKED and LAS2 helper" ${k3_default})
option(BUILD_TESTING "Build interface and algorithm tests" OFF)

add_library(vio_algorithm STATIC
    src/vio/aliked_adapter.cpp
    src/vio/async_initialization.cpp
    src/vio/backend_affinity.cpp
    src/vio/descriptor_matcher.cpp
    src/vio/evaluation.cpp
    src/vio/factors.cpp
    src/vio/frame_state.cpp
    src/vio/frontend.cpp
    src/vio/global_backend.cpp
    src/vio/global_map.cpp
    src/vio/global_qr.cpp
    src/vio/global_solver.cpp
    src/vio/imu_factor.cpp
    src/vio/imu_interval.cpp
    src/vio/initialization.cpp
    src/vio/initialization_refinement.cpp
    src/vio/keyframe.cpp
    src/vio/learned_recovery.cpp
    src/vio/line_factor.cpp
    src/vio/lk_pyramid.cpp
    src/vio/marginalization.cpp
    src/vio/numerical_runtime.cpp
    src/vio/online.cpp
    src/vio/patch_moments.cpp
    src/vio/periodic_gravity.cpp
    src/vio/plnet_indices.cpp
    src/vio/point_line.cpp
    src/vio/preintegration.cpp
    src/vio/runtime_metrics.cpp
    src/vio/sensor_io.cpp
    src/vio/stereo.cpp
    src/vio/temporal_recovery.cpp
    src/vio/vision.cpp
    src/vio/window.cpp
    src/vio/window_prior.cpp
)
target_compile_features(vio_algorithm PUBLIC cxx_std_17)
target_include_directories(vio_algorithm PUBLIC src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(vio_algorithm PUBLIC Eigen3::Eigen ${OpenCV_LIBS} Threads::Threads)

option(VIO_USE_PACKED_SCHUR "Accumulate landmark Schur updates in contiguous pose blocks" ON)
if(VIO_USE_PACKED_SCHUR)
    target_compile_definitions(vio_algorithm PRIVATE VIO_WINDOW_PACKED_UPDATE=1)
endif()

# The K3 vendor package supplies cblas.h outside the default sysroot include paths.
find_package(OpenBLAS QUIET CONFIG PATHS /opt/openblas-spacemit)
if(TARGET OpenBLAS::OpenBLAS)
    set(vio_blas OpenBLAS::OpenBLAS)
elseif(OpenBLAS_FOUND)
    set(vio_blas ${OpenBLAS_LIBRARIES})
else()
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        set(vio_blas BLAS::BLAS)
    endif()
endif()
if(vio_blas)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES ${vio_blas})
    set(CMAKE_REQUIRED_INCLUDES ${OpenBLAS_INCLUDE_DIRS})
    # Changing the target BLAS package in an existing build must rerun this probe.
    unset(VIO_HAVE_CBLAS CACHE)
    check_cxx_source_compiles("#include <cblas.h>
        int main() {
            float x = 0, y = 0;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                1, 1, 1, 1.0f, &x, 1, &x, 1, 0.0f, &y, 1);
            return 0;
        }" VIO_HAVE_CBLAS)
    cmake_pop_check_state()
endif()
if(vio_blas AND VIO_HAVE_CBLAS)
    target_link_libraries(vio_algorithm PUBLIC ${vio_blas})
    target_include_directories(vio_algorithm PRIVATE ${OpenBLAS_INCLUDE_DIRS})
    target_compile_definitions(vio_algorithm PRIVATE SPACEMIT_VSLAM_HAVE_CBLAS=1)
    message(STATUS "Descriptor matching uses CBLAS (${vio_blas})")
else()
    message(STATUS "Descriptor matching uses the reference loop")
endif()

option(VIO_LK_RVV "Use RISC-V vector instructions in pyramidal LK" ${k3_default})
if(VIO_LK_RVV)
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
        message(FATAL_ERROR "VIO_LK_RVV requires a riscv64 target")
    endif()
    target_sources(vio_algorithm PRIVATE src/vio/lk_pyramid_rvv.cpp)
    set_source_files_properties(src/vio/lk_pyramid_rvv.cpp PROPERTIES
        COMPILE_OPTIONS "-march=rv64gcv;-mabi=lp64d")
    target_compile_definitions(vio_algorithm PRIVATE VIO_LK_RVV_KERNEL=1)
endif()
option(VIO_LK_COMPACT_BACKWARD "Check backward LK only on accepted forward tracks" OFF)
if(VIO_LK_COMPACT_BACKWARD)
    target_compile_definitions(vio_algorithm PRIVATE VIO_LK_COMPACT_BACKWARD=1)
endif()

# Both shared libraries use the same frame processing and map format.
add_library(vio_session OBJECT
    src/legacy_api.cpp
    src/localization_session.cpp
    src/map_storage.cpp
    src/robot_frame.cpp
)
target_link_libraries(vio_session PRIVATE vio_algorithm)
target_include_directories(vio_session PRIVATE include)
option(SPACEMIT_VSLAM_PARALLEL_LSD "Allow the SDK to overlap LSD with point tracking" OFF)
option(SPACEMIT_VSLAM_HALF_SCALE_LSD "Detect lines at half resolution in the SDK" OFF)
option(SPACEMIT_VSLAM_COMPACT_LK "Use a smaller LK window after initialization with geometric retry" OFF)
if(SPACEMIT_VSLAM_PARALLEL_LSD)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_PARALLEL_LSD=1)
endif()
if(SPACEMIT_VSLAM_HALF_SCALE_LSD)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_HALF_SCALE_LSD=1)
endif()
if(SPACEMIT_VSLAM_COMPACT_LK)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_COMPACT_LK=1)
endif()
option(SPACEMIT_VSLAM_PREDICTED_LK "Seed stereo frontend LK with calibrated IMU motion" ON)
option(SPACEMIT_VSLAM_PREDICTION_REFRESH "Allow IMU motion to bridge a stereo keyframe refresh after PnP loss" OFF)
if(SPACEMIT_VSLAM_PREDICTION_REFRESH AND NOT SPACEMIT_VSLAM_PREDICTED_LK)
    message(FATAL_ERROR "Prediction refresh requires predicted LK")
endif()
if(SPACEMIT_VSLAM_PREDICTION_REFRESH)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_PREDICTION_REFRESH=1)
endif()
if(SPACEMIT_VSLAM_PREDICTED_LK)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_PREDICTED_LK=1)
endif()
option(SPACEMIT_VSLAM_KEYFRAME_SCHEDULING "Alternate full-window and current-state VIO updates when tracking permits" ON)
set(SPACEMIT_VSLAM_KEYFRAME_INTERVAL 7 CACHE STRING
    "Periodic keyframe stride in processed frames")
if(NOT SPACEMIT_VSLAM_KEYFRAME_INTERVAL MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "SPACEMIT_VSLAM_KEYFRAME_INTERVAL must be a positive integer")
endif()
set(SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS 60 CACHE STRING
    "Tracked features below which the frontend forces a keyframe")
if(NOT SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS MATCHES "^(0|[1-9][0-9]?[0-9]?)$" OR
     SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS LESS 12 OR SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS GREATER 576)
    message(FATAL_ERROR "SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS must be an integer in 12..576")
endif()
if(SPACEMIT_VSLAM_KEYFRAME_SCHEDULING)
    target_compile_definitions(vio_session PRIVATE SPACEMIT_VSLAM_KEYFRAME_SCHEDULING=1
        SPACEMIT_VSLAM_KEYFRAME_INTERVAL=${SPACEMIT_VSLAM_KEYFRAME_INTERVAL}
        SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS=${SPACEMIT_VSLAM_KEYFRAME_MIN_TRACKS})
endif()
set(SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES 0 CACHE STRING
    "Point budget after stereo-inertial initialization (0 retains the full budget)")
if(NOT SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES MATCHES "^(0|[1-9][0-9]?[0-9]?)$" OR
     (NOT SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES EQUAL 0 AND
      (SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES LESS 100 OR SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES GREATER 576)))
    message(FATAL_ERROR "SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES must be 0 or an integer in 100..576")
endif()
target_compile_definitions(vio_session PRIVATE
    SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES=${SPACEMIT_VSLAM_INITIALIZED_MAX_FEATURES})
set(SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS 6 CACHE STRING
    "Post-initialization full-window iteration limit (0 uses the solver default)")
if(NOT SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS MATCHES "^(0|[1-9][0-9]?|100)$")
    message(FATAL_ERROR "SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS must be an integer in 0..100")
endif()
target_compile_definitions(vio_session PRIVATE
    SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS=${SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS})

function(add_vslam_library target)
    add_library(${target} SHARED $<TARGET_OBJECTS:vio_session> src/place_encoder.cpp)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_include_directories(${target} PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>")
    target_link_libraries(${target} PRIVATE vio_algorithm)
    set(exports "${CMAKE_CURRENT_SOURCE_DIR}/src/localization_session.exports")
    target_link_options(${target} PRIVATE "LINKER:--version-script=${exports}")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${exports}")
    install(TARGETS ${target} EXPORT spacemit_vslamTargets LIBRARY DESTINATION lib)
endfunction()

add_vslam_library(spacemit_vslam)
if(SPACEMIT_VSLAM_WITH_COSPLACE OR SPACEMIT_VSLAM_WITH_ALIKED)
    set(LAS2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../perception/stereo_matching"
        CACHE PATH "Robot SDK stereo_matching component")
    # Use the runtime paired with LAS2 to keep a single ONNX Runtime ABI in each process.
    set(runtime "${LAS2_ROOT}/lib/libstereo_matching_runtime.so")
    if(NOT EXISTS "${runtime}")
        message(FATAL_ERROR "Missing ${runtime}. Check LAS2_ROOT or disable both K3 options.")
    endif()
    add_library(las2_runtime SHARED IMPORTED)
    set_target_properties(las2_runtime PROPERTIES
        IMPORTED_LOCATION "${runtime}"
        IMPORTED_NO_SONAME TRUE
        INTERFACE_INCLUDE_DIRECTORIES "${LAS2_ROOT}/thirdparty/onnxruntime/include")
    if(k3_default)
        target_compile_definitions(las2_runtime INTERFACE SPACEMIT_VSLAM_USE_SPACEMIT_EP=1)
    endif()
    install(FILES "${runtime}" DESTINATION lib)
endif()
if(SPACEMIT_VSLAM_WITH_COSPLACE)
    find_package(yaml-cpp REQUIRED)
    add_vslam_library(spacemit_vslam_place)
    set_target_properties(spacemit_vslam_place PROPERTIES EXPORT_NAME place)
    target_link_libraries(spacemit_vslam_place PRIVATE las2_runtime yaml-cpp)
    target_compile_definitions(spacemit_vslam_place PRIVATE SPACEMIT_VSLAM_ENABLE_COSPLACE=1)
endif()
if(SPACEMIT_VSLAM_WITH_ALIKED)
    add_executable(vio_aliked_las2 tools/vio_aliked_las2.cpp)
    target_compile_features(vio_aliked_las2 PRIVATE cxx_std_17)
    target_include_directories(vio_aliked_las2 PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(vio_aliked_las2 PRIVATE las2_runtime ${OpenCV_LIBS})
    install(TARGETS vio_aliked_las2 RUNTIME DESTINATION bin)
endif()

set(config_dir lib/cmake/spacemit_vslam)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/spacemit_vslamConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
configure_package_config_file(cmake/spacemit_vslam_config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/spacemit_vslamConfig.cmake" INSTALL_DESTINATION "${config_dir}")
install(EXPORT spacemit_vslamTargets NAMESPACE spacemit_vslam:: DESTINATION "${config_dir}")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/spacemit_vslamConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/spacemit_vslamConfigVersion.cmake"
    DESTINATION "${config_dir}")
install(FILES include/spacemit_vslam.h DESTINATION include)
install(FILES LICENSE NOTICE DESTINATION share/spacemit_vslam)

if(BUILD_TESTING)
    enable_testing()
    add_executable(spacemit_vslam_status_tests test/session_status_test.cpp)
    target_link_libraries(spacemit_vslam_status_tests PRIVATE spacemit_vslam)
    target_compile_definitions(spacemit_vslam_status_tests PRIVATE
        SPACEMIT_VSLAM_PARALLEL_LSD=$<BOOL:${SPACEMIT_VSLAM_PARALLEL_LSD}>
        SPACEMIT_VSLAM_KEYFRAME_SCHEDULING=$<BOOL:${SPACEMIT_VSLAM_KEYFRAME_SCHEDULING}>
        SPACEMIT_VSLAM_KEYFRAME_INTERVAL=${SPACEMIT_VSLAM_KEYFRAME_INTERVAL})
    add_test(NAME spacemit_vslam_status COMMAND spacemit_vslam_status_tests)
    add_test(NAME spacemit_vslam_orb_snapshot COMMAND spacemit_vslam_status_tests --orb-snapshot)
    # Exercise the native snapshot even on a board with model paths set in its shell.
    set_property(TEST spacemit_vslam_orb_snapshot PROPERTY ENVIRONMENT
        "SPACEMIT_VSLAM_MODEL_DIR=/dev/null" "SPACEMIT_LEARNED_MANIFEST="
        "SPACEMIT_COSPLACE_CONFIG=" "SPACEMIT_COSPLACE_MODEL=")
    if(SPACEMIT_VSLAM_KEYFRAME_SCHEDULING)
        add_test(NAME spacemit_vslam_deferred_mapping
            COMMAND spacemit_vslam_status_tests --deferred-mapping)
        set_tests_properties(spacemit_vslam_deferred_mapping PROPERTIES
            ENVIRONMENT "VIO_ASYNC_KEYFRAMES=1;VIO_SDK_ASYNC_INITIALIZATION=0")
    endif()
    add_test(NAME spacemit_vslam_recover_before_reset
        COMMAND spacemit_vslam_status_tests --recover-before-reset)
    add_test(NAME spacemit_vslam_recover_disabled
        COMMAND spacemit_vslam_status_tests --recover-disabled)
    foreach(test_name IN ITEMS frontend_detector frontend_recapture lk_pyramid tracking_health)
        add_executable(spacemit_vslam_${test_name}_tests test/${test_name}_test.cpp)
        target_link_libraries(spacemit_vslam_${test_name}_tests PRIVATE vio_algorithm)
        add_test(NAME spacemit_vslam_${test_name} COMMAND spacemit_vslam_${test_name}_tests)
    endforeach()
    if(VIO_LK_RVV)
        target_compile_definitions(spacemit_vslam_lk_pyramid_tests PRIVATE
            VIO_TEST_LK_RVV=1 VIO_LK_RVV_KERNEL=1)
    endif()
    add_test(NAME spacemit_vslam_sparse_fisheye
             COMMAND spacemit_vslam_status_tests --sparse-fisheye)
    add_test(NAME spacemit_vslam_fisheye_gftt
        COMMAND spacemit_vslam_status_tests --sparse-fisheye)
    set_tests_properties(spacemit_vslam_fisheye_gftt PROPERTIES
        ENVIRONMENT "SPACEMIT_VSLAM_DETECTOR=gftt")
    add_executable(spacemit_vslam_robot_frame_tests test/robot_frame_test.cpp src/robot_frame.cpp)
    target_compile_features(spacemit_vslam_robot_frame_tests PRIVATE cxx_std_17)
    target_include_directories(spacemit_vslam_robot_frame_tests PRIVATE include)
    target_link_libraries(spacemit_vslam_robot_frame_tests PRIVATE vio_algorithm)
    add_test(NAME spacemit_vslam_robot_frame COMMAND spacemit_vslam_robot_frame_tests)
    add_executable(spacemit_vslam_matcher_tests test/descriptor_matcher_test.cpp)
    target_compile_features(spacemit_vslam_matcher_tests PRIVATE cxx_std_17)
    target_include_directories(spacemit_vslam_matcher_tests PRIVATE include)
    target_link_libraries(spacemit_vslam_matcher_tests PRIVATE vio_algorithm)
    add_test(NAME spacemit_vslam_matcher COMMAND spacemit_vslam_matcher_tests)
    add_executable(spacemit_vslam_map_storage_tests test/map_storage_test.cpp src/map_storage.cpp)
    target_include_directories(spacemit_vslam_map_storage_tests PRIVATE include)
    target_link_libraries(spacemit_vslam_map_storage_tests PRIVATE vio_algorithm)
    add_test(NAME spacemit_vslam_map_storage COMMAND spacemit_vslam_map_storage_tests)
    add_executable(spacemit_vslam_aliked_tests test/aliked_adapter_test.cpp)
    target_link_libraries(spacemit_vslam_aliked_tests PRIVATE vio_algorithm)
    add_test(NAME spacemit_vslam_aliked COMMAND spacemit_vslam_aliked_tests)
    set_tests_properties(spacemit_vslam_aliked PROPERTIES TIMEOUT 30)
endif()
