# SpacemiT VSLAM

用双目图像和 IMU 样本估计相机位姿、保存视觉地图并对已有地图进行重定位。
应用通过 C++17 接口调用动态库。库不负责采集相机数据，也不需要 ROS 2。

## 在 K3 上通过 Robot SDK 构建

在 SDK 根目录执行以下命令。SDK 应包含 `components/perception/stereo_matching`，
其中的 LAS2 运行库和头文件须来自同一版本。

```bash
source build/envsetup.sh
cd components/slam/spacemit_vslam
mm --with-deps -j2
```

描述子匹配优先使用 OpenBLAS。K3 原生构建会检查 `/opt/openblas-spacemit`。
交叉编译时可将 `OpenBLAS_DIR` 指向目标平台包含 `OpenBLASConfig.cmake` 的目录。
配置输出中的 `Descriptor matching uses CBLAS` 表示头文件和矩阵乘法接口均已通过检测。
部署时确保动态库加载器能找到配套的 `libopenblas.so.0`。未找到可用 CBLAS 时使用原生逐项匹配。

默认安装目录为 SDK 根目录下的 `output/staging`。K3 构建会生成以下文件。

| 相对路径 | 用途 |
| --- | --- |
| `include/spacemit_vslam.h` | 标定、跟踪、会话状态、机身位姿、地图读写及重定位 |
| `lib/libspacemit_vslam.so` | 双目跟踪、回环和轨迹优化 |
| `lib/libspacemit_vslam_place.so` | 支持 CosPlace + ALIKED 建库和重定位的会话 |
| `bin/vio_aliked_las2` | 为学习特征地图提供局部特征和深度的辅助进程 |

## 下载和配置模型（可选）

仅跟踪和优化轨迹时无需 ONNX 模型，可以跳过本节。
使用 CosPlace 和 ALIKED 建库或重定位时，请在运行前用启动应用的账号
单独下载以下文件。使用已有地图时，模型版本须与建图时一致。

表中的保存路径均相对于 `~/.cache/models/vision/`。

| 模型下载 | 保存路径 | 用途 |
| --- | --- | --- |
| [LAS2][las2] | `las2_tensor/LAS2_M_288x384.fp16.onnx` | 为建库时的 ALIKED 关键点提供双目视差 |
| [CosPlace][cosplace] | `cosplace/cosplace_resnet50_512.q.onnx` | 检索候选场景 |
| [ALIKED][aliked] | `aliked/aliked-np_fp16.func.onnx` | 提取局部特征（500 个关键点） |

[las2]: https://raw.githubusercontent.com/spacemit-robotics/perception/5cfa1ace513a922cdec83bb426194b32926542f7/stereo_matching/model/LAS2_M_288x384.fp16.onnx
[cosplace]: https://archive.spacemit.com/spacemit-ai/model_zoo/vision/cosplace/cosplace_resnet50_512.q.onnx
[aliked]: https://archive.spacemit.com/spacemit-ai/model_zoo/vision/aliked/aliked-np_fp16.func.onnx

也可以在板端执行以下命令。已有同名文件会被保留。

```bash
models="$HOME/.cache/models/vision"
url="https://archive.spacemit.com/spacemit-ai/model_zoo/vision"
tensor_url="https://raw.githubusercontent.com/spacemit-robotics/perception/5cfa1ace513a922cdec83bb426194b32926542f7/stereo_matching/model"
wget -nc -P "$models/las2_tensor" "$tensor_url/LAS2_M_288x384.fp16.onnx"
wget -nc -P "$models/cosplace" "$url/cosplace/cosplace_resnet50_512.q.onnx"
wget -nc -P "$models/aliked" "$url/aliked/aliked-np_fp16.func.onnx"
```

`vio_aliked_las2` 建库时使用张量版 LAS2。输入为 0 到 255 的 RGB 浮点张量，
模型内置归一化。ROS 深度节点使用另一份同名 ExternalStereo 模型，保留在模型根目录。
建库前核对张量模型的 SHA-256，并将旧清单中的 `las2` 改为下面的路径。

```bash
sha256sum "$models/las2_tensor/LAS2_M_288x384.fp16.onnx"
# daef9f5c3e2181116bde4d045dcb8338fe519fc46ec5e82fc41961d590c3ba9a
```

### 配置模型路径

应用需链接 `spacemit_vslam::place`。ALIKED 辅助进程需要支持 `DeformConv` 的 K3 推理运行库。
首次使用时，在已加载 SDK 环境的终端中生成 CosPlace 配置和 ALIKED 清单。
以下命令保留已有配置。清单中的相对路径以清单所在目录为准。

```bash
models="$HOME/.cache/models/vision"
if [[ ! -e "$models/cosplace/cosplace.yaml" ]]; then
    cat > "$models/cosplace/cosplace.yaml" <<'EOF'
model_path: cosplace_resnet50_512.q.onnx
class: deploy.cosplace.CosPlaceRecognizer
default_params:
    num_threads: 1
    providers:
        - SpaceMITExecutionProvider
EOF
fi

if [[ ! -x "$PREFIX/bin/vio_aliked_las2" ]]; then
    echo "请先加载 SDK 环境并编译 VSLAM" >&2
elif [[ ! -e "$models/aliked/aliked_manifest.json" ]]; then
    cat > "$models/aliked/aliked_manifest.json" <<EOF
{
    "executable": "$PREFIX/bin/vio_aliked_las2",
    "aliked": "aliked-np_fp16.func.onnx",
    "las2": "../las2_tensor/LAS2_M_288x384.fp16.onnx"
}
EOF
fi
```

使用模型缓存目录时，启动应用前在同一终端中指定路径。

```bash
models="$HOME/.cache/models/vision"
export SPACEMIT_COSPLACE_CONFIG="$models/cosplace/cosplace.yaml"
export SPACEMIT_COSPLACE_MODEL="$models/cosplace/cosplace_resnet50_512.q.onnx"
export SPACEMIT_LEARNED_MANIFEST="$models/aliked/aliked_manifest.json"
```

也可以在创建会话前将这三个路径依次传给 [`Options`](include/spacemit_vslam.h) 的
`place.config`、`place.model` 和 `mapping.learned_feature_manifest`。显式设置的路径优先于环境变量。

ALIKED 辅助进程的启动握手限时 60 秒，每次推理的完整收发限时 30 秒。
若超时，请检查模型路径和运行库，排除故障后重新创建会话。

## 独立编译和测试

Linux 主机需提供 CMake 3.20 或更高版本、C++17 编译器、Eigen 及 OpenCV。
在本仓库根目录执行以下命令，即可测试不依赖 K3 推理库的功能。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DSPACEMIT_VSLAM_WITH_COSPLACE=OFF -DSPACEMIT_VSLAM_WITH_ALIKED=OFF \
    -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
cmake --install build
```

RISC-V 构建默认启用 `VIO_LK_RVV`。设置 `-DVIO_LK_COMPACT_BACKWARD=ON` 可只对
前向跟踪成功的点执行反向检查，该编译选项默认关闭。

## 调整跟踪参数

以下变量均可在启动应用前设置。每次更改后重新启动进程，避免运行中修改共享环境。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `SPACEMIT_VSLAM_DETECTOR` | `fast` | 采用 FAST-9 网格选点，设为 `gftt` 可切换检测器 |
| `SPACEMIT_VSLAM_MAX_FEATURES` | `192` | 单帧特征点上限，允许 128 到 1024 |
| `SPACEMIT_VSLAM_SPARSE_FISHEYE` | `1` | 双等距鱼眼且不开线特征时，按点去畸变 |
| `VIO_SDK_IMU_TAIL_LIMIT_MS` | 按采样率计算 | 默认容许 1.5 个 IMU 采样周期，限制在 12 到 50 毫秒之间 |
| `VIO_SDK_ASYNC_INITIALIZATION` | `0` | 异步执行惯性初始化 |
| `VIO_ASYNC_KEYFRAMES` | `1` | 启用异步关键帧优化 |
| `SPACEMIT_VSLAM_KEYFRAME_DISPLACEMENT_PX` | `20` | 触发关键帧的位移阈值，允许 5 到 200 像素 |
| `SPACEMIT_VSLAM_LK_ITERATIONS` | `30` | 单层光流迭代上限，允许 1 到 30 |
| `VIO_LK_RVV` | `1` | 使用已编译的 RVV 光流内核，设为 0 可回退到 OpenCV |
| `VIO_WEAK_SUPPORT` | `1` | 地图观测不足时，在附加约束下尝试估计位姿 |
| `VIO_RECOVER_BEFORE_RESET` | `1` | IMU 连续且跟踪超时时，在重置前尝试强制关键帧 |
| `VIO_RECAPTURE_KEYFRAME` | `1` | 强制关键帧的时序跟踪失败时，尝试从当前双目重建特征 |
| `VIO_MAX_INERTIAL_ONLY_MS` | `1000` | 仅靠惯性传播的时间窗口，允许 1000 到 10000 毫秒 |
| `VIO_SDK_AP3P` | `0` | 满足求解条件时使用 AP3P |
| `VIO_SPLIT_GENERATION` | `0` | 对满足条件的滑窗分批更新地标 |
| `OPENBLAS_NUM_THREADS` | `1` | 未指定时限制 BLAS 线程数 |

默认关键帧间隔为 7 帧，跟踪支持不足时可提前触发。初始化后满滑窗最多迭代 6 次。
升级已有构建目录时检查 CMake 缓存中的 `SPACEMIT_VSLAM_KEYFRAME_INTERVAL` 和
`SPACEMIT_VSLAM_FULL_WINDOW_MAX_ITERATIONS`，旧缓存会保留原来的值。

关闭 `Options::asynchronous_processing` 会同时禁用异步初始化和异步关键帧。
异步双目关键帧通过估计器校验后，建图后端按该帧的原始时间戳、图像和立体观测入图。
被丢弃的候选帧不会写入地图。离线建图可设置 `Options::mapping.asynchronous=false`，
等待每个已接收的关键帧完成全局建图。
后端默认继承进程的 CPU 掩码。需要绑核时可设置 `VIO_BACKEND_CPU`，核号必须在掩码范围内。

## 在应用中使用

将 `CMAKE_PREFIX_PATH` 指向安装目录，在应用的 CMake 工程中加入以下内容。

```cmake
find_package(spacemit_vslam CONFIG REQUIRED COMPONENTS functional status map_io)
target_link_libraries(my_app PRIVATE spacemit_vslam::spacemit_vslam)
```

使用 CosPlace 时，改为请求 `COMPONENTS functional cosplace` 并链接
`spacemit_vslam::place`。两个库导出同一组符号，每个进程只选一个。
运行时确保安装目录下的 `lib` 可被动态链接器找到。

应用只需包含 `#include <spacemit_vslam.h>`。调用 `Session::GetStatus()` 可读取跟踪来源、
状态原因和最近观测时间。需要机身位姿时，在双目惯性模式下、首帧图像送入前调用
`ConfigureRobotFrame()`，传入从 `base_link` 到标定坐标系的实测外参 `rig_from_base`。
通过 `GetRobotState()` 读取机身状态，使用位姿前请检查 `odom_from_base` 是否有值。

按[会话示例](test/session_status_test.cpp)填写相机标定，创建
`spacemit_vslam::localization::Session`。新代码使用下列接口，旧版 SDK 的函数和枚举名
仍可使用。请在同一线程按时间顺序提交传感器数据，所有时间戳使用同一单调时钟。

1. 双目惯性模式下，设置 `Options::input_mode` 为 `InputMode::kStereoInertial`，
   创建会话后依次调用 `SubmitImu()` 提交 IMU 样本。纯双目模式可跳过这一步。
2. 将一对图像传给 `Process()`。左右目时间差需小于 1 毫秒。通过 `GetStatus()`
   检查当前跟踪状态，再读取返回结果中的可用位姿。
3. 需要保存视觉地图时，配置 CosPlace 和 ALIKED 并启用 `Options::mapping.enabled`。采集足够的关键帧后，
   调用 `SaveMap()`，从回调结果中取得保存路径和版本。
4. 需要重定位时，调用 `CaptureObservation()` 拷贝当前双目图像，将快照与已保存的
   地图信息传给 `Relocalize()`。收到回调后，检查 `OperationStatus::kSucceeded`
   以及会话和重置编号，再使用返回的位姿。

同一会话一次只接受一个地图任务。回调中请勿重入或销毁当前会话。
保存时请指定尚不存在的目标目录。学习特征地图至少需要一个视图包含 20 个有效三维点。
`SaveMap()` 保存当前在线快照，学习特征使用 `map.bin`。原生 ORB 快照使用 `map.yaml`。
地图加载时校验相机内参、外参和描述子类型。更换矫正方式或模型后应在新目录重新建库。

## 从整段录像导出最终轨迹

1. 在离线进程设置 `SPACEMIT_VSLAM_DETECTOR=gftt` 和 `SPACEMIT_VSLAM_MAX_FEATURES=512`。
   设 `options.mapping.enabled = true`、`options.mapping.asynchronous = false` 和
   `options.asynchronous_keyframes = false`。将 `options.mapping.telemetry_directory`
   指向尚不存在的 `visual/pose_graph` 目录。
2. 创建 `Session(rig, options, MapOutput::kTrajectoryOnly)`，按曝光顺序输入 IMU 和双目帧。
   后端从地标体素和视锥选候选，用图像块匹配和 PnP 验证回环，再优化位姿图。
   此过程无需模型。兼容字段 `loop_verify_learned` 不参与计算。
3. 末帧后调用 `FinalizeTrajectory(&admitted_stamps_ns)`，等待最终优化和导出完成。
   返回值为保留的 rig 位姿，时间戳列表包括后续被裁剪的关键帧。原生文件
   `keyframes_map.tum` 记录 IMU 位姿，SDK 已转换到 rig。不要重复应用 IMU 外参。
4. 由 ROS 用最终锚点校正逐帧位姿，保存轨迹后再选择建库曝光。另建关闭 mapping 的会话，
   配置模型，用 `BuildLocalizationMap()` 按固定的视觉坐标系位姿和对应双目图像写库。
   点云和规划图使用同一条轨迹的重力对齐结果。导航加载已有地图时沿用实时跟踪默认值。

在线快照模式将诊断信息保存在 `telemetry_directory/run_*`。重置会启用新目录和新坐标系。
离线轨迹模式直接占用指定目录，一次回放使用一个新路径。

许可证及第三方说明见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
