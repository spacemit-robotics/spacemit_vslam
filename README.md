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

默认安装目录为 SDK 根目录下的 `output/staging`。K3 构建会生成以下文件。

| 相对路径 | 用途 |
| --- | --- |
| `include/spacemit_vslam.h` | 标定、跟踪、会话状态、机身位姿、地图读写及重定位 |
| `lib/libspacemit_vslam.so` | 双目跟踪、回环和轨迹优化 |
| `lib/libspacemit_vslam_place.so` | 支持 CosPlace + ALIKED 建库和重定位的会话 |
| `bin/vio_aliked_las2` | 为学习特征地图提供局部特征和深度的辅助进程 |

## 下载和配置模型（可选）

仅跟踪和优化轨迹时无需 ONNX 模型，可以跳过本节。
使用 CosPlace 和 ALIKED 建图或重定位时，请在运行前用启动应用的账号从 SpacemiT 模型库
单独下载以下文件。使用已有地图时，模型版本须与建图时一致。

表中的保存路径均相对于 `~/.cache/models/vision/`。

| 模型下载 | 保存路径 | 用途 |
| --- | --- | --- |
| [LAS2][las2] | `LAS2_M_288x384.fp16.onnx` | 为未通过双目 LK 匹配的 ALIKED 点补充视差 |
| [CosPlace][cosplace] | `cosplace/cosplace_resnet50_512.q.onnx` | 检索候选场景 |
| [ALIKED][aliked] | `aliked/aliked-np_fp16.func.onnx` | 提取局部特征（500 个关键点） |

[las2]: https://archive.spacemit.com/spacemit-ai/model_zoo/vision/stereo_depth/LAS2_M_288x384.fp16.onnx
[cosplace]: https://archive.spacemit.com/spacemit-ai/model_zoo/vision/cosplace/cosplace_resnet50_512.q.onnx
[aliked]: https://archive.spacemit.com/spacemit-ai/model_zoo/vision/aliked/aliked-np_fp16.func.onnx

也可以在板端执行以下命令。已有同名文件会被保留。

```bash
models="$HOME/.cache/models/vision"
url="https://archive.spacemit.com/spacemit-ai/model_zoo/vision"
wget -nc -P "$models" "$url/stereo_depth/LAS2_M_288x384.fp16.onnx"
wget -nc -P "$models/cosplace" "$url/cosplace/cosplace_resnet50_512.q.onnx"
wget -nc -P "$models/aliked" "$url/aliked/aliked-np_fp16.func.onnx"
```

`vio_aliked_las2` 使用 ExternalStereo 导出的 LAS2，按 RGB 各通道的均值和标准差
归一化。建图前请核对模型 SHA-256，避免混用同名的 tensor demo 模型。

```bash
sha256sum "$models/LAS2_M_288x384.fp16.onnx"
# aa4f22f0f2433dc317ae3fa028549b9e228200c117d95121e19cfa0f1615145a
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
    "las2": "../LAS2_M_288x384.fp16.onnx"
}
EOF
fi
```

启动应用前在同一终端中指定路径。VSLAM 不会自动扫描 SDK 模型缓存目录。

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
| `SPACEMIT_VSLAM_DETECTOR` | `fast` | 采用 FAST 网格选点，设为 `gftt` 可切换检测器 |
| `SPACEMIT_VSLAM_MAX_FEATURES` | `384` | 单帧特征点上限，允许 128 到 1024 |
| `SPACEMIT_VSLAM_SPARSE_FISHEYE` | `1` | 双等距鱼眼且不开线特征时，按点去畸变 |
| `VIO_SDK_IMU_TAIL_LIMIT_MS` | `30` | 图像时间戳与最后一个 IMU 样本之间允许的最大尾差，单位毫秒 |
| `VIO_SDK_ASYNC_INITIALIZATION` | `1` | 异步执行惯性初始化 |
| `VIO_ASYNC_KEYFRAMES` | `1` | 启用异步关键帧优化 |
| `SPACEMIT_VSLAM_KEYFRAME_DISPLACEMENT_PX` | `20` | 触发关键帧的位移阈值，允许 5 到 200 像素 |
| `SPACEMIT_VSLAM_LK_ITERATIONS` | `30` | 单层光流迭代上限，允许 1 到 30 |
| `VIO_LK_RVV` | `1` | 使用已编译的 RVV 光流内核，设为 0 可回退到 OpenCV |
| `VIO_WEAK_SUPPORT` | `1` | 地图观测不足时，在附加约束下尝试估计位姿 |
| `VIO_RECOVER_BEFORE_RESET` | `1` | IMU 连续且跟踪超时时，在重置前尝试强制关键帧 |
| `VIO_RECAPTURE_KEYFRAME` | `1` | 强制关键帧的时序跟踪失败时，尝试从当前双目重建特征 |
| `VIO_MAX_INERTIAL_ONLY_MS` | `1000` | 仅靠惯性传播的时间窗口，允许 1000 到 10000 毫秒 |
| `VIO_SDK_AP3P` | `1` | 满足求解条件时使用 AP3P |
| `VIO_SPLIT_GENERATION` | `1` | 对满足条件的滑窗分批更新地标 |
| `OPENBLAS_NUM_THREADS` | `1` | 未指定时限制 BLAS 线程数 |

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
保存时请指定尚不存在的目标目录。使用 ALIKED 建图时，至少需要一个视图包含
30 个深度有效的 ALIKED 特征点。若点数不足，请继续采集后用原路径重试。
已成功保存的地图不会被覆盖。

重定位需要由 CosPlace 和 ALIKED 生成的 `map.bin`。只有 `map.yaml` 或旧版二进制描述子的
地图无法直接加载。请用原始双目录像和对应标定在新目录重建地图，再将重定位指向新目录。

启用建图后，可将 `Options::mapping.telemetry_directory` 设为诊断日志根目录。
会话启动和每次重置都会创建独立的 `run_*` 子目录，保留之前的事件、统计和关键帧轨迹。
重置会改变跟踪坐标系。在新坐标系产生首个有效位姿前，请等待跟踪恢复。

许可证及第三方说明见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
