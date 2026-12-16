# 统一传感器输入 v1

范围是单入口 RGB、原始 Z16 深度和实际存在的 IMU 样本；同一 `FramePacket` 可交给多个消费者。这里只负责输入、来源和有效性，不给行走许可。执行代码仅在本目录；没有启动新采集或改盒端配置。

## 已核对来源

- `Scene_Capture/captures/20261109_165408`：`capture.json` 每批提供 D435i 同机 depth/color 内参、当轮深度尺度、设备报告的 depth-to-color 外参，以及每组 `depth_frame`、`rgb_frame`、时间戳和时钟域；图像为 `depth/f*.png`、`rgb/f*.png`。`first_points.npz` 是首帧派生点，不替代原图。此批可作原始深度坐标的正常回放。设备报告的外参已保留且有来源；本模块还缺该场景独立验证，因此行动用途的跨彩深像素查询暂拒绝，不把设备报告说成无效。
- `live_update.py` 动态批次：`samples/f*.npz` 中 `depth` 已经 `rs.align(color)`，`map_depth` 是融合历史米值。`result.json` 没有每帧时钟域。适配器保留对齐来源并标记时间域缺失，全部拒绝当前时序有效；不得把这批 `depth` 当原始深度或把 `map_depth` 当新观察。
- `evidence/door-source/20261109-122952` 和 `20261109-123144`：每批只有 11 张 Z16 抽样，`pair-*.jpg` 是缩放并拼接的预览，不是原始 SC0874 RGB。`result.json` 的 depth 到帧时间是 host monotonic，RGB 只有最近到帧绝对差，没有自身时间与帧号；尺度从更早的 `scale.json` 读取，不是当轮查询。没有 SC0874 内参和跨设备外参。本入口只输出深度图和已知元数据，时序与空间关联拒绝。
- 没有真实 IMU 落盘记录。实时入口仅在显式 `--motion` 且设备实际产生 motion frame 时解码 gyro/accel；普通回放 `imu_status=missing`。

## API 与字段

`SceneCaptureReplay(folder)`、`DoorDepthReplay(folder)`、`RecordedReplay(folder)` 和显式启动的 `RealSenseInput()` 都迭代 `FramePacket(meta, rgb_bgr, depth_z16)`。`SharedInput(source).subscribe(callback)` 注册多个同步消费者；`subscribe_status(callback)` 接收 EOF 或错误事件。`run()` 只读取一次源，不重发末帧；每个消费者拿独立只读图像和元数据快照。`RecordWriter(folder).write(packet)` 写无损 PNG 与 `frames.ndjson`，以独立记录索引保存图像；切换 session、序号重启不会覆盖前帧。`RecordedReplay` 校验文件 SHA256、图像类型/尺寸，保留原时间，强制关闭实时行动有效标记。

每帧 `meta` 包含 `run_id`、`session_id`、`sequence`、原 `timestamps` 和时钟域、`received_monotonic_ns`、`calibration.batch_id/version/intrinsics/depth_scale_m`、`pair_error_ms`、`source` 路径、RGB/深度各自原始帧号与设备报告、`imu/imu_status`、`coordinate` 和 `validity`。原记录没有接收时间时保持 `received_monotonic_ns=null`，不把离线解码完成时间冒充原到帧时间；原时间戳保持原值。`validity.depth` 只表示 Z16 与尺度可读，`depth_geometry` 另要求同批深度内参与 run/session 归属一致；`live_actionable` 在静态元数据中始终为 false，实时消费时必须调用 `evaluate_packet(packet, now_monotonic_ns=..., timebase_id=..., max_age_ms=...)`。评估方传入自己所在进程的 `RECEIVE_TIMEBASE_ID`，不能从待检帧复制；它必须与帧中 `source.receive_timebase_id` 相等。该时效按设备接收时钟估计，是原观察年龄的乐观下界。统一序号和任一路真实设备帧号重复/倒退、已知帧号后突然缺失、时间戳/接收时间非有限数或负数、时间倒退、跨时间域/设备来源、配对过远、真实到帧迟到、源断流间隙均拒绝；原格式从未给设备帧号时标记 `frame_identity=unknown`，不捏造。后续独立新帧可恢复，切换时钟域必须开新 session。离线解码慢不算原始断流。实时取流超时抛错，不复用旧帧。

`ReplayClock` 是另一个可注入评估时钟：默认用调用方显式 `advance(ms)` 和源帧时间推进，也可传 `now_ms` callable 共用主控的回放时钟。`observe(packet)` 用原源时间和本 epoch 锚点计算观察时刻，单列 `decode_lag_ms`，慢解码不会续期；双设备明确记录共同主机到帧时间时，以该时间推进，原设备时间仍原样留在 `timestamps`。重复同帧不会改首次时刻。`fresh(packet, max_age_ms)` 在暂停后随 clock 推进而过期，`seek(source_ms)` 换 epoch，旧帧立即失效；切换 session 必须换 epoch。CLI 默认将 `replay_clock` 写入 NDJSON。实时 IMU 样本写自己的帧号、来源设备、时钟域、单位和未与 RGB 同步的状态；非有限值或来源缺失标为 invalid。记录器只保存入口实际收到的 IMU 样本，未验证其完整采样频率。若只有 motion 帧而 RGB-D 超过 timeout，实时入口报断流；motion 缓冲最多 512 条，丢弃数写入元数据。实时入口使用同目录进程锁；强杀后可能遗留，报错会显示 PID，核对进程不存在后人工清除锁。启用运动流、共享设备与断流处理尚未在盒端实测。

`depth_pixel_to_optical_m(u,v)` 保留原始深度相机 x 右、y 下、z 前，单位米。`optical_to_nominal_left_up_forward(xyz)` 明确换成 x 左、y 上、z 前的轴约定；这不是安装外参或世界坐标。深度畸变非零而未校正时拒绝直接反投影。`depth_to_rgb_pixel()` 仅接受同批、同内参版本的已验证外参，并检查实测深度在验证范围内；不能用 resize 代替配准。

## 复现

在项目根目录、具有 `numpy` 和 `opencv-python` 的 Python 3.11 环境运行：

```powershell
py -3.11 -m unittest discover -s Main_Control/sensor_input -p test_input.py -v
py -3.11 Main_Control/sensor_input/audit.py Scene_Capture/captures/20261109_165408 --door-depth Main_Control/sensor_input/evidence/door-source/20261109-122952 --dynamic Scene_Capture/captures/20261109_213545_dynamic --output Main_Control/sensor_input/evidence/replay-audit.json
py -3.11 Main_Control/sensor_input/cli.py --scene Scene_Capture/captures/20261109_165408 --limit 2
py -3.11 -m Main_Control.sensor_input.cli --scene Scene_Capture/captures/20261109_165408 --limit 2
py -3.11 -m Main_Control.sensor_input.producer_cli --file Scene_Capture/captures/20261109_165408 --summary Main_Control/sensor_input/evidence/producer-audit.json
py -3.11 Main_Control/sensor_input/build_owner_patch.py generate
py -3.11 Main_Control/sensor_input/build_owner_patch.py check --workspace <Eyes根目录>
py -3.11 Main_Control/sensor_input/build_owner_patch.py apply --workspace <Eyes根目录>
py -3.11 -m unittest discover -s Main_Control/sensor_input -p test_owner_patch.py -v
```

当前摘要见 `evidence/replay-audit.json`：112/112 帧时序及原始深度有效，配对差约 9.61–10.60 ms；跨像素 0/112，IMU 0/112。两批门实验各保存 11 张 Z16，原始 RGB 各 0 帧，时序及跨设备空间关联各 0 帧；原报告每批的 179 个配对数是当时程序统计，不等于本地保存 179 对原图。动态批次 504 个样本均标明 `aligned_color_pixel`，因缺每帧时钟域而 0/504 时序有效。摘要保存 Python/NumPy/OpenCV 版本及 Scene Capture 清单、两批门原记录、原采集程序、样本集合的 SHA256；复制的两份 `depth.log` 为空文件，不能从其恢复原设备帧号。这是既有真实数据回放和软件验证，不是盒端连续运行或佩戴验收。

## 盒端接入与当前边界

主控 2026-11-10 只读核到唯一盒端旧 owner 为 `/home/mylin/Desktop/Eyes/camera-imx708-validation/app/dual_rgb_depth_check.py`，同目录有 `imx708_focus.py`；根目录旧脚本已移除。焦点配置在 `/home/mylin/Downloads/peizhi/camera-imx708/focus-capture.json`。本模块的 [当前源快照](evidence/producer-source/dual_rgb_depth_check.py.txt)、[可应用补丁](owner_integration.patch)与 [补丁生成/核验脚本](build_owner_patch.py) 只供主控审查，未改盒端。补丁已在本机临时应用、编译及默认只读预检通过。公开入口只有上方的 `generate → check → apply`；`check/apply` 先核原 owner 文件原始字节 SHA256 `8323b5e0f61ca3aa9d8e20ab4d6f4b6d3124ed31330ccc44278728b3389c0170`、本轮审核的焦点脚本 SHA256 `bd5d40b32c3dd1ab33363dcc6ef67ef348a7bf59a8c6d2d95eca7d4dd98f30fb`，再核发布补丁 SHA256 `c80e1f86b412007f39416bd40252cad4f5acd8079c3f78311eb6b7903953a687` 和生成内容，最后才运行 `git apply --check/apply`。源末尾增行也会拒绝；错误给出 expected/actual，文本可见时附简短差异。不得单独使用裸 `git apply` 跳过这些版本门。审核参考的焦点配置快照 SHA256 为 `e44a7a51b23836cfcc62ebfb7384dbd1744f2e644601017425ab766cb55b67ad`；它只锁住本地审核证据，盒端可调运行配置不按此哈希强制冻结。

旧的无参数调用仍等同于经过同一原始字节和补丁哈希门控的 `generate`；文档推荐显式写出三个阶段。当前 [owner_path.py](owner_path.py) SHA256 为 `25b73bdf857726bebf2df284df82a177a09a3c35c3eba2ed662e1fcf03924ca6`。生成/应用只依据锁定的 owner 快照；审核用的焦点配置 JSON 是静态参考，不能误当盒端运行配置已固定。

候选 owner 会在任何 `mkdir`、焦点导入、相机枚举或 I²C 之前调用 [owner_path.py](owner_path.py) 预检。`run_id` 必须是单个可用目录名：拒绝 POSIX/Windows 绝对路径、盘符、UNC、斜线与反斜线、`.`/`..`、系统保留名、尾部点/空格及不可用字符；正常中文单名保留。相机模块、`results/rgb-depth-check`、最终 run 目录都按 Eyes 根的完整预期路径检查，兄弟目录别名或链接也拒绝。只有明确 `--device --profiles <本轮档案.json>` 才导入焦点模块、打开相机与触发 I²C。补丁按主控将本模块程序部署为 `/home/mylin/Desktop/Eyes/sensor_input/` Python 包编写，运行时须让 `/home/mylin/Desktop/Eyes` 在 Python 搜索路径中（补丁已显式加入，外部部署亦可设 `PYTHONPATH`）；这个部署尚未执行，正式目录由主控核定。`--profiles` 是本轮尚待核验的采集元数据，应放在 `Eyes/sensor_input/results/<run>/`，不冒充 `peizhi` 中已确定的固定配置。部署时仍须保持唯一 owner，不能让另一个程序同时开两路设备。

本次版本门的本地证据见 [owner-patch-audit.json](evidence/owner-patch-audit.json)：`test_owner_patch.py` 6 项通过，1 项 Windows 符号链接创建因权限跳过；同父目录别名判定另用路径替身测试通过。父级 Astra 报告已用真实 Windows Junction 将 `results/rgb-depth-check` 指向同父目录另一区域，预检拒绝且目标仍为空。本次只读取真实批次前 2 帧验证双消费者文件路径；原有 112 帧结果仍为旧轮证据，未在本轮重跑。

`producer.py` 的 `ProducerAdapter` 接收本轮 `profiles` 与注入的原始有序帧对 provider，按 `file`、`device` 或 `synthetic` 标明来源；设备模式需显式 `allow_device=True`，它本身不打开设备。`from_scene_capture()` 用同一适配器读取 112 帧 D435i 原始 PNG，保留原帧号/时间、同机 `system_time`，主机到帧字段保持 null。[生产者回放摘要](evidence/producer-audit.json) 为 112/112 帧时间和深度几何有效，跨像素 0/112；两个消费者共享一次读取，获得隔离副本。文件路径不导入旧 owner、焦点函数或 SDK，也不调用 `VideoCapture`/子进程，已在测试中断言。

本轮 `profiles` 须明确 `run_id/session_id`，两路各有 `device_id`、`identity_kind`、实际输出 `size_hw`、本轮内参或 null、共同 `host_timebase_id`；可得的 `fps`、`format`、`processing_chain` 和 `profile_provenance` 也逐项记录，未知为 null。每帧 `source.stream_profiles` 保留期望的完整小档案，`source.observed_sample_context` 保留两侧实际收到的 run/session、物理身份、原设备帧号/时间和主机时基；错来源被拒绝时仍能查到实际身份。深度尺度只接受显式 `scale_provenance=current_profile`，其他来源在设备模式保留为 null。SC0874 身份可用实际 sensor-id/CSI 端口定位并注明 `identity_kind=sensor_port`，不能冒称未知序列号。现行 Argus 经 `nvvidconv` 交给 `cap.read()` 的原始 BGR 是 960×540，来源于 2304×1296 传感器输出，不能直接把 2304×1296 内参套在 960×540 像素上。D435i stdout 为 640×480 Z16。缺 SC 内参时仍能显示原 BGR；缺当轮深度尺度则不能用原 Z16 计算米值，缺两机已验证外参则拒绝跨像素关联。

`owner_hook.py` 的 `DualOwnerHook.on_color_read()` 和 `on_depth_bytes()` 分别接在旧 `cap.read()`、`proc.stdout.read()` 后，记录原数组、两路原设备帧号（旧 V4L2/GStreamer 未提供时为 null）、设备时钟（未读到时为 null）及同进程 `time.monotonic_ns()` 到帧时间。`start()` 在采集前启动唯一 `SharedInput` 线程，收到配对即分发；有界队列满时显式报错，不等 12 秒列表结束。`received_monotonic_ns` 使用两路更早的到帧时间，送达时间另记，迟到帧拒绝时效。读错调用 `fail()`、静默停更会超时并通知 status 消费者；新 session 重新建立 hook。补丁给本轮 `v4l2-ctl` 子进程加 25 秒时限和 3 秒强制结束窗口，避免 worker 尚未登记进程时的卡读竞态；仍需由盒端外层用有限进程窗口运行设备命令，因为 `cap.read()` 在驱动异常时可能阻塞。后续经主控审查、profile 实际核验后，可用 `timeout --signal=TERM --kill-after=3s 35s python3 /home/mylin/Desktop/Eyes/camera-imx708-validation/app/dual_rgb_depth_check.py --device --profiles <本轮profile.json>` 启动；本轮没有执行。设备故障退出与实时吞吐尚待盒端实测。旧程序的 JPG/拼图仅保留预览用途，不能冒充原 RGB。

本轮执行为 GPT-6 Sol xhigh，父级关键复核为 GPT-6 Astra xhigh。原 13 项及新增 6 项回归测试通过；交付边界是软件接线、既有真实文件回放与合成双设备逻辑，不包含新现场彩深配准、盒端连续采集、佩戴行走或声振验收。

## 一次集中标定采集（待用户现场统一安排）

固定最终拟使用的相机相对位置，单次记录棋盘格或可追踪标定板在近、中、远距离及画面四周的原始未缩放 RGB、原始 Z16、各自内参、深度尺度、两路原帧号、时间戳/域、到帧时间、设备序号与同一 session；不要先拼图或 resize。至少保留 5 个同步视角、30 个可核查同名点，最后 2 帧留出独立验证。对 SC0874＋D435i，可整理为与 `capture.json` 相同的本批结构，但 `devices` 须分别列两机，`streams.rgb/depth` 分别记录各自 `device_serial` 与实际共同主机到帧时基 `host_timebase_id`，每个 `samples` 行还须有 `rgb_host_arrival_ms/depth_host_arrival_ms`。双设备没有这些字段时拒绝同域推断；不能复用 D435i 彩色内参。按 `calibrate.py` 的 JSON 格式标记 `batch_id` 和 `matches[{sample_id,depth_uv,rgb_uv}]`；工具从原 Z16 读取每点深度，求 depth-to-RGB 外参，并检查留出误差、覆盖和深度跨度。当前 3 像素留出误差和覆盖阈值只是首轮工程门限，需随样板验证调整；代码中的 0.2–8 米仅限制求解输入异常，不宣称 D435i 的产品有效量程。未达到门限只报错，不输出 `verified`。SC0874 现有门实验缺原始 RGB 和内参，不能用于该标定。单元测试中的标定成功样本为合成几何，只验证求解器。

```powershell
py -3.11 Main_Control/sensor_input/calibrate.py <同批原始采集目录> <人工复核对应点.json> --output <验证结果.json>
```

本次未做该现场采集，未产出已验证的跨设备标定，也未测试实时 IMU/盒端硬件入口。
