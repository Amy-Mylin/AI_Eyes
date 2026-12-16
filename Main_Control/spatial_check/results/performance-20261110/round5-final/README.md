# 固定机位空间检查（离线工作版）

范围：深度原坐标中的固定前向直通道。世界坐标 x 正向镜头左、负向镜头右，y 正向上、z 正向前；米。v1 输入沿用 `scope.left_m` 表示 x 最小值、`scope.right_m` 表示 x 最大值，名称不是物理左右；输出的 `negative_x`/`positive_x` 和 `x_min`/`x_max` 按数轴解释，展示端再映射镜头左右。相机姿态从实际地面拟合并结合安装高度，人体宽、高、前后厚和每侧行动余量均须有各自来源。此版不判断侧身、转弯、动态行人或真人行动许可。

## 输入与运行

`check.py input.json --out result.json` 读取 `spatial-check-input.v1` 和原始 Z16 PNG。输入含 `depth`（png、scale_m、source）、`intrinsics`（当前流宽高、fx/fy/cx/cy、distortion_model、五个 coefficients、source）、`camera_to_world`（4×4 刚体矩阵、source）、`scope`（left/right/near/far/cell_m、cell_source、source）、`body`（width/height/depth/clearance_m、各自 source）、`frame_monotonic_s`、`evaluation_monotonic_s`、`max_age_s`、`max_age_source`。还须带 boot_id、session_id、evaluation_mode、age_origin。`example_synthetic/input.json` 给出完整例子。旧 `check.py` 命令入口保留；输出升为 v2。

只接受 SDK 报告 `none` 或 `brown_conrady` 且五个畸变系数全零的当前深度流。非零畸变需先使用有依据的 SDK 反投影或去畸变。2026-11-09 只读查到的 D435i 640×480 Z16 15fps profile 为 `distortion.brown_conrady`、系数全零；这份新查参数不能自动归属早前门开关记录。

先用 `calibrate_floor.py depth.png intrinsics.json --roi X0 Y0 X1 Y1 --scale-m ... --height-m ... --out pose.json` 拟合实际地面。ROI 仅指定候选地面，量具高度与拟合残差用于拒绝不可靠结果。姿态输出再写入空间输入的 `camera_to_world`。安装视角、地面覆盖、量具净宽及人体参数当前均待真实采集核对。

## 输出合同 v2

`verdict` 为 `通过候选`、`空间不足` 或 `未知`；`movement_permission` 固定为 false。`reason`、`blocked_z_m`、`unknown_z_m`、`segments` 指出逐纵深段的状态；`corridor_issues` 逐格给出 x/z 边界、缺失高度格和原因。`row_borders_x_m` / `row_widths_m` / `narrowest_observed_width_m` 是中心连通已观测空隙的网格下界。`boundary_measurements` 另列同一纵深/高度片左右实体可见内侧表面点的世界坐标、像素、近边支持数、采样间距与未标定误差；有双侧支持时 `measured_edge_clearance_m` 为这些点间距的最小值，缺边或过期为 null。它是可见点间距，不是物体身份确认、完整边缘或椅子真实净宽。`boundary_support_by_layer` 显示只有单侧或两侧均缺失的片段。`required_width_m` 是人体宽加两侧余量，`body_center_z_range_m` 使用前后厚度约束本段内身体中心范围。`grid`、`floor_returns_per_third`、`obstacle_returns`、`ray_counts` 保存判据，`resolution` 明示网格和测量假设。`sources`、`scope`、`body` 保留来源和输入。所有输出可用严格 JSON 编码，无 NaN。

本版按水平网格 `cell_m`、高度同尺度的体素检查。每格三等分横向子格，每个高度子格至少一条有效返回之前的空闲射线，地面每个横向子格至少一个真实返回；至少三个障碍返回判受阻。射线之间不是直接测量，结果需与量具和真实场景核对。观测到的宽度会随网格取整收缩；边界外、返回后方、丢深度、帧过期均保持未知。无完整依据时不会输出通过候选。

`live` 模式强制要求 `age_origin=host_monotonic`，评估与帧的 boot/session 相同；`offline_replay` 强制 `age_origin=offline_injected`。超过 `max_age_s` 或时间逆行即撤销旧判断。只有 live 结果才输出 `valid_until_monotonic_s`，且仅供显示端及时失效，不是允许行走的期限。离线注入帧龄不能冒充现场延迟。网格 0.05 米、最大帧龄 0.5 秒、各采样计数和地面容差均为当前开发值，输出保留来源/假设，正式容限与余量须在验收前结合量具和用户条件商定。

人体参数或余量未定时，可把数值留 null、来源写“待实测/待商定”，并在 scope 填 `measurement_height_m` 及其 `measurement_height_source`。程序只报告该高度内的几何边界，`body_parameters_status=pending`、`required_width_m=null`、`verdict=未知`，不补造身体尺寸。采集本身也允许此状态。

## 集中采集准备

准备 `setup_template.json` 的实际安装高度与固定方式、场景、量具和人体来源，填入新文件。用户启动现场轮次后，操作员在盒端运行：

```text
cd /home/mylin/Desktop/Eyes/spatial_check
PYTHONPATH=/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581/ python3 capture.py --setup /home/mylin/Downloads/peizhi/spatial_check/setup.json --out /home/mylin/Desktop/Eyes/spatial_check/results/spatial_capture_YYYYMMDD
PYTHONPATH=/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/pyrealsense2-2.58.1.10581/ python3 capture.py --start --setup /home/mylin/Downloads/peizhi/spatial_check/setup.json --out /home/mylin/Desktop/Eyes/spatial_check/results/spatial_capture_YYYYMMDD
```

第一条只预检 JSON，不导入设备 SDK、不启流。`--help` 同样不启流。先根据 `setup_template.json` 完成现场安装高度、固定方式、量具和场景记录，经确认后作为固定配置保存至 `/home/mylin/Downloads/peizhi/spatial_check/setup.json`；模板的 null 值不能冒充现场 setup。该文件尚未建立，未完成现场预检。第二条只在与相机及双路采集负责人协调释放共享设备后执行；操作员按提示依次输入“空地、宽、窄、放回、后方阻挡、缺测、恢复”再采各 3 秒。输入 `skip 标签` 才跳过并记录原因，拼错会重提示，`q` 结束。脚本不改系统、不停止其他进程；异常退出时只在 `finally` 停止本进程启动的 pipeline。默认 640×480 Z16 15fps，可按当轮实际流改参数；可加 `--with-color` 保存同一 D435i 的 RGB 原始参考图，此图不是 SC0874，也不能当跨相机对齐证据。

盒端源码位于 `/home/mylin/Desktop/Eyes/spatial_check`；已核的 `pyrealsense2` 子包和 wheel 归档在 `/home/mylin/Desktop/Eyes/d435i/vendor/artifacts/`，历史 D435i 文件在 `/home/mylin/Desktop/Eyes/d435i/results/`。预检只查 setup JSON，不导入 SDK，也不证明设备或现场流可用；正式采集时以当轮启用 profile 为准。

输出目录 `manifest.json` 含 session_id、boot_id、固定安装/人体/量具记录、当前启用流内参和实际畸变名称/系数、深度尺度、设备序列号及每段标签。启动时保存 5 帧原始 Z16 预热帧并标为不参与检查。每段在开始前排空队列，记录丢弃帧数、序号/SDK 时间基准，并拒绝序号或同时间域时间不晚于基准的旧帧，避免把操作员摆放期间的积压帧当新场景。每段记录开始/结束单调时间、逐帧原始 Z16 PNG、帧序号、SDK 时间与时间域、主机单调纳秒及有效深度像素数；每帧落盘后即更新 manifest。段末另存 0.3—4 米可视化灰度预览，便于挑地面 ROI。超时计数、无帧段及中断失败原因均保留，已得帧不会因异常丢清单。操作员在每段结束记录量具净宽米数与摆放备注；未测填 null。采集需核对 D435i 当前设备和范围，不用只读发现的参数替代当轮采集 profile。真实数据须先核地面、视野、净宽和误差，之后才能谈现场效果。

采集后先从同一 session 中选有效地面帧拟合姿态，确认量具高度和地面残差，再填写带 `source` 的 scope JSON。用 `prepare_input.py manifest.json --stage 宽 --frame-index 0 --pose pose.json --scope scope.json --out input.json` 生成单帧输入，随后运行 `check.py input.json --out result.json`。`prepare_input.py` 只读磁盘、不访问设备；`--age-s 1` 可注入过期帧（默认最大帧龄 0.5 秒）验证撤销。生成的输入保留 boot/session、帧序号和 SDK 时间域；离线帧龄是测试注入值，不能冒充现场处理延迟。

## 合成样例与验证

`example_synthetic/depth_z16.png`、`input.json`、`result.json` 由 `make_synthetic_example.py` 生成，完全合成的双侧宽裕障碍场景；结果显式标 `synthetic: true`，可见点间距约 0.700 米、判断为通过候选，仅供展示端读取字段和离线回归。运行 `py -3.11 -m unittest discover -s Main_Control/spatial_check -v` 可检查宽、窄、错位、单边、遮挡、后方阻挡、缺失、过期和恢复，以及地面拟合的合成倾角、墙面与退化点。这里的 0.4 米人体宽度、0.05 米每侧余量等全是 synthetic/provisional，不是实测人体数据或安全阈值。

## 连续局部引擎接口（开发版）

2026-11-10闭边修复状态：在原七帧合成首交Z16、位姿、人体与阈值冻结的条件下，`SpatialEngine.update` 保持直行→遮挡观察→左绕→侧路阻挡观察→单视角清除仍观察→正面回扫恢复左绕→侧面复看左绕。旧浮点闭边问题曾漏掉每条候选路径回接端row39、col13–20的8格；局部修复后，独立整数毫米有理数闭边oracle与引擎来源格完全一致：f1为312格，f3/f6/f7各387格。对这8格逐个注入过期旧观测、未知或受阻，经公开update均撤销绕行；仍有效但更早的10.20秒来源会把路径/开发回放期限收紧到10.20秒，恰在10.19秒评估时到期则撤销。32项离线测试以警告视为错误通过。这只证明冻结合成场景和软件分支，尚不是现场可走或整机验收。[修复证据与五轮日志](results/closed-boundary-20261110/说明.md)；[原失败审计](results/resume-20261110/说明.md)保留。

`engine.py::SpatialEngine.update(spatial_input, base_dir, pose, task, person_conflict=None)` 顺序接收同一原始深度帧、探索侧 `tracking/reference_epoch/T_anchor_camera/frame_id/valid_until_ms` 位姿、独立任务与身体方向。相机 yaw 不推导身体方向。任务还须提供锚点坐标中的起终点、有限地图范围、姿态跳变界、地图有效期、方向容差及各自来源；缺项或失效返回观察状态。`engine.py events.jsonl --out decisions.jsonl` 是离线入口，每行含 `spatial_input`、`pose`、`task` 及可选 `person_conflict`。调用只读已有 PNG，不启动设备。

每个返回顶层沿用 `spatial-check-result.v2`，`movement_permission` 恒为 false。另含 `development_decision`，其独立 schema 为 `spatial-development-decision.v1`：`action` 取 `advance/detour_left/detour_right/wait/observe`，带 `candidate_path_xz_m`、来源帧、session、epoch、任务/人体/地面依据、坐标、帧龄来源及期限。只有输入显式 `evidence_type=synthetic_first_hit_z16`、`development_fixture=true`、`evaluation_mode=offline_replay`、`age_origin=offline_injected`，且有效位姿/身体/任务与候选扫掠共同成立，才会给 `synthetic=true` 与 `actionable_in_replay=true`；真实输入永为 false。期限取当前原始帧、位姿和路径全部闭边相交来源格的最早到期时间，评估时刻必须严格早于期限。此接口仅供开发回放显式 fixture 适配，现场权限不从本模块生成。下游若需 `synthetic-guidance-approval.v1`，须由主控验证此独立 decision 后转换；不得把 `spatial-check-result.v2` 当交互批准。

局部图保留同一 boot/session/参考 epoch、人体与标定版本的有限帧，逐格记录来源与原期限。epoch 变化、跟踪丢失、位姿跳变、过期或重复旧帧撤销动作；未知格与图外不通行。同会话行人冲突不会因丢跟踪自行解除，必须有同域新帧明确解除。身体按固定任务方向的宽和前后厚加余量形成矩形，直行与四邻接绕行的每段都用矩形扫掠核实，包括入口、外侧及回接。此版拒绝身体转身，路径方向必须由任务和身体分别给出。真实112帧已通过当轮内参/尺度核原始深度并逐帧调用 `SpatialEngine.update`：95帧因缺已核地面、人体和任务方向而未知，17帧位姿未跟踪，112帧均无实际通行结论。现场仍需量具、安装和人体依据。

## PC离线性能边界（2026-11-10）

在冻结的640×480合成Z16、0.05米局部格和0.8米高/0.2米宽/0.2米厚、每侧0.05米余量条件下，`check.py` 将每纵深层的射线计算限制到该物理截面的保守像素投影范围，范围跨镜头时回退全图；计数改用整数直方图，边界测量只预筛实际障碍返回。原全高度、地面、占用与未知条件保持，七帧全部输出与旧版逐字段相同。Windows PC单线程、未包装的正常 `SpatialEngine.update` 三遍共21次中位约195毫秒、最大约309毫秒，旧版同机源码快照中位约1052毫秒。21次均低于0.5秒，11次低于200毫秒；这些是单调用离线结果，不是盒端实时或整机时延验收。

期限仍按源帧、位姿与路径所用格最早到期计算。无排队时，合成绕行帧f3在更新及JSON序列化后留给后续交付的期限约140—214毫秒，f7约141—215毫秒；交付/传输未测。若按每30毫秒一帧且FIFO串行处理，测得的CPU时长会形成积压，不能认为持续流可用。独立合成成人尺度诊断保持原Z16，把身体设为1.8米高、0.5米宽、0.3米厚及原余量，新版首帧约221毫秒、孤立末帧约1175毫秒且空间未知；不得把0.8米样例速度外推到真实人体。剖析、各轮源码及输入哈希、完整等价与复现命令见[性能证据](results/performance-20261110/说明.md)。
