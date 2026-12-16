# 空间检查与佩戴停步（阶段实现）

## 2026-11-15 当前入口：佩戴停步与短口令

电脑运行 `E:/AI_Eyes/AI_Visualization/start.ps1 -Classroom -NoBrowser`，打开 `http://127.0.0.1:4321/classroom.html`，选择实机并开始。开始前相机接好、已核倍思蓝牙耳机连接；当前已验证双向收放音模式。页面开始后会检查并按需启动唯一播报服务，再打开实时彩深与短口令收音，不用另开一串测试程序。

现行盒端入口为 `Eyes/spatial_check/releases/wearable_entry_6151c77e79ac/Main_Control/spatial_check/contract_candidate/run_live_contract.py`；配置沿用 `peizhi/control_stack/` 的 HFP 输出与蓝牙麦克风候选。只接收页面显式开始；暂停、继续、结束可以用短口令，结束收束本轮设备与自有子进程。无效 ready 但端口仍占用时不会另开播放器，启动阶段取消不继续开相机。

已有首次佩戴近椅完整“停”和第三轮三条短词各一次生效的实际记录。当前近物停步不依赖旧固定支架地面高度；完整脚前、左右通路、全身绕行及指定路线尚待验证。下方按日期保留旧包事实，当前正常启动以上述新入口为准。[三轮实测、修正及边界](../integration/results/wearable_first_20261115/首次佩戴核验.md) · [冻结发布](contract_candidate/results/wearable_entry_6151c77e79ac_deploy.json)

## 2026-11-14 当前入口：固定支架补看与局部空间检查

近地停步修复候选已放在盒端 `Eyes/spatial_check/releases/ground_alert_candidate_20261114/`，没有改动下方活动入口。它在原会话连续1901帧上将首次可信凸起提前到3189帧，同一危险段模拟播报一次并完播；移箱后的有限平整只屏显，真实蓝牙与用户实听待主控集中复验。[专项结果](results/ground_alert_candidate_20261114/核验结果.md) · [22文件清单](bundles/ground_alert_candidate_20261114_manifest.json)

当前发布`observation_ground_ebc308272835`，沿用开始/暂停/继续/结束入口。显式加载`/home/mylin/Downloads/peizhi/spatial_check/near-ground-fixed-stand-trial-v1.json`，以当前原生深度检查镜头垂足前0.50–1.10米、左右各0.30米的有限片段；凸起优先停步，平整表面只更新局部观察，不发通行许可。转动撤旧依据，停稳重建；计算完成再次核验500毫秒接收时钟期限，积压组丢弃，长停顿后的残留组不重标成新取像。当前音频配置为`peizhi/spatial_check/audio-observation-recovery-huayan-v1.json`，37条提示在`Eyes/spatial_check/assets/observation_recovery_huayan_v1`。活动包和停步修复候选均已验证能加载新配置。真实耳机的花言音色及新停步候选仍待同轮实听。[本轮阶段结果](results/recovery_ground_20261114/阶段结果.md)

11月13日三条补看/测距语音用户实听通过属于旧包`observation_recovery_97c87ee1b7ce`的历史证据，见[当日验收](results/recovery_runtime_20261113/验收结果.md)。下方旧发布路径按各自日期保留，不作为当前启动路径。

## 2026-11-13 当前教室整合入口

现行包`classroom_corridor_89241436d831`接入同帧空间网格、前向中心列分段原因和覆盖计数。电脑执行`AI_Visualization/start.ps1 -Classroom -NoBrowser`，打开4321教室页后选择实机并开始。固定彩绘墙候选配置归`peizhi/spatial_check/colored_wall_candidate.json`。一小时内的真实结果、通过范围及显示空窗问题见[阶段结果](results/corridor_integration_20261113/阶段结果.md)。

## 2026-11-12 房间近背景对照

`room_depth_coverage_review.py` 读取同轮原生RGB-D提取样本并对照走廊数据。冻结原生深度窗口x280:368、y180:310，房间159帧量程内有效88.3%，走廊宽/恢复36帧约3.2%；1.5米截面余量之后的有效首回波分别71.6%与约3.2%。到2米房间仅3.1%，首表面之后未确认。159组与提取包319成员校验一致，副本按真实房间会话放到Scene_Capture/captures。该批不带本场地地面/姿态，数据仅作光学视野对照。[数据及限制](results/room_depth_coverage_20261112/核验结果.md) · [对照图](results/room_depth_coverage_20261112/近背景对照.png)

## 2026-11-12 近段地面与有效区域

`ground_plane_review.py` 联合三张空地帧的近左/近右区域拟合，并在另四张固定像素上验证。候选仅适用于x±0.3米、z1.5–2.5米。宽位60格中完整地面从31格增至57格，全高度射线仍不足，完整通行结论未知。[数据、范围及24项检查](results/volume_capture_20261112/ground_plane_review/核验结果.md) · [同像素对照](results/volume_capture_20261112/ground_plane_review/近段地面对照.png)

正常输入的`camera_to_world`可选携带`ground_validity={source,x_min_m,x_max_m,z_near_m,z_far_m}`，坐标沿用该地面系。仅完整位于区内的格可使用地面返回，边界测量也限定于区内；区外近障继续保留，越界空格未知。区域变化触发连续空间引擎撤销旧地图。旧输入省略该字段时原有行为保留。本轮验证是PC文件运行，盒端当前发布尚未切换。

## 2026-11-12 远回波文件对照

`audit_far_returns.py` 验证走廊91帧原始记录，五代表帧的原`inspect`输出逐字段一致。另算未证实可信下界的远射线试验层，保持实际地面和近障统计。即便假设接纳全部远回波，宽位只补58格，仍345格未知；原近障逐格保留。全零、65535、无远回波与过期控制通过。近椅边缘连续报远的逐帧反例及地面外推问题见[核验结果](results/volume_capture_20261112/far_return_audit/核验结果.md)及[对照图](results/volume_capture_20261112/far_return_audit/远回波对照.png)。本轮是PC文件验证，正式通行仍未知。

## 2026-11-12 有限整段覆盖

下一轮集中补采入口已准备为盒端`Eyes/spatial_check/releases/capture-short-05ec89a3ead2/capture.py`。可选原阶段子集`--stages 空地 宽 窄 后方阻挡 恢复 --skip-measurements --with-color --seconds 5`，阶段由主控输入，量具和备注不提问；RGB额外保留实际帧号、SDK时间及时间域。两项假设备测试与盒端帮助入口通过，尚未新开相机。[准备依据](results/volume_coverage_20261112/capture_ready.json) · [盒端摘要](results/volume_coverage_20261112/orin_capture_ready.json)。

`review_volume_coverage.py` 复用同轮单椅原Z16、SDK内参、85厘米高度记录和两块地面候选ROI，在前方1.5–3米、横向±0.8米检查0.4/0.8/1.6米开发高度。九组结果全部保留未知及身体缺测，未给通行许可。第30帧对应已观测/受阻/未知为122/66/52、86/71/83、65/71/104。两地面ROI在部分帧不一致，结果属于候选姿态条件分析。

[实际覆盖图](results/volume_coverage_20261112/覆盖对照.png) · [汇总、哈希和原数据](results/volume_coverage_20261112/summary.json)。三档高度各自输出`h*_spatial_results.v2.jsonl`供既有空间页导入。执行`py -3.11 -B Main_Control/spatial_check/review_volume_coverage.py`可复现本轮，`--synthetic`只核同入口合成正例。单独刷新导出可调用`export_viewer`，无需重算已通过的空间回放。下一次集中拍摄见[阶段方案](../../Big_idea/固定机位通行空间检查实施方案.md#11月12日整段覆盖结果与下一次集中采集)。

## 2026-11-12 左右可见空间比较

`side_space.py` 在原生深度相机坐标中比较同一纵深截面和明确行带。左右采用等宽检查范围，有效远回波支持连续已见区段，缺测保留为可能空闲的上界。只有一侧已见跨度超过另一侧上界及一列量化裕度时才给出方向。黑色缺测、近物和视野外有各自状态；过期清空方向。当前入口支持显式离线时钟，身体与地面未核，行动许可保持false。

主控用51f1四张已知帧确定3米截面、310–314行及两侧0.15–1米范围，再锁定参数复查另90帧。74帧右宽、16帧无法比较；同帧270–274行缺测较多而不签方向。右宽区段位于纸箱和右椅之间。11项针对性合成回归通过，Orin独立目录`Eyes/spatial_check/releases/side-space-9ccbead9dc38`实际读取原Z16，90帧的来源摘要、方向和宽度与PC一致。配置在`/home/mylin/Downloads/peizhi/spatial_check/side-space-scope-20261112.json`，结果在`Eyes/spatial_check/results/side_space_20261112/`。

[静音回看](results/side_space_20261112/review_release/查看结果.html) · [同源及盒端核对](results/side_space_20261112/validation.json)。浏览器自动file协议预览被策略拒绝，布局视觉检查待补。实时主控输入接合、全高度比较和实际绕行仍待验证。

复现本批文件链，无需启动相机或耳机：

```powershell
py -3.11 -B Main_Control/spatial_check/replay_side_space.py --events Main_Control/spatial_check/results/live_acceptance_20261112_init_fixed/events.jsonl --images Main_Control/spatial_check/results/side_space_20261112/input --scope Main_Control/spatial_check/results/side_space_20261112/frozen_scope.json --out Main_Control/spatial_check/results/side_space_20261112/new_review
```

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

在已登录的计算盒终端运行以下中文准备命令。

```sh
python3 -B /home/mylin/Desktop/Eyes/spatial_check/releases/classroom-prepare-15709a63f920474e/prepare_setup.py
```

依次填写操作员代号、现场量具、镜头中心实测离地高度（厘米）、镜头朝向、固定方式、地面、两椅及后方物的布置和本轮前进方向。程序回显厘米与米的换算，按实际填写内容记录来源，人体及余量保留为空。原采集器预检通过后，独占创建 `/home/mylin/Downloads/peizhi/spatial_check/setup.json`；遇同名文件保留原件。任一提示处输入 `q` 或“取消”即可退出。

准备完成后，程序打印使用同版 `capture.py` 的一整行采集命令，已带 SDK 路径和盒端结果目录。现场人员决定开拍时再在盒端终端执行该行。按“空地、宽、窄、放回、后方阻挡、缺测、恢复”逐段采集。镜头离地高度按厘米填写，分段量具净宽按米填写；净宽 `0` 表示闭合，留空表示未量，负数及 NaN 拒绝。整理使用同一发布目录中的 `review_capture.py`，以保留0米记录。旧版本 `classroom-review-d5a0c63eb86e8c74` 仅对应先前离线整理。

输出目录 `manifest.json` 含 session_id、boot_id、固定安装/人体/量具记录、当前启用流内参和实际畸变名称/系数、深度尺度、设备序列号及每段标签。启动时保存 5 帧原始 Z16 预热帧并标为不参与检查。每段在开始前排空队列，记录丢弃帧数、序号/SDK 时间基准，并拒绝序号或同时间域时间不晚于基准的旧帧，避免把操作员摆放期间的积压帧当新场景。每段记录开始/结束单调时间、逐帧原始 Z16 PNG、帧序号、SDK 时间与时间域、主机单调纳秒及有效深度像素数；每帧落盘后即更新 manifest。段末另存 0.3—4 米可视化灰度预览，便于挑地面 ROI。超时计数、无帧段及中断失败原因均保留，已得帧不会因异常丢清单。操作员在每段结束记录量具净宽米数与摆放备注；0米表示量具测得闭合，留空为未测、负数及NaN无效。该值原样进入 `reference_ruler`，离线摘要有双侧可见间距时才计算差值，不改变空间判断。采集需核对 D435i 当前设备和范围，不用只读发现的参数替代当轮采集 profile。真实数据须先核地面、视野、净宽和误差，之后才能谈现场效果。

采集后先从同一 session 中选有效地面帧拟合姿态，确认量具高度和地面残差，再填写带 `source` 的 scope JSON。用 `prepare_input.py manifest.json --stage 宽 --frame-index 0 --pose pose.json --scope scope.json --out input.json` 生成单帧输入，随后运行 `check.py input.json --out result.json`。`prepare_input.py` 只读磁盘、不访问设备；`--age-s 1` 可注入过期帧（默认最大帧龄 0.5 秒）验证撤销。生成的输入保留 boot/session、帧序号和 SDK 时间域；离线帧龄是测试注入值，不能冒充现场处理延迟。

## 合成样例与验证

`example_synthetic/depth_z16.png`、`input.json`、`result.json` 由 `make_synthetic_example.py` 生成，完全合成的双侧宽裕障碍场景；结果显式标 `synthetic: true`，可见点间距约 0.700 米、判断为通过候选，仅供展示端读取字段和离线回归。运行 `py -3.11 -m unittest discover -s Main_Control/spatial_check -v` 可检查宽、窄、错位、单边、遮挡、后方阻挡、缺失、过期和恢复，以及地面拟合的合成倾角、墙面与退化点。这里的 0.4 米人体宽度、0.05 米每侧余量等全是 synthetic/provisional，不是实测人体数据或安全阈值。

先前版本记录：11月11日首版离线整理曾从 `/home/mylin/Desktop/Eyes/spatial_check/releases/classroom-review-d5a0c63eb86e8c74/review_capture.py` 调用，配套 `check.py` 与本地及 c466 归档均为 `a982b78d…`。版本内 `SHA256SUMS` 列出五个必要源码。独立旧目录的 `check.py` 为 `5e917b8c…`。输入仍由实际采集文件提供。

## 连续局部引擎接口（开发版）

2026-11-10闭边修复状态：在原七帧合成首交Z16、位姿、人体与阈值冻结的条件下，`SpatialEngine.update` 保持直行→遮挡观察→左绕→侧路阻挡观察→单视角清除仍观察→正面回扫恢复左绕→侧面复看左绕。旧浮点闭边问题曾漏掉每条候选路径回接端row39、col13–20的8格；局部修复后，独立整数毫米有理数闭边oracle与引擎来源格完全一致：f1为312格，f3/f6/f7各387格。对这8格逐个注入过期旧观测、未知或受阻，经公开update均撤销绕行；仍有效但更早的10.20秒来源会把路径/开发回放期限收紧到10.20秒，恰在10.19秒评估时到期则撤销。32项离线测试以警告视为错误通过。这只证明冻结合成场景和软件分支，尚不是现场可走或整机验收。[修复证据与五轮日志](results/closed-boundary-20261110/说明.md)；[原失败审计](results/resume-20261110/说明.md)保留。

`engine.py::SpatialEngine.update(spatial_input, base_dir, pose, task, person_conflict=None)` 顺序接收同一原始深度帧、探索侧 `tracking/reference_epoch/T_anchor_camera/frame_id/valid_until_ms` 位姿、独立任务与身体方向。相机 yaw 不推导身体方向。任务还须提供锚点坐标中的起终点、有限地图范围、姿态跳变界、地图有效期、方向容差及各自来源；缺项或失效返回观察状态。`engine.py events.jsonl --out decisions.jsonl` 是离线入口，每行含 `spatial_input`、`pose`、`task` 及可选 `person_conflict`。调用只读已有 PNG，不启动设备。

每个返回顶层沿用 `spatial-check-result.v2`，`movement_permission` 恒为 false。另含 `development_decision`，其独立 schema 为 `spatial-development-decision.v1`：`action` 取 `advance/detour_left/detour_right/wait/observe`，带 `candidate_path_xz_m`、来源帧、session、epoch、任务/人体/地面依据、坐标、帧龄来源及期限。只有输入显式 `evidence_type=synthetic_first_hit_z16`、`development_fixture=true`、`evaluation_mode=offline_replay`、`age_origin=offline_injected`，且有效位姿/身体/任务与候选扫掠共同成立，才会给 `synthetic=true` 与 `actionable_in_replay=true`；真实输入永为 false。期限取当前原始帧、位姿和路径全部闭边相交来源格的最早到期时间，评估时刻必须严格早于期限。此接口仅供开发回放显式 fixture 适配，现场权限不从本模块生成。下游若需 `synthetic-guidance-approval.v1`，须由主控验证此独立 decision 后转换；不得把 `spatial-check-result.v2` 当交互批准。

局部图保留同一 boot/session/参考 epoch、人体与标定版本的有限帧，逐格记录来源与原期限。epoch 变化、跟踪丢失、位姿跳变、过期或重复旧帧撤销动作；未知格与图外不通行。同会话行人冲突不会因丢跟踪自行解除，必须有同域新帧明确解除。身体按固定任务方向的宽和前后厚加余量形成矩形，直行与四邻接绕行的每段都用矩形扫掠核实，包括入口、外侧及回接。此版拒绝身体转身，路径方向必须由任务和身体分别给出。真实112帧已通过当轮内参/尺度核原始深度并逐帧调用 `SpatialEngine.update`：95帧因缺已核地面、人体和任务方向而未知，17帧位姿未跟踪，112帧均无实际通行结论。现场仍需量具、安装和人体依据。

## PC离线性能边界（2026-11-10）

在冻结的640×480合成Z16、0.05米局部格和0.8米高/0.2米宽/0.2米厚、每侧0.05米余量条件下，`check.py` 将每纵深层的射线计算限制到该物理截面的保守像素投影范围，范围跨镜头时回退全图；计数改用整数直方图，边界测量只预筛实际障碍返回。原全高度、地面、占用与未知条件保持，七帧全部输出与旧版逐字段相同。Windows PC单线程、未包装的正常 `SpatialEngine.update` 三遍共21次中位约195毫秒、最大约309毫秒，旧版同机源码快照中位约1052毫秒。21次均低于0.5秒，11次低于200毫秒；这些是单调用离线结果，不是盒端实时或整机时延验收。

期限仍按源帧、位姿与路径所用格最早到期计算。无排队时，合成绕行帧f3在更新及JSON序列化后留给后续交付的期限约140—214毫秒，f7约141—215毫秒；交付/传输未测。若按每30毫秒一帧且FIFO串行处理，测得的CPU时长会形成积压，不能认为持续流可用。独立合成成人尺度诊断保持原Z16，把身体设为1.8米高、0.5米宽、0.3米厚及原余量，新版首帧约221毫秒、孤立末帧约1175毫秒且空间未知；不得把0.8米样例速度外推到真实人体。剖析、各轮源码及输入哈希、完整等价与复现命令见[性能证据](results/performance-20261110/说明.md)。

## 一轮固定机位采集的离线整理

`review_capture.py` 只读 `capture.py` 保存的 `manifest.json` 和Z16，不导入设备SDK。先准备有 `source` 的地面像素ROI JSON（`x0,y0,x1,y1` 整数）及有限检查范围JSON（`left_m,right_m,near_m,far_m,cell_m,source,cell_source`）。镜头中心实测离地高度及来源从当轮 `setup.camera_mount` 读取。体型尚未齐时，scope还须有带来源的 `measurement_height_m`/`measurement_height_source`；这只是几何观察高度，不是人体高度或行动许可。以下从项目根目录运行，`--out` 必须是新目录：

```powershell
py -3.11 Main_Control/spatial_check/review_capture.py Main_Control/spatial_check/results/spatial_capture_YYYYMMDD/manifest.json --floor-roi Main_Control/spatial_check/results/spatial_capture_YYYYMMDD/floor_roi.json --scope Main_Control/spatial_check/results/spatial_capture_YYYYMMDD/scope.json --max-age-s 0.5 --max-age-source "离线回放开发值，非正式验收期限" --out Main_Control/spatial_check/results/review_YYYYMMDD
```

脚本按“空地、宽、窄、放回、后方阻挡、缺测、恢复”的固定顺序，每段选身份、时间、原文件与像素计数均一致的第一帧，记录被拒的更早帧、原文件SHA256及时间/序号。已采到的全零/全65535 Z16仍作为本段代表帧，交给空间检查输出未知与null宽度；若空地参考帧无有效地面，则拒绝地面拟合。用空地帧、ROI和量具高度调用原有 `calibrate_floor.fit_floor`；各有效阶段再单独调用 `check.inspect`。`spatial_results.v2.jsonl` 保留原v2网格、原深度预览、边界与未知原因，增加唯一 `source_frame_id` 供现有 `AI_Visualization/View_Code/spatial-check.html` 序列导入。`inputs/` 保存每段确切入参，`floor_pose.json` 保存地面拟合，`stage_summary.json` 逐段列帧选择、测量状态及量具读数。

现有空间页要求序列每条都有真实可核的深度预览、同一会话与证据类型、递增原单调时间。跳过、无帧、采集中断或关键资料缺失的阶段只在 `stage_summary.json` 明确记“未知”，不伪造v2深度帧，也不沿用前段有效读数；缺scope文件也会保存未知摘要。摘要分别列卷尺椅边净宽 `ruler_edge_clearance_m`、网格已观测空隙下界 `observed_gap_lower_bound_m`、可见表面点间距 `visible_surface_gap_m`，以及受阻/未知纵深和首个受阻位置。若体型/余量未定但有独立几何观察高度，v2仅保留可见几何，结论仍为未知；后方中心障碍可保留受阻位置，但不据此编造整身通过判断。两类宽度都有值才列差值，差值不等于正式净宽误差。合成fixture需在manifest显式写 `evidence_type=synthetic_first_hit_z16` 且命令加 `--fixture`；真实采集不能加此开关。离线输出的时间是原记录/测试注入时间，翻页或重新载入不会让结果续期。

## 2026-11-12 恢复修订与当前现场结果

此前实机核验使用 [classroom_occlusion_integrated_20261112_0887c6949f8a](bundles/classroom_occlusion_integrated_20261112_0887c6949f8a_manifest.json)，采用显式 `--occlusion-exit-trial`，音频配置 `/home/mylin/Downloads/peizhi/spatial_check/audio-recovery-v2.json` 指向独立v2素材。完整7221张原PNG盒端回放已成功，箱在601帧无候选或恢复，唯一恢复请求仍4770。[整版回放](results/init_repaired_full_20261112_0887/summary.json)

新版仅在原ROI等值计算中位参考；初始化独立检查30帧预热、十帧稳定窗口及五帧确认，不再误用背景精确回原，启流15秒仍失败则关闭。新现场 `51f1` 约3.40秒就绪、3905帧；放箱完整提示通过，移箱恢复音0.152秒后被深度变化撤销，未通过恢复实听。当时的单次恢复请求发出即锁定。本轮已结束；后续复用本轮原始数据，不安排重复布置。[现场证据](results/live_acceptance_20261112_init_fixed/acceptance.json)

移箱恢复候选现已在隔离盒端副本重跑 51f1 与旧 5a94 原 Z16：取消后可在重新满足五帧加两秒时有界补发，完播后同一 epoch 防重播；原风险门与行动禁用未改。51f1 第二次正向窗口仍仅 0.720 秒，短于 1.078 秒语音，故完整恢复实听仍未通过，服务未切换。[核验结果](results/recovery_retry_20261112/核验结果.md)

已完成的证据分开记录：纯物理方法在盒端读6856原Z16，箱在601帧无恢复，唯一4770请求；本地生产接合层复用其数值几何、没有重算像素，结果一致；9项当前相关测试通过，真实短WAV时长加假设200毫秒起播延迟的模拟预算可完播。该方法不再要求远背景精确回原，而以局部实测退后证据与全ROI风险检查共同确认图像候选。A不能当箱体移走，B也不产生身体通行许可。

## 2026-11-12 课堂音频与现行入口

现行独立发布为 `/home/mylin/Desktop/Eyes/spatial_check/releases/classroom_heartbeat_io_fb213d239130/Main_Control/spatial_check/classroom_runner.py`，10项源码与发布清单摘要已核。当前本机入口 <http://127.0.0.1:4321/classroom.html>，`server/classroomRunner.ts` 的 live 模式附固定 `--occlusion-exit-trial --audio-config /home/mylin/Downloads/peizhi/spatial_check/audio-recovery-v2.json`；replay仍静音。课堂适配是有限WAV提示实验，未接管离线AI伙伴的正式TTS/ASR/唯一播放器。WAV、代码、结果在 `Eyes/spatial_check`，配置在 `peizhi`。蓝牙按MAC、A2DP和动态serial定向，禁止回落到其他输出，详见[蓝牙核验](results/audio_validation_20261112/蓝牙播放核验.md)。

`classroom_audio.py` 记录实际播放子进程启动/完成/取消/错误，完成不自动代表用户听到。语音层锁存未确认状态，普通候选仅屏显，曾有风险且新鲜候选连续2秒才播恢复；具体风险立即抢占，暂停/结束分别一次确认，无新帧按原500ms期限撤声。17项受影响Python检查与Astra复核通过；Node的8项及构建在前轮通过，本次只改Python语义层与固定启动路径，未重跑旧回放。

真实旧版本反复半句失败、1797帧软件回归及修后实机分别保留：[失败](results/audio_validation_20261112/live_6e4b/audio_failure_review.json)、[明确假播放器回归](results/audio_validation_20261112/live_6e4b/audio_semantic_replay.json)、[最终现场](results/audio_validation_20261112/live_5a94/实机核验.json)。修后25秒实机未知提醒只有一次且完播；用户另确认单句完整清楚、音量合适，放箱也听到完整新增遮挡提示。移箱后恢复未通过：候选最长仅0.610秒，未达原2秒门。参考与原深度的[三段核对](results/audio_validation_20261112/recovery_audit/result.json)已保存，只读诊断不算恢复验收。现场已结束、相机释放，最后SSH退出0。

## 2026-11-11 教室统一会话 runner（历史发布与回放证据）

[classroom_runner.py](classroom_runner.py) 是页面按“开始”后才可加 `--start` 启动的盒端彩深候选进程。`--mode live --start` 才打开 D435i；不加 `--start` 只打印就绪文字到 stderr 并退出。正式会话默认持续到 `stop`、stdin 断开、5秒无心跳或来源故障；`--max-seconds` 仅供显式短测。stdin 每行接 `ping/pause/resume/stop` JSON，stdout 只发 `status/pong/frame` NDJSON；`pause` 先释放相机再报 paused，`resume` 增 `sourceEpoch` 并重建参考，旧候选不会续期，`stop` 释放后才报 ended。原彩深和逐帧/控制 `events.jsonl` 写入本模块 results；预览至多5Hz，风险状态变化可立即发。候选只含像素边缘与来源，不是通行许可。

runner 沿用 `continuous_chairs.visible_pair`、`continuous_box.median_depth/change_metrics`、`integration.CandidateDisplay` 和原两椅/新遮挡阈值；补充连续会话的相对收窄与新遮挡，恢复要求5次新观测。预览中0和65535原深度置黑，原深度PNG保持Z16；首次同步组在 source 记录 SDK 彩深帧号、各自时间域、启用流内参和深度尺度。彩深同步组连续2.5秒缺失进入 error 并释放，未做本轮现场相机验收。

11月11日盒端入口为 `/home/mylin/Desktop/Eyes/spatial_check/releases/classroom_runner_20261111_23310980fd91/Main_Control/spatial_check/classroom_runner.py`；[5源码清单](bundles/classroom_runner_20261111_23310980fd91_manifest.json)、[构建摘要](bundles/classroom_runner_20261111_23310980fd91_build.json)及ZIP SHA-256 `f637da1544f8f8cb3e3188769a179e60c33df5f49455e1599e7fd30c9c990404` 已在独立release核对。原盒端 `continuous_box_20261111T135155Z_5521/result.json` SHA `bca423bf452b213df616ab6a09fd53612789301c149a0b2c804eab9eb53852bc` 与本地一致，未改原文件。默认回放片段0–40、936–995、2490–2554保留原 `frameIndex/receivedNs`，跨长间隔明确记录 `fast_forward`；片段内沿原时间差调度，迟到不续期。每帧按播放时钟原目标给500毫秒显示期限，标为历史模式。`--replay-ranges` 可缩到受影响片段。

[本地4项定向测试](test_classroom_runner.py)通过：暂停/继续/结束、ping、stdin EOF、跳段、原帧身份、彩深JPEG base64和片段内处理迟到不续期。当前2331版盒端一次短文件回放的[实际NDJSON接收摘要](results/classroom_runner_20261111_23310980fd91_validation/remote_replay_receipt.json)、[原逐帧控制日志](results/classroom_runner_20261111_23310980fd91_validation/remote_events.jsonl)及[分类核验](results/classroom_runner_20261111_23310980fd91_validation/remote_replay_audit.json)确认26条本地观察、9条实际彩深显示帧/18张可解码JPEG、epoch 1→2、暂停后无帧、原索引960→2490快进、stop后ended。旧[18d7版日志](results/classroom_runner_20261111_18d7f85aaaba_validation/remote_replay_audit.json)保留：该版同片段迟到会重锚播放时刻，本地核验脚本还误读status字段，不能算当前时效版成功。两轮均未打开相机或声振。随后主控已在 Chrome 经实际 SSH/Orin 已录回放核对统一页面双图、暂停、继续新帧及结束退出0；[浏览器联调记录](../integration/results/classroom_live_20261111/统一页面联调.json)保留相应日志。统一入口 live 现场及实际音频仍待验；最后新会话连接盒端超时，不把回放通过当作当前在线。
