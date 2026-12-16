# 离线定位与开发路线复用 v1

2026年11月14日回接门修正：`reconnect_request(location)`提供无副作用的本帧直线请求，绑定来源/帧/时刻/原期限/路线版本/起终点；未起步或跨段时不生成候选。空间回执须使用本帧请求，起点、目标、方向均须在`1e-6`数值容差内匹配；给新帧套旧请求也拒绝。偏离时只能接当前或相邻路段，不能跨过未核进度；空或缺失的来源身份返回`invalid_source_identity`。显式`movement_permission=false`否决。`navigation.valid_until_ms`和`invalidate()`按位置、身体及空间最早期限撤销；未获回执的待查请求也受原位置/请求期限约束。`NavigationPipeline.locate_frame()`允许主控先获得位置和候选，再一次性提交回执；原`process_frame`接口继续复用此入口。目的地和暂停/继续/结束编排已接入[Runtime](../integration/runtime.py)与[路线任务](../integration/route_rejoin.py)，[本轮离线结果](../integration/results/route_rejoin_guarded_20261114/summary.json)的全部`live_actionable`仍为false。live恢复须用独立核验且同域的相机来源时刻，不能比较控制器单调时钟；离线回放只验证下一顺序帧。真实生产空间尚不能提供完整直线回接回执，正向恢复仅有独立合成控制证据。

本模块只在 CPU 上处理输入 RGB-D 帧。`navigation.py` 可直接 import；`replay.py` 只读既有采集，当前默认写 `evidence/task_direction_dynamic_v1/`。没有使用 COLMAP 轨迹作为因果位姿，本轮未操作 GPU、采集设备或盒端环境。

## 单帧入口

```python
from Main_Control.route_navigation.navigation import NavigationPipeline, load_route

pipeline = NavigationPipeline(route=load_route("development_route.json"), mode="offline_replay")
result = pipeline.process_frame(frame)
# result["local_pose"] 可独立使用；路线未装载时 route_location/navigation 为 None。
```

输入 `Frame` 需提供 RGB BGR `uint8`、深度 `uint16`、原始彩色和深度设备时间戳、各自 clock、流/帧/运行/会话/采集来源、内参和米制深度 scale。默认 `depth_coordinate_frame=raw_depth_optical`，按原 depth 内参和 SDK 外参投影。`color_aligned` 的适配必须把已对齐的 depth 与彩色 K 对应，并把 mapping 设为 identity；此 identity 表示已在同一色彩像素网格，不表示两台物理相机外参为零。几何类型纳入标定 key，raw/aligned 切换会重置 epoch。`load_capture_frame()` 读取原始165408。局部位姿的 `offline_replay` 允许同一来源的彩色、深度均为原 `timestamp_domain.global_time`，两路时间戳与 SDK 帧号须分别递增、两路相差不超过 35 ms；切换时间域会重建局部锚点。离线 `global_time` 无新帧时须显式调用 `pipeline.local.invalidate(now_ms, clock="timestamp_domain.global_time")`，`now_ms` 也必须来自同一设备时间域。live 模式仍只接受 `system_time`，每次必须传同域 `now_ms`；期限统一为 `now_ms < valid_until_ms`，到达原始彩色帧后 700 ms 当刻即拒绝。无新帧时调用 `pipeline.local.invalidate(now_ms)` 与 `pipeline.route.invalidate(now_ms)` 撤销旧结果。700 ms 是当前开发保护值，尚未作整机时延验收。`local_pose`、`route_location` 与导航状态均带 `evidence_mode`；`live` 表示处理 live 输入得到位姿，不表示整机动作许可。开发路线三类结果的 `live_actionable` 均为 false。

`local_pose` 输出 `T_anchor_camera`，把当前 RGB 光学相机坐标变换到本轮局部锚点；`route_location` 的 `T_route_camera` 把相机坐标变换到已存开发路线锚点。两个锚点和 epoch 不混用。光学系 x 右、y 下、z 前；空间模块的 x 向左约定须由主控显式换轴。`camera_forward_anchor` 仅为相机光轴。`body_forward_route` 不从相机旋转推断；无可靠身体方向时为 `null`。任务方向来自路线线段，不等于身体方向。初帧 identity 仅标 `initializing`，不是已估计运动。丢失、时效过期及 epoch 重置返回 `revoke_previous`，不得续播旧方向。

路线位姿的坐标身份是 `route_id`、保存包内容 SHA-256 `route_revision` 与 `route_anchor_id`（路线名＋revision＋记录采集＋记录会话＋记录 epoch）。`RouteNavigator.step()` 必须收到同一三字段的 `route_location`；身体和空间证据也须带同一三字段。两个路线即使 epoch 都为 1、轴向名称相同，也不能互用位置。`reference_epoch` 在路线结果中指保存路线 epoch，不能冒充当前局部 `local_pose.reference_epoch`。

路线记录调用 `RouteRecorder.add(frame, local_pose)`，只能收同 source/epoch 的可信非倒序帧；`save_route_atomic()` 以临时文件、fsync、替换保存；`load_route()` 校验状态。保存状态固定为 `development_recorded`、`verified_navigation_routes=0`，与 C/D 小路无关。查询帧必须区别于参考帧；相同采集的相同 frame ID 会跳过自匹配。跨采集复走允许，只要求标定一致且几何匹配可信。

`RouteNavigator.step()` 同时核路线位置、身体方向与当前连接通路。身体证据、空间证据必须携带同一 `source_capture/run_id/session_id/stream_id/frame_id/clock`、上述三个路线身份字段、`route_reference_epoch`、`route_coordinate_frame=rgb_optical_x_right_y_down_z_forward`、原始依据的 `valid_until_ms`。空间适配层应在完成当前通路判断后给 `connected_passage_valid=True`，不能用旧帧或仅有位置替代。偏离时模块输出 `reconnect_request`，其中有 request ID、当前位置、路线投影目标及直线接回方向；空间模块回执必须同帧、同请求、同目标几何与接回方向，并给 `reconnect_path_valid=True` 才能进入 `reconnecting`。偏离时身体朝向核接回方向，正常路段核路线切向。首版只支持空间模块确认的直线候选。本接口没有自行判断真实空间是否可走；主控须接入空间模块的真实判据。静态人体档案不能代替动态身体朝向证据。`actionable` 是本模块的逻辑候选；开发路线的 `live_actionable` 恒为 false，不可直接驱动声振。

## 回放和证据

2026年11月15日另用已存 D435i `global_time` 连续 301 帧核局部位姿时间域适配；原版全拒，候选建锚 2 帧、跟踪 294 帧、丢失 5 帧。原件哈希、逐帧结果与只限离线位姿的结论见 [global_time 核验结果](evidence/global_time_20261115/核验结果.md)。这不改变路线和 live 行动门。

在仓库根目录运行：

```powershell
py -3.11 Main_Control/route_navigation/replay.py --capture Scene_Capture/captures/20261109_165408 --output Main_Control/route_navigation/evidence/task_direction_dynamic_v1/positive165408_round2_safety
py -3.11 Main_Control/route_navigation/failure_replay.py
py -3.11 Main_Control/route_navigation/verify.py
```

已接纳旧路线包在 [development_route.json](evidence/development_route.json)，revision 固定为 `e4727c6d…`。原首次 `replay_result.json` 被本轮一次默认重跑覆盖且没有找到原副本，不能称为原件；现同路径 [replay_result.json](evidence/replay_result.json) 是从主控集成包提取 SHA `95e7a3b4…` 的旧 `navigation.py` 后，对原112帧和相同参考/查询规则重新运行的真实结果，明记 `reproduced_from_frozen_v1/20261110`。重跑在隔离目录的[源码及结果](evidence/v1_reproduced_20261110/reproduced_replay_result.json)保存，生成包 revision 再次等于旧 `e4727c6d…`。本轮新导航源码的正例及其新路线包均放在 [positive165408_round2_safety](evidence/task_direction_dynamic_v1/positive165408_round2_safety/replay_result.json)，不会覆盖旧包。

旧源码重跑112帧：局部位姿 tracking 95、lost 14、initializing 3，失效理由分别为匹配不足8帧、特征不足6帧；f00000→f00001 首个非恒等位姿为37/38 RANSAC内点、中位重投影误差0.09px、增量0.0258m/0.70°。参考 f00072–75 与同一采集稍后的查询 f00076–111 分离，34/36 重定位；这不是独立复走。本轮新源码的移动相机正例仍为95 tracking、14 lost、34/36路线重定位，保留实际非恒等位姿。其同版结果同时位于 [本轮顶层](evidence/task_direction_dynamic_v1/replay_result.json) 和上述 `positive165408_round2_safety`，导航源码 SHA `a9edf5f1…` 与最终动态 safety 回放一致；冲突拒绝前的顶层旧结果已归入 `candidate_round2_pre_safety/`。旧包与新包 revision 不混用。

[failure_replay.json](evidence/task_direction_dynamic_v1/failure_replay.json)明确标出注入的黑图、缺深度、时效超限和手动重置，真实后续帧恢复 tracking 或重建 epoch；“新会话”仅为修改元数据的注入事件。注入事件不计入112帧。[validation_result.json](evidence/task_direction_dynamic_v1/validation_result.json)保存16项回归通过结果，含任务方向生命周期、时效、冲突双候选拒绝及旧导航边界。

本次 Python 3.11.9、OpenCV 5.0.0、NumPy 2.4.6；两个设备时间戳均为 `timestamp_domain.system_time`、单位毫秒。最终正常回放墙钟约 8–9 秒，包含 112 帧文件读取/解码、局部位姿、36 帧路线查询及输入 SHA 计算，不代表逐帧 live 延迟。输入和源码 SHA-256、版本、逐类状态理由与实际本机耗时均保存在 `replay_result.json`；大体积 `source.db3` 原流仅记录大小，未用于位姿或读取内容。

这些是同批次回放和合成状态机证据。没有独立量具真值、独立复走、人体实际行走方向、空间通路回执或整机实时验收；手持小范围运动不是步行路线，不能宣称 C/D 小路已采集。当前真实回放的路线位置可定位，但无身体方向和当前通路证据，因此 `navigation.actionable` 始终为 false。现场集中待测：起点与方向独立确认、佩戴后时间同步与安装姿态、C/D 路线采集与隔天复走、偏离回接空间检查、盒端实时延迟与长期丢失恢复。

## 任务方向 provider（本轮新增）

公开入口为 `task_direction.py` 的 `TaskDirectionProvider.declare_initial(local_pose, vector_anchor, declaration, now_ms=...)` 和 `observe(local_pose, route_location=None, now_ms=...)`。不改原 `NavigationPipeline.process_frame` 返回，主控在读取它的 `local_pose`/`route_location` 后显式调用 provider。初始化声明是主控已有任务初始化事件的适配入口；事件须明确 `event_type=task_reference_declared`、`source_category=existing_task_initialization_reference`、`vector_source=explicit_initial_task_reference`、`is_explicit=true`、`evidence_mode`（`upstream_task_event` 或 `synthetic_state`）、非空 `event_id`/`source_evidence_id`、显式 `vector_anchor` 和原期限。其 source/run/session/stream、两路帧号、frame_id、原时间、System Time、RGB光学坐标和 epoch 须与绑定 `local_pose` 一致。调用此入口的主控负责保证事件确实来自已有任务参考；可选 `verify_initial_event` 用来接入已有校验，软件不会从普通“开始引导”命令、聊天文本或相机朝向自动制造声明，也不新增用户确认步骤。

`observe` 输出 `schema=task-direction.v1`、任务向量及坐标锚点、来源事件与原期限、当前位姿期限、`task_reference_epoch`、相机光轴、相机位移趋势、身体朝向未知、`revoke_previous` 和 `live_actionable=false`。声明保留原向量与原期限，转头不会重设；同事件重送幂等且不续期，改内容拒绝。局部位姿同epoch丢失时暂撤销方向，有效期内恢复可重用原声明；epoch变化或倒退则清除/拒绝旧声明。live 消费必须给当前 `now_ms`，不能拿帧自身时间续期。已存路线期望切向通过当前 `route_location` 和路线包 revision/anchor 身份产生；现有包仍为 `development_recorded`、已核路线数0，只输出 `development_candidate`，不能驱动行动。

| 来源类别 | 当前生产与消费状态 |
| --- | --- |
| 已核保存路线期望切向 | 当前没有已核路线；旧开发包可算期望切向，但只标 `development_candidate`。 |
| 明确初始任务参考声明 | 公开入口已实现；三批真实录制均无该事件，保持 unknown。仅合成事件展示生命周期。 |
| 相机光轴 | 有效位姿的旋转第三列，作为观测辅助；转头会变，不改任务向量。 |
| 相机位移趋势 | 同源、同epoch相邻可信位姿平移差形成观测辅助；不足1cm或丢失时未知，不当任务/身体方向。 |
| 身体朝向 | 目前无动态来源，始终 `null`/`unknown_no_source`；静态身体档案不能补造。 |

[任务方向结果](evidence/task_direction_dynamic_v1/task_direction_result.json)把真实三批无声明与合成声明分开：165408 的112帧、185537 的326帧、213545 的188帧均为 unknown；开发包单次路线切向是 `development_candidate`。合成声明依次记录原锚点、转头/后续真实帧、注入丢失、同epoch恢复、注入epoch切换和原期限到期，不代表采集时用户给过声明。尚需主控确定真正任务初始化事件的上游字段来源，以及以后身体朝向的可信数据来源；这不是本轮加装传感器或要求用户额外确认。

## 冻结动态片段与位姿复核（本轮新增）

先按采集原记录、BEGIN时间和原RGB固定柜框/墙面审图，冻结 [输入清单](evidence/dynamic_input_manifest.json)：185537 静止批次 `10≤elapsed<119s` 共326对 f00142–f01767；213545 最后 BEGIN（103.765s）后 `105≤elapsed<168s` 共188对 f01568–f02503。时间窗内全部已有成对抽样都纳入，不依赖定位结果或 Scene 的 LIVE/FROZEN 标签选帧。逐文件、result、原DB3 SHA-256及DB3两路 System Time 原帧号均有记录。两批 NPZ `depth` 实为640×480、已对齐彩色的 `uint16`；`map_depth/current` 才是320×240，不能对 `depth` 再投原物理外参或把彩色 K 减半。原物理相机资料保留在清单。缺 DB3 配对元数据不进入有效分母。

[独立背景像素核查](evidence/background_pixel_audit.json)只作评价，不作为定位器掩膜或厘米级真值。f01843→f01848/58/73 的墙面及柜框图块模板位移为0px；f01568→f02448 顶部背景 ShiTomasi+LK 正反误差小于0.5px 的87点，流长中位0.259px、P95 1.115px。这与原定位器在移物批次累计0.1316m/4.381°估计冲突，但不能换算为实际相机位置误差。

| 代码与证据 | 185537最大锚点估计位移/转角 | 213545最大锚点估计位移/转角 | 追踪情况 |
| --- | --- | --- | --- |
| [原基线](evidence/dynamic_baseline_result.json) | 0.0023m / 0.079° | 0.1316m / 4.381° | 325/326、187/188 |
| [第1轮：分布式低光流及深度一致候选](evidence/dynamic_candidate_round1_result.json) | 0.0021m / 0.091° | 0.0701m / 1.877° | 325/326、187/188 |
| [第2轮：同epoch锚点直接PnP复核](evidence/dynamic_candidate_round2_result.json) | 0.0018m / 0.044° | 0.0015m / 0.048° | 325/326、187/188 |
| [第2轮安全修正：双候选大冲突撤销](evidence/dynamic_candidate_round2_safety_result.json) | 0.0018m / 0.044° | 0.0015m / 0.048° | 325/326、187/188；实际窗无大冲突 |

以上是相对各段同epoch锚点的估计运动，不是量具精度。第2轮有视野重叠和足够几何支持时直接用当前RGB-D对原锚点PnP，仍输出实际非恒等位姿；重叠不足时沿用因果相邻帧。两候选相差超过0.15m或15°时保留双方质量并 lost/revoke，不默认相邻帧正确，合成冲突回归已通过。原165408真实手持移动正例仍有95/112 tracking、14 lost及非恒等位姿，结果单独保存在上述新目录。没有现场绝对位姿真值、固定机位独立标定或真正步行路线验收。此同一动态误位移问题做了2轮实质修复与一次第2轮安全复核，未达到五轮上限。

原基线及两轮运行时的完整源码快照分别为 `evidence/baseline_navigation.py`、`evidence/candidate_round1_navigation.py`、`evidence/candidate_round2_navigation.py`；其 SHA 与各运行 JSON 一一核对。最终源码与证据索引在 [source_manifest.json](evidence/task_direction_dynamic_v1/source_manifest.json)，`source_bundle_sha256=fcdafa60b8a987da4653a8254e83074cf2df7ec5628dac3faad87530a154f196`，含 `task_direction.py` 和动态适配脚本。重跑命令：

```powershell
py -3.11 Main_Control/route_navigation/dynamic_replay.py --variant candidate_round2_safety
py -3.11 Main_Control/route_navigation/task_direction_demo.py
py -3.11 Main_Control/route_navigation/verify.py
```
