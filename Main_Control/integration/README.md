# 最小系统集成：已有记录与空间基线

11月14日新增[保留目的地的路线任务](route_rejoin.py)和[离线回接入口](replay_route_rejoin.py)。`RouteTask`在受阻、偏离、定位失效后保留同一目的地和已确认路段；暂停立即撤销，继续必须收到新帧，结束后旧帧/继续不能重新激活。独立`process_frame`先定位、生成本帧直线候选，再由`receipt_provider`提供身体及整段空间回执，最后只提交一次路线状态。现有[`IntegrationRuntime`](runtime.py)已消费同一任务状态，可用`route_destination`传目的地，帧/控制/断流/缺深度/tick同步撤销；继续仍须通过既有取消回执和新依据门。盒端现行入口未切换；独立候选软件复验见[盒端记录](results/route_rejoin_orin_20261114_e9153977/验证记录.md)。

当前生产空间适配仍只提供否定回执：已有v2候选没有“脚前至路线投影点的整段直线通路”证明，`movement_permission=false`保持原样。因此正向回接仅在明确合成位置、身体和空间回执的独立控制序列中通过；现行主控不具备已验的真实正向回接能力。

最终复核补门：未获身体/空间回执的回接请求也保留原位置/请求和已有回执的最早期限，到期由`tick`清空，不能无限展示旧目标。live继续只用`live_now_source_ms`经`verify_live_clock`及相机同`system_time`域核验后的来源时刻作为下界，彩色、深度任一采于下界之前或当刻均拒绝；不能使用控制器的`timestamp_mono_ms`替代。恢复时钟暂不能核验时保持拒绝，可靠帧只建立下界，还须再等下界后的新采集帧。离线回放只守下一顺序帧，不推算真人继续的实际时刻。空或缺失来源身份直接失效。

在项目根目录运行，结果目录必须为新目录：

```powershell
py -3.11 Main_Control/integration/replay_route_rejoin.py --out-dir Main_Control/integration/results/route_rejoin_new
```

`--capture`和`--route`可指定迁移后的采集目录与路线包；省略时仍使用项目内的`Scene_Capture/captures/20261109_165408`与`Main_Control/route_navigation/evidence/development_route.json`。相对参数按运行时工作目录解析，默认输入按脚本所在项目解析，不依赖Windows盘符。盒端缺少七帧空间夹具时可显式加`--skip-seven-frame`，同一入口仍运行真实82帧和合成20步控制，汇总中`seven_frame_checked=false`；这项跳过不代表七帧空间通过。Linux示例（在项目根目录运行，按实际数据位置替换输入参数）：

```sh
python3 Main_Control/integration/replay_route_rejoin.py --capture Scene_Capture/captures/20261109_165408 --route Main_Control/route_navigation/evidence/development_route.json --out-dir Main_Control/integration/results/route_rejoin_portable_new --skip-seven-frame
```

本轮[最终汇总](results/route_rejoin_guarded_20261114/summary.json)和[定向测试](results/route_rejoin_guarded_tests_20261114.json)保存版本与结果。[真实82帧](results/route_rejoin_guarded_20261114/real_rgbd_refusal.json)实际经`IntegrationRuntime.handle_packet`，为65帧tracking、14帧lost、3帧initializing，6次路线查询全部localized，行动0；成功仅指文件定位。[合成20步控制](results/route_rejoin_guarded_20261114/synthetic_control.json)单独覆盖受阻保留、回接、回原段及生命周期拒绝。[七帧空间复验](results/route_rejoin_guarded_20261114/synthetic_seven_frame_space.json)仍为合成首交深度，生产许可全false；左右绕行没有被当成直线回接证明。此前`route_rejoin_20261114`、`route_rejoin_final_20261114`及`route_rejoin_runtime_20261114`目录为阶段快照，不含最终三项复核修正。待现场补独立复走、实际身体朝向、脚前至目标的整段空间、盒端联合时效、真实声振及佩戴到达。

盒端独立候选已从已存的112组原图中回放前82帧，运行同版主控入口，取得65帧tracking、14帧lost、3帧initializing、6次路线定位、0次路线行动；20步合成控制另列。代码和结果的本地／盒端哈希已核对，未启用相机、声音或现行应用。见[盒端结果与复现命令](results/route_rejoin_orin_20261114_e9153977/验证记录.md)。这仍不构成真实回接或盒端并行实时验收。

房间近背景159组提取RGB-D的中部原生深度已完成文件验证，现有有效回波比长走廊明显增加，近首表面之后的射线按未确认处理。该批缺地面和安装姿态，以[独立诊断结果](../spatial_check/results/room_depth_coverage_20261112/核验结果.md)提供来源和范围，当前未形成新的完整通行输入。下一次同机位空地与宽位资料待主控集中安排。

新地面候选可通过正常空间输入读取，并提供[五帧空间页序列](../spatial_check/results/volume_capture_20261112/ground_plane_review/candidate_spatial_results.v2.jsonl)。近段地面支持改善，完整高度仍有缺口，五段均未知。校准有效区变化会撤销连续引擎旧图。该批是PC文件验证，盒端服务尚未切换。[数据与接口](../spatial_check/results/volume_capture_20261112/ground_plane_review/核验结果.md)

远回波对照已给出主线下一步依据。单纯接纳全部远端数值，宽位仍345/480格未知；近物边缘也出现跨保存帧重复报远。主线先处理地面平面外推及有效范围内的空间覆盖。[对照图与复核证据](../spatial_check/results/volume_capture_20261112/far_return_audit/核验结果.md)保留原结果、假设层和近障否决。当前正式通行判断仍未知。

最新真实五段数据已采齐。[五帧空间序列](../spatial_check/results/volume_capture_20261112/review/spatial_results.v2.jsonl)可导入既有空间检查页，保留同一走廊会话、原SDK身份和原始主机时钟。窄位中央受阻、后方箱体受阻及移箱后受阻取消均来自原Z16复算，完整通行判断仍未知。[数据完整性](../spatial_check/results/volume_capture_20261112/integrity.json)覆盖91组RGB-D及182份原图，[离线初查](../spatial_check/results/volume_capture_20261112/review/summary.json)保留候选地面与开发高度边界。本轮未测实际播音或真人走动。

整段覆盖文件已接到既有空间页的数据格式。打开本机[空间检查页](http://127.0.0.1:4321/spatial-check.html)，可分别导入开发高度[0.4米](../spatial_check/results/volume_coverage_20261112/h0p4_spatial_results.v2.jsonl)、[0.8米](../spatial_check/results/volume_coverage_20261112/h0p8_spatial_results.v2.jsonl)、[1.6米](../spatial_check/results/volume_coverage_20261112/h1p6_spatial_results.v2.jsonl)三帧序列。每份保持SDK帧16、30、48的真实原时间，九组实际来自同轮单椅与候选地面姿态。[同帧高度覆盖图](../spatial_check/results/volume_coverage_20261112/覆盖对照.png)可直接查看；地图分为已观测、受阻和未知。人体参数仍缺测，脚下连接、正式地面姿态及绕行结果待补。文件序列已核，浏览器导入视觉本轮未重新操作。

11月12日新增左右可见空间文件链。已保存的同源Z16进入`inspect_side_space`后，输出指定截面内的左右跨度、缺测上界及比较结果，并在[静音回看](../spatial_check/results/side_space_20261112/review_release/查看结果.html)叠原生深度图。锁定参数后的90帧在PC和Orin逐项一致，74帧右宽、16帧无法比较。[核对结果](../spatial_check/results/side_space_20261112/validation.json)记录范围。该轮只覆盖一条观察带，实时输入、全高度与绕行连接留待接合；现行教室采集服务未切换此实验。

教室观察页默认使用4321端口，打开后待机。选择实机或回放并按“开始”，即可查看彩色、深度、当前判断和播放回执。[本机观察页](http://127.0.0.1:4321/classroom.html) · [教室启动脚本](../../AI_Visualization/启动教室两椅.cmd)

11月12日主控用同一会话 `51f1` 的盒端事件核对了四份大屏快照。逐项核对了画面序号、状态和观测时间，以及最近一次播放回执的序号、时间、短句和结果。下面两帧可以对照查看。

| 场地画面 | 大屏与耳机记录 |
| --- | --- |
| [第1986帧，箱子挡在中央](../spatial_check/results/live_acceptance_20261112_init_fixed/box_color.jpg) | 大屏显示遮挡，最近一次遮挡提示播放完成，用户确认听完整。 |
| [第3425帧，中央已移空](../spatial_check/results/live_acceptance_20261112_init_fixed/removed_color.jpg) | 大屏显示待确认，最近一次未知提示播放完成。此前第2843帧触发的恢复音在启动0.152秒后被取消，用户反馈仍提示无法确认或遮挡。 |

本轮原记录和用户实听保存在[现场验收](../spatial_check/results/live_acceptance_20261112_init_fixed/acceptance.json)。既有[挪椅实拍](../spatial_check/results/continuous_chairs_20261111T121347Z_d126/从挪椅到提示.mp4)可展示从画面中开始收窄到生成提示文字的过程。要进一步比较左、右两侧，需分别找到同一纵深下可见的边界、地面和遮挡。右边缘一把椅子在部分画面中被裁切，单凭两椅的中央间隔只能确认中间收窄。

2026-11-11，主控在 Chrome 经实际 SSH/Orin 文件回放核对双图、暂停、继续更新新帧、再次暂停、结束与进程退出0；[联调记录](results/classroom_live_20261111/统一页面联调.json)保存19条相应控制/状态日志及源码摘要，[截图](results/classroom_live_20261111/教室统一页面_待机.png)为最终待机页面。本轮未启相机和音频。末次补截图时盒端SSH连接超时，当前本机服务已重启加载断管保护并保持待机；连接恢复后的统一入口实时采集留待一次短现场验收。图像候选不代表整段身体通路许可。

教室放箱的候选显示与撤销回放已接入[真实回看页](results/classroom_live_20261111/教室实测回看.html)。青线是图像像素中的可见空隙候选。放箱、收窄、未知、过期或会话变化会撤下旧显示，新帧重新确认后才显示候选。整段身体通路与行走许可继续待实测依据。[显示状态入口](candidate_display.py)由现有真实变化回放调用，原始帧与各自 session 保留。控制器取消记录来自预置旧提示的独立测试实例，页面注明了这一来源。最终恢复段仍检测到收窄，保持待确认。

新版在Orin读取原七份清单及Z16运行，逐帧显示状态与PC一致，6组控制器取消检查通过。[盒端核验](results/classroom_live_20261111/候选撤销盒端核验.json)记录源码摘要和盒端位置。四项显示状态回归覆盖首个可疑阻挡立即撤销、过期/旧帧不恢复、会话改变以及恰好到期。页面导入与切帧检查覆盖候选显示、放箱时清空、对照帧保留、未知、持续窄和后续新帧确认。复现状态回归可运行 `py -3.11 -B -m unittest discover -s Main_Control/integration -p test_candidate_display.py -v`。本次现场设备和实际声音未启动。

本目录只做主控编排与只读回放。真实记录和合成真值分开运行、分开保存；本轮不启动相机、播放器或声振设备。

Orin NX 的最小文件回放包、目录、命令和本次实跑证据见 [ORIN_DEPLOY.md](ORIN_DEPLOY.md)。包已在隔离的 `control_stack` 部署并完成一次 CPU 文件回放；没有启动相机或声振。

最新主控入口的 Z16 跨平台读图门已用 [3项定向测试](test_source_depth.py)、[电脑七帧严格复验](results/spatial_runtime_z16_crossplatform_20261110/validation.json)和[Orin 新版拉回核验](results/orin_runtime_20261110T112334Z_82eeba/local_audit.json)确认。第一次 302e 盒端尝试因 Pillow 将原 PNG 解成 `I/int32` 而在首帧被拒，[失败日志与首错](results/orin_runtime_20261110111450Z_failed/failure.json)完整保留；窄修后的 c466 独立版本一次执行成功，24项包成员前后哈希一致。它只证明合成文件在盒端CPU运行；[部署详情](ORIN_DEPLOY.md#2026-11-10-新版统一入口盒端文件复验)保留版本、命令与边界。旧 d1、302e 和112帧包及结果各自冻结，不作为最新入口的同版验证。

## 现在从哪里看

| 状态 | 入口与结果 | 证据边界 |
| --- | --- | --- |
| 可以运行 | [112帧主控回放](replay_real.py)与[历史冻结结果](results/moving_replay_with_route.json)；大屏在 `AI_Visualization/View_Code` 执行 `npm run replay:moving -- --input=Main_Control/integration/results/moving_replay_with_route.json`，使用其打印的隔离本机地址查看。 | 回放读取已存165408数据，不启相机；该112帧是当时源码快照，最新Runtime未重跑。原4317旧进程没有切到本轮版本。 |
| 可以运行 | [逐帧公共入口](runtime.py)、[82帧子集回放](replay_runtime.py)、[历史冻结版82帧验证](results/common_runtime_release_20261110/validation.json)与[真实JSONL](results/common_runtime_release_20261110/dashboard_real.jsonl)。 | 82帧结果是当时源码快照，最新入口只做受影响短链复验；新入口的合成文件链已在 Orin 运行，真实82帧新版未重跑，也未启相机。 |
| 已验证 | [大屏验证记录](../../AI_Visualization/方案讨论/06-最小系统真实状态大屏验证-20261109.md)、[隔离HTTP接收回执](../../AI_Visualization/方案讨论/验证样本/隔离服务112帧路线接收.json)和[主控结果核验](verify_real_result.py)：同版接收112帧、36条路线查询、路线几何与EOF撤销。 | 回执的输入、采集manifest、路线包及输入/定位源码 SHA-256 与当时冻结文件一致；它证明该版软件和隔离 HTTP 消费，不代表浏览器视觉或现场行走验收。 |
| 已验证 | [Orin回放核验](results/orin_20261109T172028Z_d83511/validation.json)、[盒端摘要](results/orin_20261109T172028Z_d83511/orin_replay_summary.json)与[逐帧结果](results/orin_20261109T172028Z_d83511/orin_replay_result.json)：同批112帧经 Orin 系统 Python/CV 在单核低优先级下运行，95帧追踪、36条路线查询，原时钟和来源逐帧一致，EOF撤销。 | 仅已存文件回放；路线可行动0、引导事件0。盒端实时并行、现场复走、浏览器视觉和实际声振仍未验。 |
| 已验证 | [历史冻结版公共入口](results/common_runtime_release_20261110/summary.json)：真实82帧有65帧追踪、14帧丢失、3帧初始化，参考帧后6条路线查询均不可行动；`owner_file` 另有3帧成功，任务参考夹具同epoch保留、换epoch撤销。[隔离HTTP回执](results/common_runtime_release_20261110/http_receipt.json)及[回执核验](results/common_runtime_release_20261110/http_validation.json)记录82画面、92真实事件和两组独立测试会话实际接收。 | 这份82帧属于当时源码快照；真实来源无显式任务声明，任务参考和身体方向保持未知。最新源码未重跑完整82帧，浏览器视觉和实际声振未验。 |
| 已验证 | [历史合成七帧HTTP链](results/spatial_closed_boundary_http_final_20261110/validation.json)、[隔离HTTP回执](results/spatial_closed_boundary_http_final_20261110/http_receipt.json)与[HTTP核验](results/spatial_closed_boundary_http_final_20261110/http_validation.json)：原Z16经公开`SpatialEngine.update`及严格权威格集合校验，直行→未知→左绕→侧阻撤销→补看恢复；7帧+37事件被同一大屏server接受。 | 该HTTP回执属于当时源码快照；原身体、位姿、任务均为合成固定夹具，生产`movement_permission=false`。注入时钟不证明真实墙钟延迟或设备声振。 |
| 已验证 | [Orin 最新统一入口七帧结果](results/orin_runtime_20261110T112334Z_82eeba/summary.json)、[严格验证](results/orin_runtime_20261110T112334Z_82eeba/validation.json)与[拉回核验](results/orin_runtime_20261110T112334Z_82eeba/local_audit.json)：c466 版本实际调用同一 Runtime 与 `SpatialEngine.update`，原动作、312/387路径格、原来源和时效与本轮PC结果一致；成人合成 f1/f7 各独立调用一次。 | 单核低优先级文件执行，未启相机、模型或声振；成人更新耗时478/1053毫秒，不能据此签实时。旧 [d1版七帧](results/orin_spatial_20261110T090552Z_ff6b30/local_audit.json) 是历史冻结结果。 |
| 已验证 | [Scene同入口213545文件回放](../../Scene_Capture/evidence/live_update_v1/full213545/查看结果.html)、[165408位姿开发显示](../../Scene_Capture/evidence/live_update_v1/pose165408/查看结果.html)、[冻结生产包来源显示](../../Scene_Capture/evidence/live_update_v1/pose165408_frozen/查看结果.html)及[Scene模块入口](../../Scene_Capture/README.md)。 | `live_update.py` 已接 `SurfaceV1` 共用 `SceneCore.process`；文件路径及 producer-bundle 冻结来源已验。设备实时入口仍未实机验收，场景展示不提供通行许可或第二份选路判断。 |
| 已验证 | [人体适配源码](../../Moxing/body_measurement_lab/github/ai-eyes-body-model/body_measurement_lab/src/body_spatial_adapter.py)与[合成夹具接合结果](results/body_fixture_spatial/summary.json)；[眼镜五视图设计包](../../Mo_eyes/结构方案/20261109_D2_R1_五视图/设计说明.md)；[腰盒/供电准备](../../Mo_eyes/compute_box_20261109_v1/README.md)及[眼镜腰盒接口边界](../../Mo_eyes/integration_readiness_v1/README.md)。 | 人体结果只用夹具；眼镜图纸和腰盒占位/历史遥测是设计与准备，不是拆机、供电、佩戴或制造放行。 |
| 待用户 | 集中补实际安装高度、人体穿戴与行进方向、路线起点及复走、唯一播放器声振回执、腰盒取电与佩戴。 | 空间 `check.py` 当前最终快照 `a982b78d…` 的有限七帧正确性已在PC和新版Orin文件复验；成人合成末帧单次更新仍约1.05秒，整机实时并行、浏览器实际布局与真实声振未验。 |

## 当前同入口增量与边界

`IntegrationRuntime.handle_packet` 的可选 `spatial_context` 已让[合成七帧原Z16](results/spatial_runtime_unified_timed_20261110/result.json)从同一入口实际调用 `SpatialEngine.update`，再经冻结完整格 oracle、原帧/pose/人体/任务/地面来源及最早截止核验后，只向 fixture 控制器发测试事件。生产上下文入口必须由外部可信回调核当轮 session、标定、原深度文件像素、地面与人体档案、独立身体和任务方向；只使用本入口当前 RGB 位姿，经同批已核 `T_rgb_depth` 组成 `T_anchor_depth=T_anchor_rgb×T_rgb_depth`。缺其中一项撤销空间而保留仍有效的位姿；生产 v2 的 `movement_permission=false` 不转换为行走许可。[变换与错帧/错钟/到期测试](test_runtime_spatial_transform.py)已通过。真实记录缺地面/身体方向/近段连通，本入口没有给它补造正常绕行结论。

`handle_packet` 可选消费[ObjectFeed桥](perception_bridge.py)：[同批真实RGB三帧模型回放](results/real_rgb_object_3_gpu_originclock_20261110/result.json)只在PC做一次小范围GPU功能检查，原RGB设备帧号、绝对毫秒与时钟域、图片SHA独立保存，ObjectFeed媒体秒是明确的本批首帧差值。原到帧单调时基及模型/排队耗时都计入300毫秒：f00000/f00001过期不可读，f00002有效空候选；[隔离HTTP历史回执](results/real_rgb_object_3_gpu_originclock_20261110/http_receipt.json)同源上传3图，只在f00002展示空观测，EOF清空。它没有检出椅子，也没有跨彩深距离。另[感知桥定向测试](test_perception_bridge.py)以明确合成候选验证非空框/轮廓/track_id、同run稳定ID与换run隔离，310毫秒或恰好到期不得续期；只有深度失效而RGB来源/时钟仍独立有效时保留二维对象并撤位姿/空间/路线。该三帧结果属于当时源码快照，之后的桥时效修正以定向测试为据，不重写历史输出。

已有[同源五帧路线回执短测](results/route_context_real5_final_20261110.json)读取 f00076–80 的真实保存记录，位置有来源，但合成注入的身体方向仅用于测试 `T_route_anchor=T_route_rgb×inv(T_anchor_rgb)` 和错帧/错epoch/到期门；空间回执明确 `connected_passage_valid=false`、`near_connection_unverified`，5帧均不允许行动。冻结七帧箱体检查段从z=1.75米起，不能把手持开发路线或当前人位到检查段之间未测的近段拼成可走路径。正常 live 处理结束还须用独立可信当前时钟重新核位姿、空间及ObjectFeed各自原截止；[定向回归](test_runtime.py)中处理后pose/space过期分别撤销，未用离线注入钟冒充现场延迟。

本轮版本快照分别保存在各结果的 `source_sha256`，不能把接口继续修正后的文件当成旧快照源码。[同源五帧路线拒绝](results/route_context_final_guard_20261110.json)和[七帧同入口空间/引导](results/spatial_runtime_current_interface_20261110/validation.json)均保留原事件及当时源码/输入哈希；后者的[隔离HTTP回执](results/spatial_runtime_current_interface_20261110/http_receipt.json)为7图/37事件、绕行候选路径可见、生产许可false。空间 `check.py` SHA `a982b78dc1c095703b2146f47e2634bd10fa3ad8221291a181076ab71c18aef8` 是空间owner待独立复核的性能候选，不与旧f72源码的d1 Orin结果混算。该候选在这次PC七帧 `SpatialEngine.update` 约124–271毫秒/帧，未包含真实相机、模型并行、投影传输和实际声振延迟。

正常 `handle_packet` 可选传 `spatial_context`、`navigation_context`，构造或核验失败均只撤空间/路线行动而保留仍有效的同帧pose。生产 `spatial_context` 需 `integration-spatial-context.v1`，并由独立 `verify_space_context(packet,context)` 认可：同run/session/stream/frame/标定的原Z16、已核 `T_ground_depth`、`body-profile`宽高厚/余量及来源、独立身体方向回执、`TaskDirectionProvider`已确认任务参考、各项原截止和从处理后当前时钟读取的发布时间。`T_anchor_depth=T_anchor_rgb×T_rgb_depth` 的右侧必须是同批已核 depth→RGB 外参；缺跨彩深核验、身体方向或来源时不默认单位矩阵。`navigation_context` 只从当前路由位姿和独立身体证据变换路线坐标，生产空间v2许可false使同帧回执 `connected_passage_valid=false`，近段未测原因独立列出。`perception_bridge` 只发布同源RGB的ObjectFeed二维候选；离线需明确原时间映射，live需本进程可信到帧单调时基。只失深度而RGB健康时保留二维，pose/space/route行动撤销；源session/时钟或RGB本身失效才全撤。接口目前没有接实测人体、真实身体方向、地面标定或唯一播放器。

处理段计时仅作诊断：已核旧空间引擎的[七帧PC记录](results/spatial_runtime_unified_timed_20261110/result.json)每帧 `SpatialEngine.update` 约916–1448毫秒，超过该测试帧0.5秒期限，不能称实时可用。空间owner随后产生了不同SHA的等价几何候选，[当前短回放快照](results/spatial_runtime_guarded_20261110/result.json)观察到约120–280毫秒/帧，但尚待owner冻结与独立复核；不拿候选计时替代随身并行实时验收。[三帧实际模型记录](results/real_rgb_object_3_gpu_originclock_20261110/result.json)另有model、pose/route、投影与JSON序列化各段耗时；第二帧因原龄到期根本未执行模型，不能把总处理墙钟等同模型延迟。上述计时均不重置原观察时间。旧112帧Orin包和d1七帧盒端结果是各自冻结源码的历史文件验证，本轮新runtime尚未部署盒端。

## 逐帧公共入口

`runtime.py::IntegrationRuntime` 由调用方提供采集批次、流 ID、可选的已存路线包及运行模式；`handle_packet(FramePacket, evaluation_source_ms=...)` 是文件回放和 `SharedInput.subscribe` 的同一入口，现有 `producer.from_scene_capture` 的 `owner_file` 也已实接。它只从该包的 RGB/Z16、原帧号、时间域和本批标定构造 `navigation.Frame`，调用空间模块现有 `validate_intrinsics` 核当轮原深度投影条件，再调用 `NavigationPipeline.process_frame` 与 `TaskDirectionProvider.observe`。真实记录未提供显式任务声明，任务参考为 unknown；相机光轴、相机位移趋势和身体方向分别保存，身体方向仍无来源。`declare_task_reference` 只接该提供者合同内的显式初始化事件；普通 `start_guidance` 不自动确认。fixture 已证明任务参考同epoch保持、换epoch撤销，独立 tick 在其截止时刻撤销而不等待位姿过期。当前缺已核地面变换等，不调用完整通行判定，输出 `spatial_status=unknown` 和缺项；设备报告外参可供开发位姿估计，跨像素标定尚未独立验证时也在缺项中明示。路线查询须晚于保存包全部参考帧的最大原时间，避免从未来参考帧获益；跨设备时间映射仍需独立依据。不同来源批次必须明确传自己的 `source_capture`、`stream_id` 和预期 session，不能凭相机 yaw 猜身体方向。

`tick(now_source_ms)` 用同一原来源时间域分别撤销到期任务参考、位姿与路线，不等待下一帧；`pause_source()` 和 `resume_source()` 要求恢复后新原帧，`handle_source_status({"state":"eof"})` 撤销终态。`handle_control(message)` 只转交已有 `GuidanceControl.handle` 的正式意图、连接和回执；播放/取消输入回执仅在控制器确实登记后才投影，不把测试接收说成已真实发声。生产实例默认拒绝 synthetic fixture。演示调用方可按 `SharedInput.subscribe(lambda packet: consume(runtime.handle_packet(packet)))` 和 `subscribe_status(runtime.handle_source_status)` 接上。实时模式只接受 `realsense_live`/`dual_live` 且必须由调用方注入独立可信时钟核验函数及同源 `evaluation_source_ms`；历史文件即使附评估时间也不能升为 live。当前未接实际相机，也未核现场安装标定。没有身体方向、已核地面变换、人体档案、正式空间批准和唯一播放器回执时，仅产非行动状态。

在仓库根目录运行一条有来源的82帧子集，并用现有大屏 `integration_projection` 与协议核其画面/事件负载：

```text
py -3.11 Main_Control/integration/replay_runtime.py --capture Scene_Capture/captures/20261109_165408 --route Main_Control/route_navigation/evidence/development_route.json --fixture-decisions Main_Control/integration/results/synthetic_control_sequence.json --limit 82 --out-dir Main_Control/integration/results/common_runtime_new
py -3.11 Main_Control/integration/verify_runtime.py Main_Control/integration/results/common_runtime_new --route Main_Control/route_navigation/evidence/development_route.json
& AI_Visualization/View_Code/node_modules/.bin/tsx.cmd Main_Control/integration/validate_runtime_dashboard.ts Main_Control/integration/results/common_runtime_new
& AI_Visualization/View_Code/node_modules/.bin/tsx.cmd Main_Control/integration/receive_runtime_dashboard.ts Main_Control/integration/results/common_runtime_new
py -3.11 Main_Control/integration/verify_runtime_http.py Main_Control/integration/results/common_runtime_new
```

当前[82帧结果](results/common_runtime_release_20261110/summary.json)、[故障恢复JSONL](results/common_runtime_release_20261110/pause_recovery.jsonl)及[任务方向夹具](results/common_runtime_release_20261110/direction_fixture.json)保留原采集时间。真实/合成控制分开；合成开始→暂停→继续→结束是同一任务的 HTTP 测试会话，有界补发属于另一控制器的独立测试会话。前者暂停确认一次、无新帧恢复拒绝、结束后迟到消息拒绝；后者仅在取消 ACK 与新依据后补发一次。所有回执显式 synthetic，无实际声振。大屏发送器按原帧间隔映射 `at`，不会把实际晚发时刻当新观察；[正式发送分支三帧延迟负例](results/common_runtime_final_pass_20261110/http_receipt_delayed_three.json)记录故意晚发旧位姿409后新帧恢复。

HTTP 状态接合按同一问题累计：首轮完整发送在 EOF pose/task 顺序被拒；第二轮真实82帧已收，但同一任务暂停后的恢复提示先于 task.active 被拒。第三轮先用固定 JSONL 的三帧加两组 fixture 测顺序，再完整发送，当前回执[真实82帧与两组fixture](results/common_runtime_release_20261110/http_receipt.json)0非预期拒收。引导夹具另有一次漏发紧急提示取消 ACK 的测试适配失败：控制器正确阻止补发；补齐夹具 ACK 后受影响分支通过，失败目录保留在 `results/common_runtime_final_20261110/`。这些是实际失败与修复记录，不计为设备输出故障。公共入口运行前后核源码、采集清单、路线包和 fixture 哈希；旧112帧电脑结果及 Orin 部署包保持各自已验哈希，不随本入口版本更新。

公共入口使用当前输入、定位与路线包版本；先前已验的112帧电脑结果及 Orin 部署包保持原哈希，不随着本入口或其他聊天更新而改写。不同版本须分别看各自 `validation.json` 的源码/路线 SHA，不能混作同一轮验收。

空间模块修复闭边界后，主控的[公开决策接合入口](replay_spatial_decisions.py)从同批合成首交 Z16 和逐帧位姿实际调用 `SpatialEngine.update`，再复用[严格验证](probe_depth_decision_guidance.py)与空间侧[独立冻结权威格集合](../../Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json)核每格坐标、来源、期限，防止漏格或删除旧来源后续期。旧直行入口仍要求截止等于本帧 `frame+max_age`；绕行显式允许更早来源格缩短期限。当前[七帧原结果](results/spatial_closed_boundary_http_final_20261110/result.json)为“直行→未知→左绕→侧阻未知→补看左绕”，导航提示2、停步3、暂停确认1、取消6；短间隔静默帧不强迫重复播报。合成固定任务/方向是唯一可转成 `GuidanceControl(fixture_mode=True)` 的测试依据，原 `spatial-check-result.v2.movement_permission=false` 保持原样。大屏[公开投影JSONL](results/spatial_closed_boundary_http_final_20261110/dashboard.jsonl)与[隔离HTTP回执](results/spatial_closed_boundary_http_final_20261110/http_receipt.json)分开保存；HTTP使用注入回放时钟，明确保留原SDK域、主机采集/评估、暂停缓存后的发布时刻和每次HTTP墙钟耗时。f7源图/评估早于“继续”，展示在控制恢复后才发布，剩余期限扣去缓存时长，原截止没有延长。

逐帧历史查看：直接打开现有大屏团队的[七帧离线查看页](../../AI_Visualization/素材/records/spatial-seven-review.html)，点击“查看保存的七帧”，用“上一帧/下一帧”看原空间格和开发候选路径；其内嵌JSONL解压后与本轮[原样JSONL](results/spatial_closed_boundary_http_final_20261110/history_v2.jsonl)逐字节相同。也可在[固定空间查看页](../../AI_Visualization/View_Code/spatial-check.html)导入[原样v2数组](results/spatial_closed_boundary_http_final_20261110/history_v2.json)或JSONL，[导出清单](results/spatial_closed_boundary_http_final_20261110/history_manifest.json)保留源哈希。页面标合成历史、原时间/期限及无当前行动许可；翻页不续期。HTTP回执证明数据接收，实际浏览器视觉布局仍未验。

## 可执行入口与历史冻结结果

在仓库根目录运行（Windows 上 `py -3.11`，Linux 上换为相应 Python）：

```text
py -3.11 Main_Control/integration/audit_capture.py Scene_Capture/captures/20261109_165408/capture.json --out Main_Control/integration/results/moving_capture_audit.json
py -3.11 Main_Control/integration/replay_real.py Scene_Capture/captures/20261109_165408 --route-package Main_Control/route_navigation/evidence/development_route.json --out Main_Control/integration/results/replay_new_run.json
py -3.11 Main_Control/integration/verify_real_result.py Main_Control/integration/results/replay_new_run.json
py -3.11 Main_Control/integration/run_spatial_baseline.py Main_Control/spatial_check/example_synthetic/input.json --source Main_Control/spatial_check/check.py --out Main_Control/integration/results/synthetic_spatial_baseline.json
py -3.11 Main_Control/integration/probe_synthetic_guidance.py Main_Control/integration/results/synthetic_spatial_baseline.json --out Main_Control/integration/results/synthetic_guidance_probe.json
py -3.11 Main_Control/integration/replay_synthetic_space.py --out-dir Main_Control/integration/results/synthetic_space_sequence
py -3.11 Main_Control/integration/replay_synthetic_control.py --out Main_Control/integration/results/synthetic_control_sequence.json
py -3.11 Main_Control/integration/probe_depth_decision_guidance.py Main_Control/integration/results/synthetic_space_sequence/events.jsonl Main_Control/integration/results/synthetic_space_sequence/spatial_results.jsonl --out Main_Control/integration/results/depth_decision_guidance.json
py -3.11 -m unittest discover -s Main_Control/integration -p test_depth_decision_clock.py -v
py -3.11 Main_Control/integration/replay_body_fixture.py --bundle Moxing/body_measurement_lab/github/ai-eyes-body-model/body_measurement_lab/reports/runs/20261109-occupied-profile-spatial-v1/synthetic-bundle.json --session Moxing/body_measurement_lab/github/ai-eyes-body-model/body_measurement_lab/reports/runs/20261109-occupied-profile-spatial-v1/synthetic-session.json --spatial-input Main_Control/spatial_check/example_synthetic/input.json --out-dir Main_Control/integration/results/body_fixture_spatial
py -3.11 Main_Control/integration/build_dashboard_payload.py --real-replay Main_Control/integration/results/moving_replay_with_route.json --synthetic-control Main_Control/integration/results/synthetic_control_sequence.json --depth-guidance Main_Control/integration/results/depth_decision_guidance.json --out-dir Main_Control/integration/results/dashboard_payload
```

`audit_capture.py` 实读同一采集 session 的原始 RGB 和 Z16、逐帧号、同一时间域的双流时间戳及当轮内参/尺度。结果有每帧有效深度比例和中央深度中位数；它不估算地面或给通行许可。此批记录没有已核的相机到地面变换、人体档案及身体行进方向，故空间与路线状态为未知/未就绪。COLMAP 轨迹有尺度不一致，不作为本轮米制位姿。

`replay_real.py` 在同一批 112 组记录上，实际逐帧调用 `sensor_input.SceneCaptureReplay`、`route_navigation.LocalTracker.update` 和 `spatial_check.check.validate_intrinsics`。本次得到顺序局部位姿 `tracking` 95、`lost` 14、`initializing` 3；参考系 epoch 发生重置，结果中的完整 `pose_result` 保留 RGB 光学系、变换方向、4×4 矩阵及质量指标，不能跨 epoch 拼成稳定地图。空间是地面 x 正向镜头左的坐标系；要进入空间检查须有依据地接上 `T_ground_anchor × T_anchor_rgb × T_rgb_depth`，不能把相机平移直接代入。`validate_intrinsics` 只核当轮深度流反投影前提；完整空间判定仍缺地面变换与人体依据，未调用 `check.inspect`，因此结果保留未知。`lost` 当帧撤销旧位姿；EOF 另有 `source.eof` 撤销事件，最后一帧曾 tracking 不代表流结束后仍有效。此结果 JSON 是主控生成的只读快照，不自行启动大屏或播放器；同版112帧及路线已被大屏隔离 HTTP 服务消费，浏览器视觉与实际声音/震动仍未验。

该入口还实际调用 `guidance_control.GuidanceControl` 的断连入口，记录缺空间依赖时 `guidance.status.last_reason=DEPENDENCY_UNAVAILABLE`、0 条 `guidance.event`；未握手状态下不提交虚构的用户开始指令。结果保存运行前源码和采集 manifest 的 SHA-256，运行后复核未变；此前无哈希版本的 `moving_replay_all.json` 保留为旧接口证据。

该入口若传入已存开发路线包，会在本批后36组查询帧上实际调用 `RouteNavigator.localize/step`。本轮重放得到局部定位 34 组、丢失 2 组；路线推进因起点、身体方向或空间证据不满足而保持非行动状态。它使用同一批记录查询，不是独立复走验收。

统一输入与定位模块交付冻结后，重新全量运行 112 帧并重建 `moving_replay_with_route.json`。`verify_real_result.py` 核当前文件的源码/manifest/路线包 SHA-256、逐帧来源、f00034 丢失当帧撤销、EOF 撤销和路线均非行动状态；通过。当前位姿 `tracking` 95、`lost` 14、`initializing` 3；保存路线查询 `localized` 34、`lost` 2，路段状态为起点未确认 33、身体方向未核 1、参考不足 2。旧 23:15 同名结果已被当前结果覆盖，不作为当前版证据。

`run_spatial_baseline.py` 动态导入并调用现有 `spatial_check/check.py::inspect`，保留完整 `spatial-check-result.v2`。输入明确是合成深度和暂定人体尺寸，结果“通过候选”只证明该源码正向路径执行，不代表真实场景可走。

`probe_synthetic_guidance.py` 把上述原样 v2 空间结果送进 `GuidanceControl`，得到 `SPACE_NOT_APPROVED`、0 条提示事件，证明“通过候选”仍不能越过行动许可边界。

`replay_synthetic_space.py` 复用空间模块自身射线场景生成器，每步保存合成 Z16、输入事件和 `SpatialEngine.update` 的完整输出。此序列为 `STRAIGHT→OBSERVE→OBSERVE→OBSERVE→OBSERVE`；遮挡视线后的未知不算侧路已观察。空间模块已调整自测并通过：真值网格可绕行，深度射线不足时保持未知。

`replay_synthetic_control.py` 使用完整且有明确几何真值的合成网格，实际调用 `SpatialEngine.decide_grid`；它仅是网格选路和提示调度子链，独立于原始深度射线的遮挡证据，缺原深度帧与位姿归属。动作依次 `STRAIGHT→DETOUR_LEFT→OBSERVE（当前选中侧受阻）→DETOUR_LEFT（恢复）`。仅在 `GuidanceControl(fixture_mode=True)` 中，把这些合成网格候选映射成 `synthetic-guidance-approval.v1` 测试依据；生产空间 v2 的 `movement_permission=false` 继续拒绝引导。测试序列实际得到 `guidance.event`、`output.cancel`、暂停仅一次确认、无新帧恢复拒绝、新帧恢复、结束后迟到事件被阻断。`output.cancel.result` 为明确标记的合成测试回执，不代表设备真的停声。本段为旧网格子链证据；现行合成原深度七帧完整来源链见本页顶部与 [新版严格验证](results/spatial_runtime_z16_crossplatform_20261110/validation.json)。

`probe_depth_decision_guidance.py` 的旧定向结果只覆盖合成深度直行与撤销子链。对第一帧 `advance`，核同帧/session/epoch、原深度哈希、人体/任务/地面来源、期限与身体方向后，fixture 控制器生成直行提示；第二帧深度遮挡使 decision 为 `observe`，控制器发 `output.cancel` 撤销旧事件并生成停步提示。现行公开入口已在原Z16七帧中另验绕行及完整来源；旧直行结果不能替代这份新版证据。

该适配现把原帧时刻、评估时刻与 `frame + max_age` 截止点映射到同一个注入回放时钟：评估向上取整、期限向下取整，事件截止点沿用原帧截止点，不从消费时刻重新计时。首帧原时间 10.03/10.04/10.53 秒分别映射为 100000/100010/100500 毫秒，直行事件也在 100500 毫秒到期。原 SDK 时间戳及其时间域另存；过期、恰好到期、评估早于采集、跨帧时间倒退和同帧重读均拒绝。定向回归 5 项通过；原直行→未知撤销仍通过，生产模式拒绝 fixture 来源。

`replay_body_fixture.py` 实际调用 `body_spatial_adapter.adapt`，把标为 `fixture` 的穿戴尺寸组合转换为 `spatial_check` 的 `body` 入参，再对合成深度运行空间检查。宽 0.522 米、厚 0.322 米、高 1.78 米、每侧余量 0.03 米均来自该夹具；空间所需宽 0.582 米，网格已观测宽下界 0.6 米，得到 `ready_for_spatial_review` 和“通过候选”，但 `movement_permission=false`。撤掉本次条件确认后返回 `unavailable` 且四项尺寸全为 null。夹具不是用户实测档案，不进入真实移动记录的空间判定。

`build_dashboard_payload.py` 调用大屏模块现有 `integration_projection`，生成112帧真实画面路径、原采集时间/时间域、同帧位姿，以及网格调度和深度直行撤销两条独立合成状态的只读负载。文件不重写原帧时刻，也不把缺空间结果伪装为有效 v2。大屏现有回放入口已对同版真实112帧及36条路线查询完成隔离 HTTP 接收；本目录负载另保留合成提示状态，浏览器视觉和真实播放未测。

`replay_clock.py` 用原采集时间差推进回放，分别保留感知和空间期限；同帧重读不续期，暂停、断流和参考系 epoch 变化撤销已有依据。核验命令：`py -3.11 -m unittest discover -s Main_Control/integration -p test_replay_clock.py -v`。

当前已接真实统一输入、顺序位姿、已存路线定位和隔离大屏消费；真实空间行动依据仍缺，正式 `guidance.event`/`output.cancel` 与唯一播放器的整机接合未完成。必须保留原采集时刻与时间域；回放统一注入时钟，不在读取或显示时刷新旧帧有效期。空间判断采用自身期限，感知结果另按其 300 ms 期限处理。位姿参考系 epoch 重置时撤销旧图及路线状态；没有身体方向依据时不把相机 yaw 当作身体朝向。大屏和测试接收端只记录已提交事件，实际播放与停声仅接受唯一播放器回执。

## 教室正式包安装自检

每次发布教室引导包后，在盒端用 [verify_classroom_guidance_release.py](verify_classroom_guidance_release.py) 核安装。传入正式发布绝对目录和本次结果文件；程序逐件核 `manifest.json` 源码 SHA、两项 `.so` 存在且能加载，并确认射线实际选用 `native_rays_4workers_channels`、彩深投影实际选用 `native_exact_projection`。缺库、哈希不符或退回 Python 后端均输出 `status=failed` 且退出码非零。

```sh
/home/mylin/Desktop/Eyes/control_stack/.venv/bin/python /home/mylin/Desktop/Eyes/control_stack/tools/verify_classroom_guidance_release.py --release /home/mylin/Desktop/Eyes/control_stack/releases/classroom_guidance_7a76fcd44710 --out /home/mylin/Desktop/Eyes/control_stack/results/classroom_guidance_20261116_install_check_7a76/receipt.json
```

本次正式包[安装通过回执](results/classroom_guidance_20261115/install_check/receipt.json)与独立副本[缺射线库拒绝回执](results/classroom_guidance_20261115/install_check/missing_ray_negative.json)已保存。此项只核安装与原生后端，不启相机、麦克风、声卡，也不替代现场引导验收。
