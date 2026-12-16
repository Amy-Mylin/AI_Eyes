# 近地风险到统一播放器的隔离接缝

状态：仅供测试。此目录新增代码；`ground_alert_candidate_20261114` 的 `near_ground.py`、`recovery_runtime.py` 与活动发布未改。两文件本机 SHA-256 与冻结清单一致。

`make_candidate_runtime(...)` 是正常候选入口：把冻结 `RecoveryRuntime` 的 `player` 注入为 `ObstacleContractPlayer`，再在每次 `observe(...)` 返回后核当前依据。真实近地判断首次调用 `request('ground_blocked', epoch, seq, observedNs+500ms)` 时，生产端以 `put_nowait` 投递 `interaction.v0.1 scene.result`；本帧近地不再可信即撤当前风险。独立遮挡/变窄只在真实 `row.state=blocked`、`gap_evidence.reason=occlusion/narrow`、同帧 `sourceRef/seq/epoch` 与原期限全吻合，而且冻结语义层确实 `request('blocked'|'narrow')` 时输出短动作“停！”。`held/unknown/视角变化` 不建新事件、不刷新；只有已匹配当前事件 `started` 回执的纯“停！”可在最后真帧原期限内尾播，未起播、明确复得、到期以及人工暂停/结束/断线立即撤。NG未知不误撤同帧可信独立险。两类风险共用一个 source、控制器和 Nuo 出口，事件段 ID 含风险类别。`navigation.decision=stop`、`movement_permission=false`，不产生行走许可，也不会构造 `ClassroomAudio`、`pw-play` 或第二播放器。

每个首次风险的 `state_id/risk_segment_id` 固定为会话、epoch、风险类别、风险段与首次确认帧；随后同段新真帧保留同一 ID，同时递增来源 `sequence` 和原观察时间。每帧 `valid_until_mono_ms` 从本帧原始 `deadlineNs` 向下取整，不按排队或发送时间续期。暂停后的局部“继续”须先取得取消停声与清队列的可信确认；`resume_local_observation(...)` 用提供的真实控制意图构建新 epoch 的 source/runtime，旧源闭合、旧帧不能复活，全局合同序号继续递增。路线继续仍守原有路线、空间与位置批准门。

纯软件联测显式用 `evidence_mode=synthetic`：生产源为 `test_fixture`，已握手输出为 `interaction`，两端绑定同一时钟 ID 与实例。控制器 fixture 模式只收这个已验源的 `scene.result` 和绑定输出的原始回执；未绑定输出的旧单元测试仍可使用旧 `test_fixture` 回执。生产 `live` 的来源及回执检查保持原有规则。

主控事件循环用 `CandidateCoordinator.pump()` 把队列交给 `GuidanceControl.handle(...)`，再把其 `guidance.event` / `output.cancel` 原样交给 `NuoClient.publish(...)`。私有静音回放已通过 `connect_output()` 做双方能力握手，活动 Nuo 服务未接。`NuoClient` 的回执经 `on_receipt()` 快速入队，消息泵稍后送控制器，避免在接收回调内再次等待同一连接。可信单片完整 `playback.status=completed` 经控制器确认后按事件 ID 对回当前风险段，让候选记住已完播；旧段迟到回执不能标记新段。暂停和结束必须由有效 `control.intent` 进入控制器；被接受后本生产端关闭，积压风险丢弃，继续须按新 epoch 重建来源。输出断线也关闭源，控制器记录撤销意图，设备是否停声保持未知。

风险解除使用独立于普通观察队列的撤销通道，优先处理并屏蔽同一风险 ID 的积压帧。若控制器当前事件确实是该风险，隔离候选调用控制器 `withdraw_observed_risk(state_id, now)`，只撤指定事件并清除该段危险记忆；整体仍不可通行，不发新的行动许可或安全播报。旧段重复撤销和错误目标均不影响新段，同文新风险可再次请求。取消请求已交唯一出口也不等于设备已停声。
撤销待处理时先最多消化 8 条已到回执，让完整完成回执有机会锁定同险记忆；其后必处理撤销，不让回执洪泛无限推迟停声请求。

当前不能作为真实播放验收：

- 原控制器要求有效会话与可信主控/播放器握手；本候选没有伪造真人启动或通行许可。风险解除使用 `GuidanceControl.withdraw_observed_risk(...)` 公有方法，正式接线和实际停声回执仍未验收。
- 双方显式握手 `guidance_refresh=true` 时，控制器才用同一 `event_id` 发送 `data.refresh=true`：新 `message_id` 与递增 `sequence`，新期限只来自更晚的同源同 epoch 已确认帧；首次 `issued_mono_ms`、短句、优先级和策略保持不变。未协商、旧期限已到、播报已确认完成或完成未知时不续。保存回放中 `ground_blocked` WAV 头长约 3.56 秒，因此持续风险需要真实新帧来保持播放依据；刷新不是重新起播或语音已听见的证据。
- `NuoClient` 可转发控制器取消，但 Nuo 当前对 `target_event_id` 的实际处理与停声回执仍有缺口，见统一播放器适配检查。软件对照不证明真实蓝牙、实际发声或用户听见。
- `max_pending` 队列满时 `dropped` 递增，调用返回 `False`；调用方必须将此视为未交付，不能宣称已提醒。后台事件循环须持续 `pump()` 和 `tick()`，否则风险事件或期限不会及时处理。候选尚未接活动 `classroom_runner` 启动入口。
- 输出适配器拒绝消息或连接失败时，`delivery_errors` 留下错误、来源关闭，控制器转为输出断线和停声未知；不会继续用旧帧重试。

验证命令（从本目录执行）：

```powershell
py -3 -m unittest -v test_producer.py
py -3 -m unittest -v test_nuo_loopback.py
py -3 replay_candidate_control.py --input results/replay_3000_4900.json --output results/control_3000_4900.json
```

测试读取已保存的真实原帧计算结果 `../results/classroom_live_20261114T065926Z_921f/replay_3000_4900_verified.json`：3187–3188 帧无可信凸起，3189 帧首次确认；检查稳定 ID、首次原期限和不放行。协议接线另用构造时钟、假输出端和测试预置的 active 控制器状态，验证一个危险事件、`priority=emergency` 与合同策略 `interrupt_policy=preempt_ordinary`，以及暂停、结束、断线、风险解除和发送失败的撤销语义。Nuo 接收候选实际按 `priority=emergency` 触发抢占，当前不解析 `interrupt_policy`；本候选传送合同示例规定的值，不依赖夹具特例。锁内回调与关闭回调测试在 0.5 秒限制内返回。以上不代表真人指令、Nuo 连接或实机语音通过。

盒端只读原始彩深连续 3000–4900 帧，通过 `replay_candidate_contract.py` 在冻结源码副本上重算；结果同步到 `results/replay_3000_4900.json`，本机与盒端 SHA-256 同为 `cd030e541c435c269e53d4d52dc31103f3f955bd812f53a4335d107c22ce94b8`。首次风险仍为 3189 帧，全部 1901 帧不授予通行许可；1177 个风险新帧消息、2 次按未知撤销、0 队列丢失。隔离主控内存输出对照 `results/control_3000_4900.json` 给出 2 个首次危险事件、1175 个同 ID 续期、2 个指定事件取消；其来源和控制均标为 synthetic。`test_nuo_loopback.py` 另通过真实 NuoClient 与本机假 TCP 对端核首发、续期、指定取消，无真实 Nuo 或音频设备。

连续主控对照现在通过合同 `start_guidance` 真入口从无通行许可状态进入既有 `actual_mode=active_local`，另以 `guidance.status.local_observing=true` 说明仅观察，启动时没有前进句。`active_local` 与现有 IntegrationRuntime 展示状态枚举一致；路线 `start_guidance` 仍需完整路线与空间批准。保存对照中的按钮消息为构造夹具，不冒充真人操作。

另用未参与原稳定窗口的 3605–3860 原片，在 `--synthetic-completion-ns 3558594104` 下模拟可信整句完成回执，结果为 `results/replay_3605_3860_completed_sim.json`：256 帧中近地 blocked 234、unknown 22，3659 帧施加模拟完成，未知撤销 1 次且只保留 1 个风险段。该回执是明确标注的模拟，不代表 Nuo 实际完播。完整播放记忆与当前风险输出授权分开：未知必须撤当前授权，已确证完播的同一危险不能因此自动重播。

`run_saved_rgbd_to_nuo.py` 是短窗口私有 TCP 候选入口。必须显式给 `--capture`、`--range`、`--endpoint`、`--clock-id` 和 `--output`；脚本从已存 RGB/Z16 与 `events.jsonl` 重算冻结 `RecoveryRuntime`，映射原帧时间到本轮单调时钟，过时帧跳过并逐号记录。几何检查在线程执行，异步泵持续处理控制器、NuoClient 回执和到期；SDK/补测写操作使用禁止替身。合同模式标为 `synthetic`，结果标为 `offline_wall_clock`，用户开始按钮为明确构造夹具；端点应是主控单独启动的私有静音 Nuo 候选，不可指向活动服务。未连接设备或声卡。举例：

结束确认现用同 `event_id` 等待原 `playback.status` 终态或独立期限，最多 2.5 秒；`controlAcknowledgements` 单列可信完成/取消/过期，`riskPlaybackReceiptStates` 只统计首危险事件，不把“已结束。”计成第二次危险。客户端在 `_send` 前因原期限已过而确实未发送的事件，另经本地主控账本报 `never_dispatched`，控制器可消除该事件的取消等待；已发、部分写入或传输失败不享这条路径，`output_stop` 仍按真实设备回执保留未知。控制确认由唯一 `GuidanceControl` 投递 information“已暂停。”/“已结束。”/局部恢复时“已继续，正在重新确认。”；任务模式确认与实际停声分开，重复或错误意图无第二句。

短窗 3187–3249 的前置 `row` 来自同一帧已保存 BoxMonitor 观察记录；脚本重新计算冻结近地判断及恢复语义，不宣称把所有空间算法从零重算。它过滤旧 `near_ground` 原标签，不使用旧近地正例制造新 blocked。私有 TCP 完成结果、原始 Nuo 静音日志及精确 SHA 快照在 `results/private_tcp_3187_3249_manifest.json`；这份结论只对应清单内冻结副本，不自动覆盖随后新增的独立遮挡/暂停继续代码。

独立遮挡的原图短回放见 `results/independent_5327_5342.json` 与 `results/independent_5567_5582.json`。首次真风险分别在 5330、5569 帧，均输出“停！”，后续视角变化撤旧；两段 held 无新起播或续期，近地均为 unknown，未发通过许可。当前没有同会话真正窄缝原片，`narrow` 仅有合同与反例测试，不能记为实测通过。

同源从第一次到第二次遮挡的完成记忆解锁，以当前 `image_gap_observation` 候选为依据：它只在 BoxMonitor 已有至少 5 个有效清晰帧、可见空隙回到本参考且本帧仍有效时产生；候选还须匹配 source_ref、frame、observed_ns、原期限、图像几何阈值与稳定视角，连续 5 帧才解锁同类短词记忆。`candidate` 只供这项音频去重解锁，不是身体通行许可。旧候选时间、未来帧及 ≥500 毫秒断档不得累计。盒端同一原片 5327–5582 的隔离模拟完成回执见 `results/independent_two_risks_5327_5582_completion_sim.json`，按原短句时长模拟 started/completed 后得 5330、5569 两个独立风险 ID；模拟回执不能代替真实播放器。

私有 Nuo 静音短窗分别保存于 `results/private_tcp_independent_5327_5342.json`（早期09d来源：已起播后视角变化取消）、`results/private_tcp_independent_5327_5342_fb8_tail.json`（同窗fb8尾播：已起播后在最后真帧原期限内完成）和 `results/private_tcp_independent_5567_5582_fb8.json`（第二窗完成）。三轮均标 `offline_wall_clock/synthetic`；Nuo 静音 sink 独立记录在对应 `private_tcp_independent_server_*` 目录。两轮完成是静音PCM与协议回执事实，不代表蓝牙、真人耳听或实际佩戴。

```bash
python3 run_saved_rgbd_to_nuo.py --capture /home/mylin/Desktop/Eyes/spatial_check/results/classroom_live_20261114T065926Z_921f --range 3187:3249 --endpoint 127.0.0.1:<私有端口> --clock-id <私有时钟域> --guidance-dir <隔离控制器副本目录> --output <隔离结果JSON>
```
