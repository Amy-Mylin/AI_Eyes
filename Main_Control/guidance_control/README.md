# 基础引导控制与提示回执 v1

2026-11-15：现有教室正常入口已接唯一 HFP 播报与蓝牙短口令，三条“暂停、继续、结束”在修正版原地复验中各一次生效并完整实听。前置 VAD 录音和 Paraformer 末块已在自有麦克风候选修正，Nuo 原件未改。页面开始可按需准备自有输出服务，结束只收束本轮自有子进程；当前 HFP 配置的整机重启恢复和完整持续行走仍待后续教室流程核对。[当前启动](../spatial_check/README.md) · [实际记录](../integration/results/wearable_first_20261115/首次佩戴核验.md)

# 当前统一播报软件候选

11月14日 `unified_guidance_999164ef91a9` 已在盒端完成原始彩深→主控→私有Nuo TCP→静音PCM的一键自检，结束确认完整。配置位于 `/home/mylin/Downloads/peizhi/control_stack/unified_candidate_check.json`。开始观察不要求先有通行许可；同险新帧只在协商能力后更新同一事件的原期限，暂停和结束撤旧源。声音实听、实时相机唯一输出和完整通行继续待验。[本轮交付、复盘与一条命令](results/unified_delivery_20261114/交付结果.md)

当前为主控软件适配版，供整合审查。只管理有限引导任务、提示事件和回执；不接麦克风、不生成ASR、不接管TTS/播放器、不启动声音或震动设备。默认真实模式不接收测试替身。生产消息从可信本机主控与交互通道输入；JSONL 标准输入不是对外开放的网络端点。

## 运行

在此目录运行：

```powershell
py -3 -m unittest -v test_control.py
py -3 replay_suite.py
py -3 cli.py --input input.jsonl --output output.jsonl
```

`cli.py --fixture` 仅供显式合成/历史回放；每次启动自动生成不同 `instance_id`。真实模式用主机单调时钟，并在输入空闲时每 200ms 检查时效。嵌入主控时调用 `GuidanceControl.handle(...)`，定时传入 `{"type":"guidance.tick"}`；每次状态读取也会检查过期。合成模式采用输入的 `timestamp_mono_ms`，不可据此称实时时延。

主控最小接合顺序：

1. 可信主控送 `capabilities.result`，其中 `producer.role=main_control`、`instance_id`、`clock_id`、`evidence_mode=live`、`data.scene_state=true`；重启/重连须重新握手。交互唯一播放器另送 `capabilities.result`，`producer.role=interaction`、同一 `clock_id`、`data.playback=true`，回执绑定这个播放器实例。
2. 主控送合同 `scene.result`，保留 `state_id`、递增 `sequence`、`observed_mono_ms`、`valid_until_mono_ms`、`coordinate_frame` 与 `navigation`，且消息须 `evidence_mode=live`。当前适配仅在 `coordinate_frame=body_forward`、`navigation.decision=pass|proceed`、`navigation.movement_permission=true`、`speech_fact` 非空且有效时形成局部行动提示；这项显式许可必须由主控空间与选路产生，不由本模块提升“通过候选”。`pause|stop|emergency` 的有效主控短句走危险停步通道，不要求可通行许可。缺字段按拒绝处理。`navigation.route` 如有则原样映射到内部路线依据，但仍经过下述白名单和期限校验。
3. 交互送合同 `control.intent`。只接受最终ASR且 `user_confirmed=true`，以及明确按钮输入；`start_guidance`、`pause_guidance`、`resume_guidance`、`end_guidance`、`repeat_guidance`。ASR受限句式包括“开始引导/暂停/继续/结束/重复”及路线“带我去/带我走…”。否定、动作不一致和歧义拒绝。按钮传 `source_kind=button`，仍需交互侧给真实来源、身份与确认，不能由构造文本冒充真人。
4. 本模块输出 `control.result`、`guidance.event`、`output.cancel` 和供大屏读取的 `guidance.status`。交互唯一播放器回 `playback.status`、`output.cancel.result`；事件按 `event_id`、取消按 `request_id` 分别关联。`queued/started/completed` 是不同事实；`started` 的 `device_write` 只证明写设备，不能称用户已听见。

播放器断连由可信主控适配层送 `guidance.output_connection` 的 `connected=false`：立刻撤销当前事件、清旧依据和输出实例，后续旧实例回执拒收。恢复需要新 `capabilities.result` 握手和新现场依据。主控实例变化或时钟变化同样清除旧依据；同实例重报能力不会重置已接收的序号。

路线启动通过 `control.intent.data.target_ref={"kind":"route","route_id":"...","name":"已核路线名"}`，另需由主控整合层送 `guidance.evidence` 内部封装，含 `space`、`route`、来源与时效。`route` 至少含 `schema`、`approved`、匹配的 `route_id`、`position_id`、`source_ref`、`text`、`valid_until_mono_ms`、`position_valid_until_mono_ms`。提示有效期取空间、位置与路线最短值。`guidance.evidence` 是模块内部封装，不是对交互新立的协议。当前白名单：测试空间 `synthetic-guidance-approval.v1`、测试路线 `synthetic-route-approval.v1` 仅 `--fixture` 接收；生产局部空间由可信 `scene.result` 适配为 `interaction.scene.result.v0.1`，生产路线保留 `main-route-approval.v1` 接口门槛，需主控实际路线生产者接入才可用。其他 schema 一律拒绝；不能以“非 v2”绕过行动许可。空间 `spatial-check-result.v2` 的 `movement_permission=false` 即使 `verdict=通过候选` 仍拒绝。测试事件保持 `test_fixture+synthetic` 标记。

主动暂停先撤销本轮当前及待播 `guidance.event`，本地模式立刻变为 `paused`。首次有效意图的 `control.result.operation_state=completed` 只确认任务模式已变；如有取消待办，另列 `output_cancel_pending=true`，`output_stop=unknown` 不声称设备已停。唯一输出连接可用时同时投递一次 information“已暂停。”；取消回执后来只更新停声状态，不重播该句。结束同样只投递一次“已结束。”。局部观察的继续在取消停声与队列清空可信确认后重新建源，只发一次“已继续，正在重新确认。”，不发旧前进许可；路线继续仍需新空间/位置/路线依据。重复、过期或错误意图和输出断线不伪造确认语音。`background_compute_exited` 独立保留，不等同停声。暂停后普通引导与危险语音静默；`vibration_desired=off` 只是主控期望，`vibration_actual=unknown` 直到外部硬件回执。停步探杖仍保持 active，不等同主动暂停。普通回答的 `output.cancel` 不改变行走模式和危险入口。

## 2026-11-10 导航短句交付与有界补发

同一任务、路线与短句构成一个交付记录。`guidance.status.navigation_delivery` 给出 `attempts`、`state`、`last_event_id`、最近提交/观测时刻和完成依据。`submitted`、`queued`、`started` 都不算完整播放；`started` 即使基于 `device_write`，也只证明开始向设备写入。默认 `single_segment_confirmed=false`：收到第0片 `completed` 仍记 `completion_unverified`，不自动补发，避免未知多片段造成重复播报。只有交互唯一播放器在自己的 `capabilities.result.data.guidance_single_segment=true` 明确保证每条引导事件恰好一个话语、一个片段时，第0片 `completed` 才记为“播放器报告完整”，仍不是用户确实听到的现场证明。该能力在事件发出时绑定，途中能力变更不能给旧事件追认完成。测试可在构造 `GuidanceControl` 时显式设 `single_segment_confirmed=True`；生产默认不会因测试配置打开。出现额外片段或话语时降为 `completion_unverified`。

旧事件到期立即撤销，绝不延长其原期限。仅对未完整播放的同文提示，在全部相关取消收到 `device_stopped=true` 且 `queue_cleared=true`、随后有新有效观测，并与上次提交至少间隔500ms时补发；每个任务/路线/短句最多初发1次加补发2次。500ms和2次只是软件开发调度参数，不是人耳理解、语速或设备延迟验收。未收到取消回执、回执未证实停声，或取消期限到后仍无确认，状态为 `cancel_unconfirmed`/`cancel_unconfirmed_timeout`，不会自动补发。三次后为 `undelivered_exhausted`，新帧、TTL失效或危险停步都不重置预算。已完整播放的同文稳定静默；明确风险/失效解除后，可在新依据及取消确认下开启一次新交付。用户明确“重复”和新任务单独重置该短句记录；暂停/结束清待补发，迟到回执不恢复旧任务。

原版失败与修复后的同一合成输入分别保存在 `results/delivery_retry_20261110/before_*`、`after_*`。旧版 SHA-256 `e0404052b8e0aef489280189ff4cba5273775a4c4ff0d0136d1aa8892d4d7019`：401取消确认后，500/600/700新有效同文没有导航事件。复现命令：

```powershell
py -3 delivery_replay.py --tag after
py -3 -m unittest -v test_delivery.py
```

`after_summary.json` 记录修复版代码/测试摘要和有界策略，`after_test_output.txt` 保留完整回归输出。本轮仅合成协议逻辑验证，没有真实播放器或听觉验收。

## 危险短句接入语义（2026-11-10 联调版）

公共入口仍是 `GuidanceControl.handle(...)` 和 `interaction.v0.1`。主控送新的有效风险观察时，危险事件按原优先级立即抢占普通导航；`guidance.status.danger_delivery` 是可选的只读交付状态，不代替 `guidance.event`、`output.cancel` 或 `playback.status`。同一任务中，显式风险观察的短句相同视为持续同一风险；每帧变化的 `state_id` 和 `source_ref` 不构成新风险。主控若需区分两个短句相同、实际来源不同的并发风险，需先确定稳定风险 ID 字段与语义，当前不自行猜测。

持续风险的短句若只入队或开始写设备，均未证明完整播放。上一危险事件到期或失败后，先发取消；只有本任务此前所有危险撤销已确认实际停声并清队列、出现真正更新且仍有效的同风险观察、距上次提交至少500ms，才有限补发。初发一次、补发最多两次。未协商 `guidance_refresh` 时新帧不延长旧事件；双方协商后，仅同源同 epoch 且更新的可信风险帧可用同 `event_id` 刷新原帧期限，刷新不算重播、不重置预算。取消无确认或完成情况不明时保持明确未交付/未确认状态，不叠加危险短句。不同危险的首发仍按紧急优先级抢占，补发则等待此前危险撤销确认。风险解除后再次出现，或出现不同危险，按新的风险处理。控制器因失联/过期自行发出的通用停步句是故障处理，`tick` 本身不作为同风险补发的新观测；仅因过期进入故障处理也不会清掉尚未明确解除的风险预算。暂停/结束或明确通路恢复才清理本轮风险记录。

`guidance_single_segment` 是交互能力握手中的可选扩展，默认 `false`；对端是否实际支持尚待核。只有播放器在事件发出时已明确单片段，且对应第0片反馈 `completed`，才记“播放器报告完整”；不等于用户听到，也不等于用户已停步。暂停/结束清除本轮危险待补发，迟到回执不得恢复它。测试仅使用合成协议事件，不发声、不震动。

新目录 `results/danger_retry_20261110/` 保存冻结的 `before_input.jsonl`、`before_output.jsonl`、`before_summary.json` 和修复版同输入的 `after_*`。旧版危险首发200、`started`210、到期取消500、停声清队列确认501、后续六帧新同风险观察仍0次补发。复现与测试：

```powershell
py -3 danger_replay.py --tag after
py -3 -m unittest -v test_danger.DangerDeliveryTest test_delivery.DeliveryTest test_control.ControlTest
```

`after_summary.json` 保存源码/合同摘要和独立测试数；`after_test_output.txt` 保存完整结果。当前软件回放不能作为实机发声或人已听见的证据。

危险解除切回普通导航时，统一等待本任务所有危险 `output.cancel.result` 确认停声与清队列，再等待观测时间晚于最后一次确认的新有效空间/路线依据；同文和变文提示都遵守这条门槛。取消回执本身不发导航。危险仍活动时，“重复提示”不会撤销危险并重播前进句。新的不同危险仍可直接抢占首发。上述边界由 `test_danger.DangerDeliveryTest` 的定向用例覆盖。

## 可复现证据

2026 年 12 月 2 日在开发机复查站定转头、挪椅和遮挡。运行 `review_blind_walk.py` 即可从存档重新生成[复查结果](results/blind_walk_review_20261202.json)。脚本在内存中调用主控接口，实拍、盒端回放与合成过渡各自保留来源。

- 真实 D 开发段侧拍 65.4–67.9 秒为原地转头。37 帧中 3 帧有位姿，原盒端回放输出在这个窗口没有发布行进方向，窗口内新增里程为零。同次行走对照 65 帧有 46 帧报向。侧拍约 14 秒的对时用于长片段核对，独立佩戴时的误报和撤回延迟待验。
- 真实固定机位两椅收窄实验中，首次可见椅轮移动后 2338.742 毫秒，程序产生「前方可见空隙变窄，先停一下」；从可见空隙进入原收窄阈值到这句提示产生为 137.034 毫秒。该次为静音采集，范围止于程序生成提示。
- 45 张真实遮挡 Z16 原帧逐帧通过当前中央近表面检查，45 帧均为未知、通行许可 0 帧。另用独立合成输入，在 `GuidanceControl.handle` 接收新事实的同次调用中，旧的「建议从右侧绕」先产生 `output.cancel`；若为重新定位再提交「请先停步，我还没确认你的位置」，若为可信迫近碰撞再提交紧急「停下」。单纯撤销通行依据时只发取消。设备取消回执、耳边停声/起声和佩戴者能否听懂仍需单独验证。

### Nuo 合同输出客户端（隔离候选，2026-11-14）

`nuo_client.py` 提供 `NuoClient(host, port, instance_id, clock_id, evidence_mode, on_receipt, guidance_refresh=False, on_local_status=None)`；先 `await connect()` 完成双向能力握手，再 `await publish(GuidanceControl.handle(...) 的输出列表)`，结束时 `await close()`。`on_receipt` 是异步回调，收到 Nuo 的能力回包、`playback.status`、严格关联的 `output.cancel.result` 和断线事件后交给主控控制器。`on_local_status` 仅报告客户端本地未发送事实，不是 Nuo 回执。生产连接必须在同一盒端单调时钟域；本地 loopback 测试仅用 `synthetic`，不连接当前 Nuo 服务。`host`、`port` 必须显式传入，不从旧配置猜测。

客户端按 Nuo 当前 4 字节大端长度＋UTF-8 JSON 分帧。`guidance.event` 保留控制器生成的事件 ID、序号和原 `valid_until_mono_ms`，发送前已过期就丢弃，同 ID 同内容只发一次。双方显式协商 `guidance_refresh=true` 后，当前同一风险段可发 `data.refresh=true` 的同 ID 新消息：`sequence` 与原帧期限严格递增，首次发出时间、短句、优先级、策略与状态身份不变；续期不重播，终态或旧期限已过不得复活。`output.cancel` 只接受已发事件的目标 ID。取消结果按对端实例、时钟、`request_id`、`reply_to` 匹配，Nuo 回包未含的 `target_event_id` 只从原请求补回。Nuo 当前 `basis=estimated` 不能确认实际停声，映射为未确认；`compute_ended` 单独映射为 `background_compute_exited`。不把软件连接、入队或估算当成实机发声/停声。

若首发在 `_send` 前已因原期限过期而明确跳过，NuoClient 记录原 `event_id/message_id`，经仅供本机主控的 `on_local_status` 报 `never_dispatched`。协调器再核客户端未发送账本、实例、时钟和证据模式，控制器只把该目标从取消待办中移除；这不是交互回执，也不写 `device_stopped=true` 或 `output_stop=confirmed`。实际已发事件、部分写入后失败以及未知连接状态仍须等真实取消回执，不能走此捷径。

局部“开始引导”在可信主控与唯一播放器握手完成后，即使尚无通行许可，也可进入既有 `active_local` 模式并标记 `observation_only=true`；此时不发前进句，等新鲜空间结果。局部暂停后，如有旧事件取消待办，须先可信确认停声与清队列，才可用“继续”进入新轮观察并重新检查现场；不用旧通行依据发前进句。保存路线的启动和继续仍要求原有空间、位置和路线批准。近地风险的同段 ID 来自已确认的源轮与首次可信帧；新帧才可刷新。风险变未知立即撤销当前输出，不把未知当作恢复通行。可信单片完整回执只锁定同一风险段的已交付记忆，不能让迟到旧回执污染新段；完成情况未知仍保守处理。隔离候选的连续原片和合同对照见 `../spatial_check/contract_candidate/README.md`。

fixture 合同联测需要明确 `test_fixture/synthetic` 主源能力握手和 `interaction/synthetic` 唯一输出握手，二者绑定时钟和实例。只有已验主源的 `scene.result` 与已绑定输出的原始回执进入控制器；未绑定输出的旧 `test_fixture` 单元测试路径保留。生产 `live` 身份和时钟规则不变。

已只读发现 Nuo 当前 `contract_cancel` 未读取合同 `target_event_id`，且合同服务的串行入站 worker 会等待整句紧急播报后才处理后续取消。相关双方联调和真正的超期停声仍待 Nuo 修正。可复现的软件夹具：

```powershell
cd E:/AI_Eyes/Main_Control/guidance_control
py -3 -m unittest -v test_nuo_client.py test_danger.py
```

`py -3 replay_suite.py` 一键生成 `results/replay_suite_20261109/input.jsonl`、`output.jsonl`、`summary.json`、`unittest_output.txt`。`summary.json` 保存本模块当前代码及输入文件的 SHA-256；空间模块可能并行变化，README 中摘要仅为本次快照，复核以该文件中运行时摘要为准。单独检查已有深度拒绝可运行：

该套件还用固定测试实例 `suite-main` 执行文件 CLI 回放，保存 `cli_verified_output.jsonl`。手工重放同一输入时也须保持实例 ID，否则取消请求的 `request_id` 与 `event_id` 不匹配：

```powershell
py -3 cli.py --fixture --instance-id suite-main --input results/replay_suite_20261109/input.jsonl --output results/replay_suite_20261109/manual_cli_output.jsonl
```

```powershell
py -3 replay_spatial.py ../../Big_idea/验证记录/20261109-D435i前方门深度/result.json | py -3 cli.py --fixture
```

已有 D435i 前方门深度记录是 60 帧原始采集摘要，尚无完整身体/相机标定与空间行动许可。上面只做历史拒绝回放，应出现 `SPACE_NOT_APPROVED` 且没有 `guidance.event`。回放脚本计算文件摘要并保留原始时间字段，合成控制请求显式标记 `test_fixture`；不会把原始深度读数改写成通行结论。测试中的正常成功、路线、暂停、取消、紧急打断均是 synthetic 逻辑测试。

来源版本与本轮摘要：合同版本 `interaction.v0.1`；空间来源 `spatial-check-result.v2`，其当前 `movement_permission=false`。D435i 原始深度结果 SHA-256 `62410348c7c02b1b9182c65c59f4d8d039b1ba1a15929594b51474caeb3afa11`。历史真人音频诊断 `replay_probe.json` SHA-256 `f3f4bc74741c847781a048564966ee518ffcdecb0cc7954bcb0a08c93d4264b4`，最终ASR含“so 以”“你错”，均非本引导控制正例，不据此宣称真人指令通过。合同、空间代码及本模块代码的逐次运行摘要在 `summary.json` 中。

## 集中待测

- 交互现有唯一播放器与实际 `guidance.event → output.cancel → playback.status/output.cancel.result` 接线；声音起点、取消停声、队列清空及震动停止需设备回执。当前静默适配不等于已播放。
- 真实主控连续空间行动许可、身体坐标变换与失效恢复；保存路线的位置/方向核验及路段回接。现有空间 v2 不授予行走许可。
- 真人最终ASR、否定/纠正/插话、佩戴行走、危险提示时延及断连恢复，需用户现场启动；盒端部署与持续运行也未验收。
