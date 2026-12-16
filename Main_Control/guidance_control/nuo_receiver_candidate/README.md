# Nuo 接收端隔离候选（2026-11-14）

这里只交付可审阅差异与静音测试，不是 Nuo 活动源码。盒端可导入的完整独立副本位于 `/home/mylin/Desktop/Eyes/control_stack/results/nuo_receiver_candidate`；`PYTHONPATH` 指向其 `src`。未写 `/home/mylin/Desktop/Nuo` 或运行服务。

| 文件 | Nuo 原件 SHA-256 | 隔离候选 SHA-256 |
| --- | --- | --- |
| `src/aieyes/interaction/engine.py` | `c9ea2279b9614387480fce859fa4a2f429afa10d523a420f52447d8f42d3e507` | `e4932ab3909931f6f3328f67eb0cd5b8fc0698d351f018070365568c127c22a3` |
| `src/aieyes/contract/server.py` | `6c1c1e0cf61ca72e9b26d56a2e144e6793a843dc59caa52872640db4d8d36a7a` | `4ac2849688b32272ac453810477da793872df14a37c0d029d5047b7910113b86` |
| `src/aieyes/audio/output.py` | `ab069356913c3e9707274e082264b745dfd1706b4da21cc16f4c5a8f1140e3cd` | `562810bf6f0dece21ebb5fda3ca56fe9d63d03e9fc112ad8534b75250feb3dc1` |

`engine.patch` 增加 TTS 后及每片播放前的主控原期限复核；过期报 `dropped_stale`，取消时按原事件 ID 报 `cancelled`；只按 `target_event_id` 撤销匹配的引导事件，普通会话取消不打断紧急句。同一生产者/时钟域的旧序号和同 ID 被去重。`server.patch` 让长播报后台执行，使同连接的取消请求可进入入站 worker；断线与停止时撤销后台事件任务。

原件哈希和候选哈希已分别在盒端核对。仓库内补丁在精确哈希的原件副本上 `git apply --check` 通过，应用后逐字节归一化哈希与上述候选一致。

最终补丁 SHA-256：`engine.patch=7fdcf6cd48d771334f8ff758c26f7e5eb06ade33f4fd3d22570937d5bb823456`；`server.patch=c1149530054d8ca76b0571af86dd3b8a20690e8fbf651223f81d8520a694cdb0`；`output.patch=18f3b6d22d90ab4eb7fc2a607860ad4a51b7449fa80e88593b58d13609c19c04`。

候选源码 AST 定向检查（在盒端独立副本根运行）：

```bash
cd /home/mylin/Desktop/Eyes/control_stack/results/nuo_receiver_candidate
/home/mylin/Desktop/Nuo/.venv/bin/python -B -m unittest -v test_candidate_ast.py
```

盒端独立副本的静音检查：

```bash
PYTHONPATH=/home/mylin/Desktop/Eyes/control_stack/results/nuo_receiver_candidate/src \
  /home/mylin/Desktop/Nuo/.venv/bin/python -B \
  /home/mylin/Desktop/Eyes/control_stack/results/nuo_receiver_candidate/test_safety_candidate.py
```

该检查通过超期丢弃、同 ID 一次、旧序号不播、普通及错目标取消不打断紧急句、慢旧事件不在新事件后起播、精确目标取消约 2.7ms。Nuo 原合同集成用例在候选副本上 `1 passed`。主控独立跨 TCP 复核结果位于 `../results/nuo_private_20261114/`：正常期限内 `queued→started`；750ms 慢合成只报 `dropped_stale`，无引导音起播；定向取消报 `queued→started→cancelled`。这些均使用静音输出，不是实际耳机停声或人耳结果。

## 同风险新帧刷新候选（2026-11-14 后续）

只有双方 `capabilities.result.data.capabilities.guidance_refresh=true` 且同一连接时钟核验通过，才接收 `guidance.event` 的刷新扩展。首次事件无 `refresh` 字段；后续新真实帧仍用相同 `event_id`，每条新 `message_id`、更高 `data.sequence`、新帧自身原 `valid_until_mono_ms`，并显式 `data.refresh=true`。首次 `issued_mono_ms/state_id/text/priority/interrupt_policy/supersedes_event_id` 不变。扩展字段仅在协商后发送，正式 v0.1 的原字段与消息名不改。没有见过首发的刷新不发声；取消、过期、完播或断连后不续期。刷新仅更新当前截止点，不重新合成或起播。

接收端为当前期限设置独立 watchdog；慢 TTS 后、每片写播放器前再次核对动态期限，片内到期主动停静音出口。连接代和事件记录对象共同约束计时器与播放任务；旧连接积压消息、旧计时器和旧关闭回调不能影响新连接同 ID。`server.patch` 的连接生命周期使用短锁，等待整段播放在锁外。主控客户端在发送前也核能力、首次身份、序号、终态与原500ms窗口。

候选对 `kind=guidance` 把整个事件文本合成为一个播放片，真实宣称 `capabilities.guidance_single_segment=true`。Nuo 的 `PiperTts.synth` 内部仍可把文本分句合成，但拼接后只返回一个完整 `TtsAudio.pcm`；engine 只调用一次 `sink.play`，`segment_index=0`。普通回答继续原来的逐段播放。主控客户端只把对端实际宣称的单段能力映射给 `GuidanceControl`。

引导事件所有 `playback.status` 使用稳定且唯一的 `utterance_id="guidance:" + event_id`，排队、起播、终态及刷新期间不变；`source_request_id` 与 `generation` 为 null，优先级和第0片索引保持原事件身份。盒端 `test_controller_receipt_candidate.py` 通过真实私有 TCP 将 Nuo 回执经 NuoClient 交给 `GuidanceControl.handle`：同一事件依次收到 `queued→started→completed`，控制器记 `danger_delivery.state=completed`、`completion_basis=single_segment_playback_completed`。此前只收集回执、不送控制器的测试不构成此项通过证据。

取消真实计算口径补丁：`_speech_worker` 把每次 `asyncio.to_thread(TTS)` 放入独立且 shield 的合成任务，取消外层播报时不把仍运行的合成线程当作已退出；后台任务真正返回才从 `_tts_jobs` 移除。`output.cancel.result.compute_ended` 在该任务仍运行时为 false，`reason_code=BACKGROUND_COMPUTE_UNCONFIRMED`，旧结果晚返回不进入播放。模型/场景等旧 flow 的线程生命周期仍缺正式退出回执；取消了可能包含这类计算的 flow 后保守保留未确认，不以 asyncio 外层 task.done 冒充真实后台退出。[私有慢TTS反例](test_tts_cancel_truth.py) 与[结果](results/tts_cancel_truth.json)显示：合成线程阻塞时回执为 false，放行后 `_tts_jobs=0`、该事件 `sink.play=0`；旧 scene 线程取消也进入未确认分支。

`output.patch` 在真实 `AudioSink` 增加按播放/取消递增的写入代次。取消后只有同一活动输出流的下一次 PortAudio callback 确实填完零块且无错误，`wait_write_silence(token, timeout<=0.25s)` 才回 true；新播放、再次取消、关闭、停流、异常或超时均不复用旧确认。engine 只在本次 token 获得该回执、对应播报任务退出且当前无新播放时回 `basis=device_write`、`device_stopped=true`。这只证明后续设备回调写入已静音，不证明耳机缓冲已播完或人耳即时停声。Fake/Null 没有该能力，返回 `estimated`、`device_stopped=false`；没有活动输出流也不伪确认。[定向测试](test_write_silence.py) 与[结果](results/write_silence.json)用真实 AudioSink 类和手控假 PortAudio 回调验证取消后零块、错代、新句、异常、停流、关闭、超时，以及 engine 的真实回执门；无设备调用。Nuo 原音频单测9项通过。原 Nuo 合同集成测试曾要求 FakeSink `device_stopped=true`，与本轮更严格口径冲突；只在私有测试副本将该断言改为 false/estimated 后通过，Nuo 原测试文件未改。物理声学停声仍待现场。

双流回调补丁：每次开流把唯一 token 绑定在回调闭包上，旧流回调只清其旧缓冲，不推进新流 PCM 游标、不签发新取消回执。`stop/close` 在锁内先吊销旧 token、摘流，再等待底层停止；底层异常也不恢复旧身份。engine 在异步等待零块完成后，构造回执前同步复核同一 token，防另一句已短暂写出并自然结束却被 `is_playing=false` 掩盖。[独立双流竞争复现](../../spatial_check/results/ground_alert_candidate_20261114/independent_review/refresh_review/write_ack_races.py) 两项通过：旧流零块不确认新流；新句写出1个非零样本后，旧 token 失效，最终仍报 `estimated/device_stopped=false`。

盒端独立 `test_refresh_candidate.py` 使用私有 Nuo ContractLink/Engine、假 TTS 与静音播放器：约150ms间隔持续刷新，2.3秒单句仅起播一次并完播；终态刷新被丢弃；停止新证据后在首次提交约350ms取消正在播放的第二段。另把 `max_segment_chars` 设为6，含多个标点的引导整句仍只播放第0片，普通回答同文本分成5片。`test_candidate_ast.py` 的4项最小依赖检查和 Nuo 原合同集成用例通过。独立连接竞态复核涵盖旧连接已关闭但回调未完成、旧队列跨代和旧关闭回调错序三项。主控仍需以已存真实帧采样间隔及原期限做最终跨 TCP 差异验收；本候选不代表耳机或现场通过。
