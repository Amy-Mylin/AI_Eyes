# D435i 实时输入到唯一输出：隔离接缝候选

日期：2026-11-14。候选仅供测试，放在盒端 `/home/mylin/Desktop/Eyes/spatial_check/releases/live_contract_candidate_20261114/`。它复制自已冻结的 `unified_guidance_999164ef91a9`，仅新增 `live_rgbd_adapter.py` 和定向假设备测试；原冻结发布、`producer.py`、`run_saved_rgbd_to_nuo.py`、receiver、活动 live UI 均未改动。盒端 32 个文件与[隔离清单](../../bundles/live_contract_candidate_20261114_manifest.json)一致。新增源码 SHA-256 为 `967f689d22a291d0ccc24ce50c5154c01469ba2bab56a6e1dc4515a1b925cd2f`，测试文件为 `eaa8b45388aa99dc241d98ec53810e3111a5ec0c1ac9c45af2a327914dd4e881`。

`ContractCaptureSession` 沿用现有 `Session.open_live` 和 `Session.next_live`：D435i 固定设备号/彩深流参数、最新组选择、长停顿残留组丢弃、重复 SDK 深度帧拒绝、原始 PNG/JPEG 与时间域/帧号保存均不另写一套。接缝只覆盖候选进程内的观察记录输出，不接管当前教室页面，也不构造 `ClassroomAudio`。冻结 `CandidateObstacleRuntime` 通过 `RuntimeView` 保持原取帧器所需的 `view_state`、`observe` 和 `close` 接口；风险经唯一 `ObstacleContractPlayer → CandidateCoordinator → GuidanceControl → NuoClient` 输出。

`LiveCandidateAdapter.step()` 把原 `next_live` 放到工作线程，独立事件循环持续执行 `pump/tick`，使回执、撤销和到期不等几何计算完成。启动先完成唯一输出握手并排空握手回执，确认 `guidance_refresh`，随后只有控制器接受的 `start_guidance` 意图才打开采集；暂停意图被接受后关闭旧 source 和相机，继续先重建 BoxMonitor/采集，再由 `resume_local_observation` 建新 epoch/source/runtime。结束后关闭来源，结束句只有在控制器保存了该事件的 `completed` 播放终态且 `terminal_confirmed=true` 才标 `verified=true`，超时或其他终态保留未确认。

验证：电脑端 `test_live_rgbd_adapter.py` 4 项通过；与现有 `test_nuo_loopback.py`、`test_producer.py` 合跑 31 项通过。盒端隔离包相同 4 项通过；无 `--start` 入口只返回“就绪；未连接相机或输出”。假 SDK 测到原取帧函数保存 `000001.png`、`000001.jpg` 和深度/彩色 SDK 帧号及时间域；假唯一输出测到采集线程执行期间异步泵继续运行、暂停旧来源关闭、继续 epoch=2、结束可信完成回执。全部为软件与假设备验证，没有打开 D435i、蓝牙或真实声卡。

未完成的接线：本模块是可注入的候选类，还没有绑定已认证的 live UI 用户意图和正式 `NuoClient` 实例，因此命令行 `--start` 明确拒绝直接开机。主控整合时传入实际控制意图与唯一输出连接后，才能调用 `start/step/pause/resume/end`；须另核真实控制心跳、退出时停声回执、输出断线和真实运行频率。当前结果不计实机通过，也不把假 end 回执当作 Nuo 实际播完。
