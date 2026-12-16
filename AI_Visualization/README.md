# 引入微光 · AI眼镜运行可视化

可运行的大屏应用，接收设备、计算盒或 App 上报的真实画面、任务和运行结果。默认不生成模拟数据。

## 打开

双击本目录的 **启动大屏.cmd**，然后访问 **http://127.0.0.1:4317**。

已经安装依赖并构建。首次迁移到其他电脑时需要 Node.js 22.12+；启动脚本会通过 `npm ci` 按锁定版本安装依赖并构建。依赖安装需要网络，构建后的大屏及本地接入不依赖互联网。关闭浏览器不会停止服务，使用 **停止大屏.cmd** 停止。

## 文件夹

| 目录 | 内容 |
| --- | --- |
| `View_Code` | React + TypeScript 前端、Node 接入服务、协议、Python 接入器、自动检查 |
| `素材` | 离线 App 的真实 Logo 与来源说明 |
| `方案讨论` | 当前实现方案、接入协议、使用指南、验证记录与实际页面截图 |

## 当前可以使用什么

- 四个主页面：出行导航、视觉问答、日常陪伴、远程协助；导航页可打开固定机位空间结果和深度记录回看。
- 上传 JPEG / PNG 画面；按唯一帧 ID 显示目标框、盲道多边形和识别标签。
- 展示路线几何、位置、阶段、偏离/寻找/绕障/到达状态；没有伪造地图底图。
- 展示分段对话、语音生成和眼镜/App 播放回执。
- 展示远程协助的匹配、接通、共享与音频状态，附 SOS / 联系人 / 上报回执。
- 独立显示眼镜、计算盒与 App 心跳，以及电池、温度、模型、运行位置、耗时等实际上报值。
- 自动重连、过期标记、错帧禁用标注、旧会话/旧任务/乱序数据拒绝、共享撤回。
- 公开展示/本地查看、全屏、跟随设备任务、识别标注开关、脱敏诊断导出。

这是大屏显示与接入软件。路线规划、盲道/障碍识别、语音模型、实际设备播放、志愿者匹配/通话、120/110及政务平台接口由业务端实现；本次没有把它们假装做成已经接通。

## 最短真实接入路径

1. 使用本机 USB 摄像头验证真实画面：见 `方案讨论/03-启动与接入操作.md`。
2. 计算盒按 `方案讨论/02-数据接入协议-v1.md` 建立会话，发送心跳、任务与图片。
3. 将真正运行的导航/识别/问答结果转换为协议事件，显示端无需重新编写业务页面。
4. 只有播放端真的开始/完成播放时，才上传 `playback` 回执。

核心字段的可执行定义在 `View_Code/shared/protocol.ts`。大屏不会自动识别尚未采购的眼镜 SDK；硬件适配器仍需根据实际接口实现。

已有两帧盒端深度记录也可直接打开[离线回看页](方案讨论/验证样本/两帧真实深度回看.html)，无需启动服务。该记录不含通道净宽或人体通行结论。空间结果 JSON 在导航页的“固定机位空间检查结果”入口导入，永久按记录回看显示。

## 开发命令

```powershell
Set-Location 'E:\AI_Eyes\AI_Visualization\View_Code'
npm run check        # 自动检查及正式构建
npm start            # 前台启动服务，Ctrl+C 停止
```

前后端开发分别使用 `npm run dev` 与 `npm run dev:ui`。Vite 开发页面为 `http://127.0.0.1:5173`，代理到 4317；先停止已有生产服务，避免重复占用 4317。

默认仅监听本机，未开放防火墙或公网。接入令牌保存在 `View_Code/.local/ingest-token`，不在网页中显示。详细范围与待验证内容见验证记录。

## 最小完整系统接收与回放入口（开发中）

现有服务继续接收 `POST /api/session`、`POST /api/frames`、`POST /api/events`，展示读 `GET /api/stream` 和 `GET /api/snapshot`。Python 生产者可调用 `View_Code/adapters/dashboard_client.py` 的 `DashboardClient`；模块字段投影函数在 `View_Code/adapters/integration_projection.py`。先建立唯一 session（`mode=live/replay/test`），再发 task，再发同 sourceId 的 RGB frame 和 perception；空间、人体、位姿、导航、提示按各自来源发送。浏览器只读，不控制设备。默认 4317 是现场服务；软件回放与自动测试必须用隔离随机端口，不向 4317 注入测试数据。

最低绑定字段：所有事件带 `version=1/sessionId/sourceId/seq/at`（UTC 带时区），任务带 `taskId/status`；frame 带唯一 `frameId/taskId/width/height/mimeType/dataBase64/displayAllowed=true`；perception 带同源 `frameId` 和 `sourceRemainingMs≤300`，完整 `object-observations.v1` 投影还带原 run/frame/PTS、来源 SHA-256、原像素轮廓和类别/追踪状态。pose 带 `sourceFrameId/referenceEpoch/tracking/transform/sourceRemainingMs≤700`；空间摘要带 `sourceFrameId/evidenceMode/verdict/reason`、宽度/人体来源/范围、`sourceRemainingMs≤500`；导航引用当前有效 `referenceEpoch`。人体 `body-profile/1` 仅将已有 `spatialInput` 的尺寸、状态和缺项展示，模板不是实测档案。引导状态逐条保留 `eventId`、取消请求 `requestId`，播放回执还需 `utteranceId/segmentIndex/occurredMonotonicMs/producerRole/evidenceMode`；取消请求与设备确认分开。

时钟合同：默认本机 UTC 对齐。适配器在来源单调时钟截止前计算剩余有效毫秒，`at` 记录发送时 UTC；服务端以 `at + sourceRemainingMs` 为截止并扣除传输耗时，未来发送时间、过期、错源/错帧/错会话和同帧续期均拒绝。感知逻辑截止为来源最多 300 毫秒；浏览器 50 毫秒刷新仅是界面检查频率，实际撤标调度与跨设备时钟对齐尚待实测。重放按历史帧间隔推进并重新生成本次发送 UTC，不把历史采集 PTS 当 UTC；重复读取、暂停、SSE 重连不续期。回放有效只表示回放时钟内有效，不能当作现场当前许可。

可直接查看[感知真实帧205历史检查](方案讨论/验证样本/感知真实帧205历史检查.html)与[两帧真实深度记录](方案讨论/验证样本/两帧真实深度回看.html)；两者来自不同现场，不拼成同一空间判断。详细增量字段、适配边界和失败处理见[接入协议](方案讨论/02-数据接入协议-v1.md)。

可直接调用的隔离回放模板（不读取或写入 4317）：

```powershell
Set-Location 'E:\AI_Eyes\AI_Visualization\View_Code'
npm run replay:saved             # 随机端口；真实感知帧＋分来源深度/位姿状态，Ctrl+C 停止
npm run replay:moving -- --receipt-dir=pc_$(Get-Date -Format yyyyMMddHHmmssfff)
                                  # 随机端口；112帧真实RGB-D按原时间间隔回放
npm run replay:saved -- --once   # 接收并检查300ms撤销，写模块验证样本后自动关端口
npm run replay:moving -- --once --receipt-dir=pc_$(Get-Date -Format yyyyMMddHHmmssfff)
                                  # 回放至EOF并写新收件目录后自动关端口
npm run replay:moving -- --once --input=Main_Control/integration/results/moving_replay_with_route.json --receipt-dir=pc_$(Get-Date -Format yyyyMMddHHmmssfff)
                                  # 同批保存路线查询；路线包版本不符时撤下几何
```

上述脚本给出了完整 session→task→frame→pose/spatial-unknown 的实际发包代码；如要接正式主控，在自己明确授权的服务地址使用 `DashboardClient.local(...)`，按脚本的字段与适配函数发送。令牌只从本机 `.local` 读取，不写入代码、记录或网页。

当前同版路线回放已在隔离 HTTP 快照中收到112帧、36条路线查询及4个路线点；首条相机投影位置属于约0.0938米的手持开发轨迹，身体路线未核验。旧版路线包哈希不一致的拒绝证据与新正向证据均保存在[本轮验证记录](方案讨论/06-最小系统真实状态大屏验证-20261109.md)。

Orin NX 已存 CPU 回放从本地同源镜像读取 RGB，保留原 Linux 来源路径。选择每次唯一的回执目录；已有目录或文件会拒绝覆盖：

```powershell
Set-Location 'E:\AI_Eyes\AI_Visualization\View_Code'
$nxReceipt = "orin_nx_cpu_$(Get-Date -Format yyyyMMddHHmmssfff)"
npm run replay:moving -- --input=Main_Control/integration/results/orin_20261109T172028Z_d83511/orin_replay_result.json --source=orin-nx-cpu --receipt-dir=$nxReceipt --once
```

脚本先核 Orin result/summary/validation、bundle 清单、112 张本地 RGB 与当前路线包的哈希及原帧时间，再启动随机端口；缺来源标识或回执目录时直接拒绝。已完成的 NX 回执见[本轮验证记录](方案讨论/06-最小系统真实状态大屏验证-20261109.md)。

当前 4317 大屏进程自 2026-11-07 持续运行；`start.ps1` 检测到它健康时会直接复用，不会重载本轮新版 `server/store/protocol`。需要让正式 4317 使用新版时，由用户先运行“停止大屏.cmd”，再运行“启动大屏.cmd”。本轮只完成构建和隔离端口验证，未替用户重启 4317。

2026-11-10 已完成一次 Orin NX 已存 CPU 结果的隔离接收：[独立 NX 回执](方案讨论/验证样本/orin_nx_cpu_20261110_d83511/隔离服务112帧路线接收.json)记录 112 帧、36 条路线查询、同版几何、EOF 撤销，以及原 Linux 来源和 CPU 回放证据。回放模式页头现在实际显示 task.title，公开模式全程可见“Orin NX：已存记录的CPU回放；约9厘米手持开发轨迹；不可行动”。这仍是已有记录的盒端 CPU 文件回放，不是现场实时能力。

### 固定已验路线包的稳定回放

工作树 `Main_Control/route_navigation/evidence/development_route.json` 可能被并行开发覆盖。需要稳定复现 PC 或 Orin NX 既有结果时，显式选用[从已核 ZIP 提取的冻结路线](方案讨论/验证样本/冻结路线配套-1fc194b6/来源说明.md)：

```powershell
Set-Location 'E:\AI_Eyes\AI_Visualization\View_Code'
$route = 'AI_Visualization/方案讨论/验证样本/冻结路线配套-1fc194b6/development_route.json'
$pcReceipt = "pc_frozen_$(Get-Date -Format yyyyMMddHHmmssfff)"
npm run replay:moving -- --input=Main_Control/integration/results/moving_replay_with_route.json --route-package=$route --receipt-dir=$pcReceipt --once
$nxReceipt = "orin_frozen_$(Get-Date -Format yyyyMMddHHmmssfff)"
npm run replay:moving -- --input=Main_Control/integration/results/orin_20261109T172028Z_d83511/orin_replay_result.json --source=orin-nx-cpu --route-package=$route --receipt-dir=$nxReceipt --once
```

显式路线文件 SHA-256 与输入结果声明不符时，隔离服务启动前即拒绝；未指定该参数时继续使用工作树路线，若哈希不符则撤下几何并标明原因。回执和预检均记所选路线绝对路径、来源方式与 SHA-256。本轮实际只对 NX 源帧 f00076 做了单帧 HTTP 接收，未再次回放112帧；命令中的完整回放供后续复现。未来实时生产事件若要随结果携带路线几何及其版本，需另行制定同源合同，本轮不实现。

开发绕行候选：`View_Code/adapters/integration_projection.py` 的 `spatial_development_from_v2(...)` 可把上游已生成的 `spatial-development-decision.v1` 投到现有 `spatial` 事件；先向同一显示任务发送与原空间源 session/帧/epoch 对应的有效 pose。页面只呈现上游方向与任务地面 `[x,z]` 米制路径，合成结果标开发测试且不可行动。稀疏未知、过期、暂停及新帧会撤旧路径。调用参数、录制候选边界与时钟约定见[接入协议](方案讨论/02-数据接入协议-v1.md)，针对性结果见[本轮验证记录](方案讨论/06-最小系统真实状态大屏验证-20261109.md)。

### 保存的七帧固定空间回看

启动大屏后访问现有固定机位空间检查页 `http://127.0.0.1:4317/spatial-check.html`，点击“查看保存的七帧”，可用上一帧、下一帧或下拉选择逐帧对照；页面也能导入主控交付的 `Main_Control/integration/results/spatial_closed_boundary_final_20261110/history_v2.jsonl` 或 `history_v2.json`，保留旧单帧 v1/v2 导入。要完全不启服务，直接在本机打开[七帧独立离线回看页](素材/records/spatial-seven-review.html)；服务页另有“下载七帧离线回看页”链接。原始 JSONL 没有修改，离线页只内嵌同原件 gzip 压缩副本。

七帧全部标“合成历史记录”，仅显示保存时的计算结论与原单调时钟，不用浏览器当前时间续期。原深度坐标网格与任务地面路径分开：f1直行、f2观察、f3左绕、f4/f5未知、f6/f7左绕；候选路径在任务地面 x正镜头左、z正前的米制等比小图中显示。未知/原评估时路径到期会撤下旧方向和折线，所有帧 `movement_permission=false`。本轮页面逻辑与可读性仍以[验证记录](方案讨论/06-最小系统真实状态大屏验证-20261109.md)的自动检查为准；浏览器视觉没有通过。


2026-11-11 小展示修正：固定机位空间页在同帧结论卡增加 v2 `stage_label`（阶段）和 `reference_ruler.clearance_m`（卷尺实测净宽，单位米；数值 0 如实显示，缺项显示“未测”），与双侧可见表面点间距、已观测连续空隙下界并列；受阻/未知的纵深起点也在卡片上方可见。旧 v1/v2 缺字段仍可导入。当前可直接打开的[七帧离线页](素材/records/spatial-seven-review.html)已同步重建；该七帧原件的阶段/卷尺字段为空，页面如实标“未提供/未测”，不代表现场量测完成。

## 校园 · 路线与场景

主大屏顶部的“校园 · 路线与场景”进入 `http://127.0.0.1:4317/campus.html`。首次打开默认显示“室内移动采集 · 20261109-165408”的已有高斯预览；选择“已存开发路线”可查看真实路线包导出的4个相机轨迹点。路线仅约0.0938米、未实地复走、不可作为行走指令；场景预览来自该批112帧真实RGB-D的离线高斯回放，地点只确认是柜子、木板与摆件所在室内采集区，楼栋/楼层未核。场景栏显示已存彩色112帧、深度112帧、同批位姿112项及2份高斯PLY，四类资料卡均可打开同批详情；原RGB、Z16和PLY由固定索引ID的本机只读接口按需读取。原始文件继续留在 Main_Control 与 Scene_Capture，网页目录仅存路线四点索引、元数据和小幅预览缓存。

资料来源与SHA写在[校园索引源](方案讨论/校园路线场景索引源-v1.json)。新增地点或采集资料：先核实模块文件及其来源，在该JSON增加地点和路线/场景条目及SHA，然后在 `AI_Visualization/View_Code` 运行 `py adapters/build_campus_index.py` 与 `npm run build`。脚本仅允许读取 Main_Control/route_navigation、Main_Control/integration/results 和 Scene_Capture/captures 下的指定文件，核哈希、来源批次与帧号；新条目生成后才能在页面出现。浏览器“加入本机收藏”仅持久化已核资料ID和当前选择，刷新后可从“本机收藏”定位，不复制原始文件或开放任意本机路径。

需要先由用户运行“启动大屏.cmd”；若4317已有旧服务，先运行“停止大屏.cmd”再启动，以便新的JPEG静态响应类型生效。已在 Edge 中核对默认高斯预览、路线切换和刷新后的收藏恢复。[桌面实测截图](方案讨论/实际页面截图/07-校园资料-桌面.png) · [390像素窄屏截图](方案讨论/实际页面截图/07-校园资料-窄屏.png)

校园页现沿用大屏本身的浅色顶栏、紧凑标题、白色面板与蓝色状态；桌面以真实场景大预览为主，地点、资料和收藏放从属面板，小屏提供地点/资料快捷选择后直接看到预览。长批次与SHA只在“批次、版本与来源核对”中展开。收藏可加入或移除；预览图加载失败时可就地重试。这里的改动不改变路线与采集来源，也不把开发相机轨迹称为可行走路线。



### 校园资料四项详情与专用启动

双击[启动校园路线与场景.cmd](启动校园路线与场景.cmd)会复用大屏启动脚本并直接打开实际PORT对应的 `/campus.html`。若该端口已有不支持校园详情的旧后端，入口只提示先由用户手动停止、再启动；不会自动替用户重启现场服务。普通“启动大屏.cmd”后也可从主屏顶部进入校园页。

同一采集批次下，四个资料卡都可点击并关闭：彩色图像选择112张实拍原帧；深度记录选择同帧的Z16可视图，显示米制色标、缺测比例、整帧有效表面中位数，并可下载该帧原始Z16 PNG；相机位姿沿同一帧选择显示tracking/lost/initializing、epoch及有依据时的局部相机位置；高斯模型列出两份实际 `epoch-1.ply`、`epoch-3.ply` 的顶点数和大小，可下载后用本机查看器打开。彩色/深度/位姿切换或关闭详情再打开会保留本批次当前帧；模型按epoch独立，不和该帧错配。Esc或关闭按钮返回资料卡，图像失败有局部重试。高斯双图仍是已存渲染预览，本页不提供交互三维查看器。

原RGB、Z16和PLY不复制到dist；Node只接受生成索引中登记的场景ID、帧ID和模型名，通过受限只读GET从模块原目录取文件并核SHA，不开放任意本机路径。生成器另保存112张半尺寸深度可视图和逐帧轻量索引，原始Z16尺度按采集清单读取。新增批次依旧先写核实来源的索引源并运行 `py adapters/build_campus_index.py`、`npm run build`；有完整RGB-D/位姿来源的批次可生成同类详情。

四项资料实际可点与深度帧效果见[深度详情截图](方案讨论/实际页面截图/08-校园资料-深度详情.png)。专用启动入口沿用现有端口设置 `PORT`，无需手填4317；若端口上仍是旧版后端，会要求用户先手动停止再启动，不自动重启现场服务。

## 教室引导实验入口（实机与存档）

历史记录（2026-11-12）：当时盒端发布为 `classroom_heartbeat_io_fb213d239130`，实机帧携带同帧测量端点、初始/当前间隔和停步原因。[软件联调记录](方案讨论/验证记录/教室实时判断依据/软件联调.md)。该次现场放箱完整播报由用户确认，移箱恢复音启动后被深度判断撤销，未通过完整恢复播报。[当次实机记录](../Main_Control/spatial_check/results/live_acceptance_20261112_init_fixed/acceptance.json)。当前发布和软件/真人验收边界统一见[本轮交付](../Main_Control/integration/results/classroom_guidance_10h_20261115/验收结果.md)，不能沿用旧发布号启动。

双击 `AI_Visualization/启动教室引导.cmd`，直接打开 `http://127.0.0.1:4321/classroom.html`；旧“启动教室两椅.cmd”保留兼容。教室使用独立进程记录和日志，其他大屏默认4317。页面默认待机并选“实机观察”，只有明确按“开始”才请求本轮盒端运行；也可主动切换“已录回放”。暂停、继续、结束和本轮场地确认都是请求，实际执行以盒端回执为准。旧画面可标历史，过期、暂停或断线时不保留当前候选线或文字。回放明确标注已录素材，不计新实拍、真人行走或声振验收。端口已有旧后端时，启动脚本只复用或提示；主控在确认服务空闲后代办本次版本切换。

本机接口：`GET /api/classroom` 返回 `session/mode/phase/processActive/reportedState/requestedAction/message/clockStatus/frame/current/deadlineMonoMs/serverMonoAtSend`。`frame` 的两张640×480 JPEG可作历史观察；`current=false`时服务已将 `candidate=null/text=''`。有同源有效帧且ping时钟映射可信时，`deadlineMonoMs` 是盒端 `validUntilNs` 扣保守单调时钟偏移后的本机最早截止。浏览器记录GET发起时 `performance.now()`，用 `serverMonoAtSend` 将截止再保守映射，按同帧最早期限和两张JPEG共同解码完成才在深度原像素画候选线；未匹配pong、超期、后台切回或新帧未解码都不沿用旧线。此为图像空隙候选，不是整段身体通路许可。

`POST /api/classroom/control` 接受 `{ "action": "start", "mode": "live" | "replay" }`，之后可按当前状态发送 `{ "action": "pause" | "resume" | "stop" }`。仅在本轮实机观察运行或初始化期间，场务可发送 `{ "action": "confirm_scene" }` 确认已准备的单椅受控区域；开始、回放或配置模板本身不等于现场确认，也不补齐未测人体参数。请求须来自本机loopback、Host为当前端口的localhost/127.0.0.1、Origin与Host同源；浏览器无接入凭证。示例（仅在本轮已获用户明确启动授权时使用）：

```powershell
$base = 'http://127.0.0.1:4321'
Invoke-RestMethod "$base/api/classroom/control" -Method POST -ContentType 'application/json' -Headers @{ Origin=$base } -Body '{"action":"start","mode":"replay"}'
Invoke-RestMethod "$base/api/classroom"
```

Node桥仅以 `shell:false` 调用固定SSH别名 `ai-eyes`、已核Python环境及代码中冻结的发布路径：实机为 `run_live_contract.py`，存档为原 `classroom_runner.py --mode replay`。mode只有两种枚举，浏览器不能传入脚本路径。stdout按有界NDJSON解析，stdin发送控制与ping，2秒一次ping且首ping立即发送。每轮仅一个子进程，结束/关闭时先发stop并关stdin，短等待后只清理本轮SSH。日志在 `View_Code/.local/classroom/`，只记控制、状态和有界异常，不落原图/凭证。盒端发布路径及联调边界见本轮交付；本地mock通过不等于已做实机现场验收。


## 比赛展示 · 阶段一独立入口（2026-11-17）

双击 AI_Visualization/启动比赛展示.cmd 打开比赛页，默认使用本机4322。重复启动复用兼容服务，端口被占用时自动选可用本机端口并打印实际地址。比赛入口单独保存PID和日志。页面默认“历史回放”，选中真实佩戴记录 f3439；可手选 f3435补充观察、f3439“停！”完成回执、f3580起播后取消。彩色投影点只在f3439来自存档审核，开关可看原图；bbox只在深度原像素图显示，障碍类别缺失则写“类别未提供”。右下高斯图/短片来自独立的11月9日采集，明确不是这轮佩戴的同步画面。

“观察当前系统”只读 GET /api/classroom，不发送start/pause/resume/stop。返回双JPEG必须同session/sourceEpoch/seq并一起完成解码；画面有效期按服务给出的盒端validUntilNs保守映射，再用浏览器GET请求发起时刻扣完整HTTP传输年龄；同帧多次读取取最早截止。断连、源失效、页面后台切回、错帧或尚未解码时撤当前标注和文字；若保留旧画面，标为历史。回放来源中的当前系统标“系统历史回放”。音频按session/epoch/sourceSeq绑定：当前帧有效时可显示本帧回执；画面更新或过期后，保留“最近提示·源帧”和其真实终态；缺源序号或错会话/epoch标关联待确认。本页不推断椅子类别、不发行动或播放指令。

页面只复制三张已核RGB/深度可视图、一张审核彩色投影层和独立高斯图/短片到 AI_Visualization/素材/competition；生成入口 View_Code/adapters/build_competition_assets.py 会核原佩戴RGB/Z16、11月9日高斯和原音频事件来源SHA，不搬整个原始目录。详情与短数字口径沿用比赛展示原型的来源清单。该页只是阶段一展示侧的第1步；提前提醒、可靠物体类别和下一阶段接近/短记忆/绕行仍待主链独立证据与用户后续确认。

比赛页停止命令为 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File AI_Visualization/start.ps1 -Competition -Stop`。2026-11-17已验证旧服务占用4317时比赛页在4322成功启动，重复启动复用同一进程。
