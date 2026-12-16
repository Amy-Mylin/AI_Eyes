# 感知工程入口与历史复现

唯一当前执行方案：[自训轻量感知模型训练与方案想法](docs/自训轻量感知模型训练与方案想法.md)。任务、类别、当前事实及准入均从该入口读取；本README只保留工程导航与历史命令。

## 当前入口（2026-11-09）

- 当前训练与感知方案第8节记录了短视频集中复核。指定目标采样命中70/71，下一步优先接通物体关联、主控读取时效和结束失效。[当前训练与感知方案](docs/自训轻量感知模型训练与方案想法.md) · [回放结果](results/obstacle_event_replay_v1/验收结果.md)
- [十三类定义](docs/十三类标签扩展草案-v0.3.md)：ID及边界；不是旧十类映射。
- [覆盖修订运行门槛](configs/annotation_coverage_revision_v2/status.json)继续约束旧训练与通用评测。已有三帧专项的范围和实际结果见[对照结论](results/yoloe_object_frontend_v1/comparison/集中结论.md)。
- [感知内存接口](docs/感知内存接口使用说明.md)：既有E10文件回放技术协议；扩13类/实例需版本化，不能只换权重。
- [完整历史记录](docs/自训轻量感知模型训练与方案想法-历史记录截至20261107.md)：原10.1～10.64及各旧实验事实。

公开权重、历史拟合、文件回放和技术valid不等于识别质量或行走通过。旧CM5已退出当前测试路线；PC/旧板结果不外推NX。真实设备测试仍由用户逐轮启动。

## 历史工程与复现（不是当前任务或执行授权）

下面整块保留旧公开Cityscapes部署、旧十类E10和旧CM5实验的复现方式。
其中“当前”“本轮”“推荐”“最新”等词均属于对应旧记录时点，不覆盖上面的当前方案与门槛；十类接口、纸箱0及旧板安排不得带入新任务。
这些命令保留供追溯，不表示本次要重跑；训练/推理/实机动作仍需符合当前任务与许可。

<details>
<summary>展开2026-10-31～11-03起的历史工程记录与原复现命令</summary>

# 历史公开基线工程说明（2026-10-31起）

本工程使用公开Cityscapes预训练语义分割权重，比较YOLO26n-sem与PIDNet-S。结果来自真实图片与视频；本轮不是自训完成，不含Qwen或其他问景、对话、语音模型。分割颜色不能解释为距离、可通行区域或行走指令。

## 既有研发基线／文件回放：e10-dev（历史）

同一E权重的[NCNN候选检查](results/e10_ncnn_precheck_v1/结果.md)已完成PC及CM5两图数值核对，板端6份类别图差0像素；本次FP32 NCNN完整文件流程中位375.07ms，之前ORT四线程301.33ms，未观察到收益，不采用为默认后端，也不追加参数扫描。不同运行时段与有限样本范围见结果说明。原CPU/CUDA入口继续按各自已测范围使用。

同进程下游现在可以直接读取最新原图mask，无需从诊断PNG还原：[感知内存接口说明](docs/感知内存接口使用说明.md)。`LatestPerception.read()`每次重查时效，停止/失败/完成后不返回可用mask；当前仍是十类技术输出，不提供空间通行结论。

```powershell
.venv/Scripts/python.exe app/read_perception_feed_v1.py --out results/manual_feed_01 --duration-seconds 2
```

固定文件演示入口可直接使用：

```powershell
.\run_demo.ps1 -Scene corridor -Show
.\run_demo.ps1 -Scene classroom -Show
```

`run_demo.ps1`固定采用已检查的E/FP32/960、CUDA连续恢复和抽样诊断，回放前用文件首帧预热一次；不打开摄像头。默认8秒，`-Show`显示现有窗口，`-Record`保存处理帧；可用`-DurationSeconds`调整，结果自动写入全新目录。`startup_status.json`记录打开文件、加载、预热、回放就绪、完成或失败；“回放就绪”不表示识别质量或空间判断通过。Python导入之前的等待不包含在状态文件的内部计时中，脚本已先输出准备提示。录制仍是处理帧预览，不等同原始逐帧时序。

生命周期修复后，正常EOF/请求时段结束为`completed`，Q/Esc或Ctrl+C为`stopped`，两者退出码为0；实际启动、解码、推理、显示/编码或清理失败为`error`，Python及`run_demo.ps1`返回非零（通常1，启动器保留Python的实际错误码）。启动器会分别提示“正常完成”或“由用户停止”，不会把错误当成结束成功。可用`$LASTEXITCODE`及本次`startup_status.json`/`summary.json`判断原因。

停止或失败时先撤销`replay_ready/output_available`，禁止继续提交排队的有效帧；`terminal_event.json`记录本run的终止原因和资源清理结果，历史mask/最后一条valid不能当成当前可用结果。运行中失败还会在统一结果JSONL末尾追加无mask的`error`记录。每次必须新输出目录，已有目录拒绝而不覆盖旧状态。线程及清理共用约5秒关闭预算；原生release若卡住，记`cleanup_complete=false`并非零退出，由本进程退出回收其句柄，不杀其他进程。磁盘不可写/强制杀进程等仍可能无法完整写终止文件，此时以非零退出和stderr为准。

[生命周期检查一页结果](results/perception_lifecycle_v1/index.html)使用明确标注的假帧/假模型故障注入，验证结束、停止、错误码、即时失效和有界清理；没有新增真实模型前向或重跑已有2秒启动烟测，不能当作感知质量/性能成绩。`perception_result.v1`原有valid/stale/error和深度/距离/通行不可用语义不变。

本次主控已直接运行走廊2秒无显示/无录制烟测：1次预热后处理55帧、0错误/0过期；预热约2.02秒、模型加载约0.69秒分别记录，不算作回放提速；这不是完整GUI、性能或质量验收。检查见[启动状态检查](results/startup_ready_v1/checks.json)。原`run.ps1`和0预热历史测量入口继续可用。

11月3日的[有界时延优化结果](results/perception_latency_v1/index.html)采用**抽样诊断＋通过8图门槛的CUDA连续恢复**。本机两段文件回放完成时未过期结果约20.49/21.11次每秒，但无预热首结果反而慢到1.58/1.21秒，均隐藏过期叠图；C14与OpenCV有1像素真实差异。只通过本轮工程速度初筛，不代表质量、安全或CM5通过。

```powershell
.\run.ps1 video "data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_170324.mp4" --profile e10-dev --model yolo --precision fp32 --backend torch --mode realtime --start-seconds 35 --duration-seconds 8 --record --diagnostics sampled --postprocess cuda --warmup-frames 0 --out results/manual_e10_latency_01
```

本轮两段优化回放已各跑一次，不需重复。`--diagnostics sampled`仅保存首个成功结果及此后每秒最多一份诊断mask；采样时钟是run内完成时钟，每帧仍计算原图mask并供显示。未采样JSON标`storage=memory_only,diagnostics_collected=false`，路径/SHA/类别集为null，不复用旧证据。`--diagnostics full --postprocess opencv`保留原参考完整存档；不指定新选项仍为原full/OpenCV。CUDA选项要求本轮`selection.json`已通过，单独的model_ms因搬运边界不同不能直接当网络提速，须看组合/完整耗时。`--warmup-frames`本阶段只允许0/1。

随后独立完成[E单profile CPU包与CM5局部探针](results/e10_cm5_probe_v1/index.html)：仅960×544、C05/C17两图，主控在EYES/aarch64复用既有ORT环境做6次前向，raw容差通过、mask差0像素。当前完整CPU流程约327～343ms/次，未达10Hz/200ms；进程峰RSS约286.5MiB、资源守卫未触发，不能因此断言4GB内存不足。背景llama-server与其他进程保持，非隔离、非相机/深度/联合或热稳态测试，两工作日窗口没有启动。本次已结束，不重复探针或追加线程/分辨率筛选；小包在`results/e10_cm5_probe_v1/offline_bundle`。

[候选总入口与两段烟测](results/perception_candidate_v1/index.html)集中列出E十类文件回放、四张十三类已审新语义和CM5准备状态。E是n架构、ADE初始化的十类开发末轮，质量尚未验收；5仍是“静态实体”，8仍是“植被物体”，不能据此声称椅子/纸箱/树木命名已通过。下面的旧默认仍保留，**不加`--profile e10-dev`不会切到E**。

```powershell
.\run.ps1 image "data/campus_annotation_batch2_v1/working_images/C05.png" --profile e10-dev --model yolo --precision fp32 --out results/manual_e10_image_01
.\run.ps1 video "data/xiamen_capture_incoming/phone_originals_20261101/VID_20261101_170324.mp4" --profile e10-dev --model yolo --backend torch --precision fp32 --mode realtime --start-seconds 35 --duration-seconds 8 --record --out results/manual_e10_corridor_01
```

本阶段上述C05和V002/V009两段已经实际运行，不必重复；复现时输出目录必须全新。`e10-dev`仅接受本地文件、Torch/CUDA FP32、长边960；显式非yolo模型、其他后端/精度/尺寸会拒绝，不静默回退，不自动开摄像头。文件时段按decoder媒体PTS处理；若异常则源时间为null，不拿`index/fps`冒充曝光时刻。最新帧队列会丢弃旧输入，300ms仅为接收/呈现后的回放展示过期阈值，过期隐藏叠图。

统一结果是[perception_result.v1](configs/perception_candidate_v1/result_schema.json)，标签版本另列`pilot-v0.2`。每帧mask在原图坐标内，接收/完成用run内单调纳秒时钟；`valid`只表示技术输出有效，`quality_accepted=false`，深度/距离/通行均不可用。保存预览是固定名义fps编码的已处理帧，可能加速，须看原媒体PTS和处理记录；它不是实时相机或完整原时序复现。

2026-11-02阶段记录（仅当时状态，非当前总数）：十三类四图的新语义已获用户明确批准，完整训练准入仍false、纸箱正例仍0：[集中复核页](results/semantic13_annotation_pilot_v1/review.html)。CM5已完成上述独立文件局部探针；实际采集/深度/联合负载仍缺、整机窗口未开启：[准备说明](docs/CM5候选评估准备清单.md)。

## 十类专用模型历史记录（仅历史复现）

原公开8＋2/8步调试链路保留为历史。校园请使用[统一审核入口](results/campus_annotation_review_v1/review.html)：46候选已有20份标注，当前18已获用户单人批准、C08/C09两份观察用途仍待审，另26未精标且原件保留。新批准仅限C05/C06/C07/C10–C20的当前标签，不是模型质量或训练放行。

随后经独立合同与技术放行，已完成[有限开发小试A/B](results/development_pilot_v1/review/开发小试实际结果.md)：校园18＋公开8训练，原X01/X14为seen开发留出2，finaltest0；A 2轮52步后工程验收通过，B从官方原权重重新初始化20轮520步。B末轮/所选best为epoch20，seen2 mIoU31.20%，但道路误分地面80.72%、台阶误分地面45.67%，**尚不能作为可用行走感知模型**。没有训练后新导出/部署或默认替换，旧19类/旧8步/r2包保持。正式训练、独立泛化与整机验收未完成，static5不能证明区分并命名椅子纸箱。长期方案维护入口为[自训轻量感知模型训练与方案想法](docs/自训轻量感知模型训练与方案想法.md)。

下列命令只审计或计算指标；`loss`只对合成logits求梯度，不训练模型。`--out`须每次使用新文件名，避免覆盖历史证据。正式准入返回2表示预期拒绝，不是程序崩溃。

```powershell
.venv/Scripts/python.exe app/training_checks_v1.py gate --purpose smoke_debug --out results/manual_smoke_gate_01.json
.venv/Scripts/python.exe app/training_checks_v1.py gate --purpose formal_train --out results/manual_formal_gate_01.json
.venv/Scripts/python.exe app/training_checks_v1.py loss --out results/manual_loss_contract_01.json
.venv/Scripts/python.exe app/semantic10_metrics_v1.py --self-test
.venv/Scripts/python.exe app/semantic10_metrics_v1.py
```

`app/semantic10_smoke_v1.py`是已执行的一次性训练入口，有独占锁，**不要删除锁直接重复训练**。历史run已绑定数据/权重/配置，但当时没有完整捕获自有gate/helper源码快照；当前源码hash不能回填为当时版本，未为补证据重训。无更新探针、分组恢复及启动对照已留结果，不在常规复现中重复跑模型或基准。

实际8步权重的最新离线CPU交付是[协议修订r2报告](results/semantic10_debug_export_v1/十类CPU协议修订r2报告.md)及[CPU离线包r2](results/semantic10_debug_export_v1/semantic10_debug_only_cpu_bundle_r2.zip)。r1文件保留为首版历史；最新路径和SHA见`results/semantic10_debug_export_v1/current_revision.json`。r2只运行两图CPU通路，无Torch导入，数值容差通过但两图各有1像素类别差；CM5本次SSH一次超时，未上传或运行。纯CPU复现使用新输出目录：

```powershell
.venv/Scripts/python.exe results/semantic10_debug_export_v1/offline_bundle_r2/semantic10_cpu_v1.py --config results/semantic10_debug_export_v1/offline_bundle_r2/config.json --output results/manual_semantic10_cpu_r2_01
```

## 启动

在PowerShell中进入本目录，使用工程自己的Python，无需激活环境：

```powershell
cd E:\AI_Eyes\Moxing\perception_lab
.\run.ps1 image "你的图片路径.png"
```

默认两个模型顺序处理，保存原始类别PNG、叠加图、对照图及测量JSON。单模型示例：

```powershell
.\run.ps1 image "你的图片路径.jpg" --model yolo --size 960 --precision fp16
.\run.ps1 image "你的16比9图片.jpg" --model yolo --backend ort --size 960 --precision fp16
.\run.ps1 video "你的视频路径.mp4" --mode realtime --show --out results\manual_video_01
.\run.ps1 video "你的16比9视频.mp4" --backend ort --mode realtime --show --out results\ort_video_01
.\run.ps1 compare
```

视频按原帧率呈现，只保留最新帧；超过300ms的结果隐藏。按Q或Esc退出显示。`--out`必须是尚不存在的目录，防止覆盖证据。`compare`从保存的同帧结果生成`results/对照.html`，本地打开即可，无需外网、服务或登录。

历史公开部署基线的验收状态与当时推荐见[验收报告](results/验收报告.md)为准；安装、下载、失败及测试原始记录在`results/evidence`。实验仍在运行时报告会明确标识未完成项。

当时筛选的公开基线导出候选是YOLO26n-sem / 960 / FP16 / ONNX Runtime CUDA，固定张量`1×3×544×960`。它适用于本次16:9输入；其他画幅保持完整视场时请切到PyTorch，程序会明确拒绝不匹配的静态输入。PyTorch FP32始终保留为数值参照。首次启动含模型加载与预热，不能用暖机后的耗时代替启动时间。

## 可复现测量

```powershell
.\run.ps1 evaluate --model yolo --size 960 --precision fp32 --split dev --out results\repeat_yolo_01
.\run.ps1 evaluate --model pidnet --size 1280 --precision fp16 --split dev --out results\repeat_pidnet_01
```

测量输出目录唯一。同一配置再次运行请提供新的`--out`目录；不要把旧结果覆盖成新结果。`app/evaluate.py`使用本地`data/manifest.json`，单模型、批量1、12次预热、3次重复；模型计时正确同步CUDA。基准管线从已解码帧交给程序起计，读盘解码单列，显示与编码另外计时。

环境为本目录`.venv`，PyTorch固定2.9.1+cu128、torchvision固定0.24.1+cu128、ultralytics固定8.4.194。完整实际依赖在`requirements-lock.txt`。安装脚本只操作工程环境；PyTorch官方文件须先下载到`.cache/wheels`并通过固定SHA256验证。普通`python`可能指向Windows商店入口，请使用`.venv\Scripts\python.exe`。

若重建环境，使用`py -3.11 -m venv .venv`后运行`install.ps1`。已保留PyTorch官方wheel，脚本验证其SHA256，再按完整锁定清单安装，torchvision固定使用CUDA 12.8官方wheel。网络准备仅用于首次依赖/数据取得，推理入口关闭自动下载。不要在已有测试进程运行时重装环境。

ONNX固定1.19.1、ONNX Runtime GPU固定1.23.2，使用当前工程PyTorch携带的CUDA/cuDNN DLL，不额外安装整套CUDA Toolkit。导出命令为`.venv\Scripts\python.exe app\export_onnx.py --model yolo --size 960 --precision fp16`。导出保留原始logits，没有提前argmax；实际CUDA节点分配及数值一致性在`results/export_validation.json`。

## 数据与指标

SANPO-Real数据来自Google Research官方公共存储v0，遵循CC BY 4.0。原始PNG保留，元数据与逐文件来源、存储generation/MD5及本地SHA256可追溯。4个官方训练场次用作开发（74张），3个官方测试场次保留用于最终检查（60张），共134张官方人工标注；一个短场次只有14张人工标签，其他场次各20张。同场连续短片不跨集合。筛选配置只使用开发集。最初含机器传播标注的均匀样本保留作下载证据，不参与正式模型质量比较。

掩码的RGB第一通道是语义类别，后两通道是实例ID。主mIoU只比较13个共有类别，详见`app/metrics.py`及配置映射；路缘、台阶、普通障碍等不偷并为地面。边界F1为共有有效区域内类别边界的微平均、原图3像素欧氏容差；ignore周围3像素不参与匹配。候选地面为模型sidewalk，标注对照sidewalk、paved trail、other walkable surface；道路不视作候选地面。未知不是空旷。对象大小分层报告连通组件像素召回率，不能当成物体检测准确率。

Cityscapes权重缺少室内专用类别；室内探索即使能输出颜色，也不能充当室内准确性证据。视频时间来自标称帧率构造的PTS，时效从程序呈现帧开始，不是相机真实曝光年龄。输出MP4若有丢帧，其帧数与原帧率不能用于宣称感知帧率，应读取JSON的新结果/秒和丢帧统计。

## 依赖与来源

- [Ultralytics semantic任务](https://docs.ultralytics.com/tasks/semantic)：代码/权重AGPL-3.0；本地版本、权重名称与实际语义头均须核对。
- [PIDNet作者源码](https://github.com/XuJiacong/PIDNet)：MIT；本工程保留原始第三方文件及许可证。作者Drive入口不可访问时，使用[Qualcomm原模型加载器](https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/pidnet/model.py)引用的公开原始Cityscapes权重，严格检查推理参数完整加载。
- [SANPO官方数据说明及CC BY 4.0许可](https://github.com/google-research-datasets/sanpo_dataset)：Waghmare等，WACV 2025。数据按需下载，没有拉取深度、右相机或合成集。
- [ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)：只有筛选出价值配置后验证这一条导出路线，保留logits与相同原图后处理。

常规推理入口不自动打开摄像头或麦克风、不改变整机网络或防火墙、不改其他项目、不触发训练。已完成原8步调试及有限开发A/B/C/D/E；当前E仍只是开发候选，不自动追加训练或替换默认。应用内离线守卫的能力边界见验收报告。


</details>
