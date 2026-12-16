# Orin NX 既有文件回放部署准备

状态：本地包逐文件核 SHA-256 后已部署到隔离的 `control_stack`；2026-11-10 新加坡时间完成一次 Orin NX 单核、低优先级 CPU 文件回放。它只读取 20261109_165408 同一批 112 对 RGB/Z16 和已存开发路线，未启相机、GPU、模型、麦克风或播放器。电脑结果用于来源冻结校验，不以跨平台位姿数值逐位相同作为通过标准，也不是独立复走。

## 本次盒端实跑与拉回证据

- [逐帧结果](results/orin_20261109T172028Z_d83511/orin_replay_result.json)、[盒端摘要](results/orin_20261109T172028Z_d83511/orin_replay_summary.json)、[主控核验](results/orin_20261109T172028Z_d83511/validation.json)与同目录 `preflight.stdout/stderr`、`run.stdout/stderr` 均已拉回。盒端原结果仍保留于 `/home/mylin/Desktop/Eyes/control_stack/results/orin_replay_20261109T172028Z_d83511_*.json`，不以本地副本替代盒端原件。
- 盒端解包后、回放后各核 234 项哈希。ZIP SHA-256 `f18435c80aa84aadf3433565cecd74dd94212d6f69f00ee970ac4b71b5356eb6`；固定配置 SHA-256 `04f75211f5b03d5aea7741864195a5930c34861d8773458a5e28bbe3676c2ffa`。原批 session `20261109_165408:c7308477db3b28a6` 与全部112帧原帧号、采集时间/时间域、标定版本及源码/数据/路线哈希均与冻结电脑记录一致。
- 单核运行设置：`nice -n 10`、`taskset -c 7`、BLAS/OpenMP相关线程变量均为1；`XDG_CACHE_HOME`、`PYTHONPYCACHEPREFIX`、`TMPDIR` 指向模块 `.cache`。回放有 95 帧 `tracking`（含非恒等且有匹配质量的位姿）、14 帧 `lost`、3 帧初始化；36 条路线查询中34条带定位质量、2条丢失。路线可行动0、引导事件0，EOF 位姿/路线/空间状态撤销。当前盒端与电脑计数相同只是本轮观察，不作为平台必须逐位相同的验收门槛。
- 预检及回放 stderr 均为空；回放后 `.cache` 有186项、约6.0 MiB，均在 `control_stack`。盒端仅出现该模块的 `app/data/results/artifacts/logs/.cache` 与 `peizhi/control_stack/replay_paths.json`；系统 Python 和 `cv2/numpy/PIL` 仍从 `/usr` 读取，未安装依赖或改感知环境。未见残留回放/采集进程。上述“未改原目录”由实际写入命令与目标目录核对支持，未做全盘前后快照。
- 本轮只证明已保存真实输入在 Orin 上的文件回放、位姿/路线计算、缺项拒绝与撤销。实时多模块并行、盒端相机取流、现场人体/身体方向、独立复走、真实声振、耗电与佩戴继续待验；单核用时不用于性能放行。深度绕行正例仍暂停。

## 包与目录

- 包：[control_stack_replay_20261109.zip](bundles/control_stack_replay_20261109.zip)；校验值见[压缩包 SHA-256](bundles/control_stack_replay_20261109.zip.sha256)，逐文件清单见[bundle_manifest.json](bundles/bundle_manifest.json)，本地构建统计见[build_result.json](bundles/build_result.json)。源代码及数据清单共234项：8个必需 Python 源文件、`capture.json`、开发路线包、112张 RGB PNG 和112张原始 Z16 PNG。未包含 DB3、COLMAP、高斯模型、旧实验结果或感知环境。
- 目标工作模块：`/home/mylin/Desktop/Eyes/control_stack/`。代码在 `app/Main_Control/{integration,sensor_input,route_navigation,guidance_control,spatial_check}/`；原始记录在 `data/captures/20261109_165408/`；路线在 `data/routes/development_route.json`；新结果在 `results/`；安装包保留于 `artifacts/`，缓存归 `.cache/`。不移动或覆盖现有感知、相机、空间模块目录。
- 固定生效配置：[replay_paths.json](bundles/replay_paths.json)已放 `/home/mylin/Downloads/peizhi/control_stack/replay_paths.json`。包内代码不以 Windows 盘符定位：`replay_real.py` 从自身 `app/Main_Control/integration/` 反推 `app/` 导入四个模块，原采集目录与路线包由该配置映射。
- `capture.json` 与路线包未发现 Windows 绝对路径。移动批目录名仍为 `20261109_165408`，原 manifest 字节不变；将原 manifest 经 stdin 只读送入盒端 Python3.12.3，按 `sensor_input` 同一 JSON 指纹算法计算得到 `c7308477db3b28a6`，与电脑的 sensor session `20261109_165408:c7308477db3b28a6` 一致。路线的 `record_session_id=replay-1` 是当时录包身份，不强行改成新回放 session。路线参考帧为 f00072–f00075，查询仍为同批稍后帧，不能称独立复走。

## 依赖和兼容审计

Python 至少3.10；运行时用 NumPy、OpenCV `cv2` 和 Pillow，`guidance_control` 仅需标准库。`sensor_input` 的 `pyrealsense2` 只在实时入口内部导入，本次 `SceneCaptureReplay` 不需要 SDK。没有 GPU/Torch/感知权重依赖。盒端只读核到 Python3.12.3、NumPy1.26.4、cv2 4.6.0、Pillow10.2.0，并检查本链所需 `ORB_create`、`BFMatcher`、`solvePnPRansac`、`solvePnPRefineLM`、`projectPoints`、`erode`、`imread` 均存在；不要求重新安装系统 OpenCV。当前只是导入/API 静态检查，不是盒端回放通过。

本地压缩包通过 `verify_orin_bundle.py --archive ... --check-deps` 的234项文件哈希及依赖检查。盒端同一脚本以 `--root` 在回放前后复核解包内容；任一源文件、原帧、manifest 或路线包与清单不符就停止，不尝试以新路径伪装新采集。回放入口核原 session 与逐文件哈希，并记录盒端实际依赖版本和结果；不把电脑的95/14、34/36计数当跨平台硬阈值。

## 本轮执行命令与再次运行边界

主控授权后先重新核共享进程和目标同名文件不存在，再执行下列步骤。它们是本轮执行的可复现形式；再次部署时须先核现有文件和哈希，不能直接用 `scp` 覆盖或用 `unzip -n` 混合版本。

```powershell
# Windows 仓库根目录：先建本模块与固定配置目录，再复制三个本地交付文件。
ssh -o BatchMode=yes ai-eyes "mkdir -p /home/mylin/Desktop/Eyes/control_stack/artifacts /home/mylin/Desktop/Eyes/control_stack/results /home/mylin/Desktop/Eyes/control_stack/.cache/pycache /home/mylin/Desktop/Eyes/control_stack/.cache/tmp /home/mylin/Downloads/peizhi/control_stack"
scp Main_Control/integration/bundles/control_stack_replay_20261109.zip ai-eyes:/home/mylin/Desktop/Eyes/control_stack/artifacts/
scp Main_Control/integration/bundles/control_stack_replay_20261109.zip.sha256 ai-eyes:/home/mylin/Desktop/Eyes/control_stack/artifacts/
scp Main_Control/integration/bundles/replay_paths.json ai-eyes:/home/mylin/Downloads/peizhi/control_stack/replay_paths.json
```

```bash
# Orin：确认目录与设备占用后，均只写 control_stack 与 peizhi/control_stack。
cd /home/mylin/Desktop/Eyes/control_stack/artifacts
sha256sum -c control_stack_replay_20261109.zip.sha256
unzip -t control_stack_replay_20261109.zip
unzip -n control_stack_replay_20261109.zip -d /home/mylin/Desktop/Eyes/control_stack
export XDG_CACHE_HOME=/home/mylin/Desktop/Eyes/control_stack/.cache
export PYTHONPYCACHEPREFIX=/home/mylin/Desktop/Eyes/control_stack/.cache/pycache
export TMPDIR=/home/mylin/Desktop/Eyes/control_stack/.cache/tmp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 10 taskset -c 7 python3 /home/mylin/Desktop/Eyes/control_stack/app/Main_Control/integration/verify_orin_bundle.py --root /home/mylin/Desktop/Eyes/control_stack --check-deps
nice -n 10 taskset -c 7 python3 /home/mylin/Desktop/Eyes/control_stack/app/Main_Control/integration/run_orin_replay.py --config /home/mylin/Downloads/peizhi/control_stack/replay_paths.json
```

当前同版包已安装并完成一次回放；上方传包/解包命令不可原样再执行。以后新版本先核目标同名文件和哈希，`unzip -n` 只作防覆盖，不能靠跳过文件混合版本。`run_orin_replay.py` 将新结果与摘要原子写到 `results/orin_replay_<UTC>_<随机后缀>_*.json`；按摘要中的 `source_sha256`、原 session、失效/EOF 和非行动路线状态复核。文件回放通过后，实时相机、现场人体、身体方向、播放器与佩戴供电仍分别待验；该旧112帧批次没有可核的深度绕行正例，新版合成小包见下节。

## 2026-11-10 合成首交空间七帧小包（盒端文件回放已通过）

- 本节是新版本的本地准备，旧112帧 `control_stack` 包及其盒端结果不覆盖。用户已恢复空间闭边界窄修复；当前冻结 `engine.py` SHA-256 为 `eac5b67e8402f7e34dee02e826bf4ba866356aca97611573398ec8c3d476ea47`。电脑端从7张原始合成 Z16 实际运行 `SpatialEngine.update`，对[权威完整格集合](../../Main_Control/spatial_check/results/closed-boundary-20261110/round3-audit/oracle_cells_and_sources.json)逐格核来源、期限和闭边，再调用 Guidance fixture；[最终七帧结果](results/spatial_closed_boundary_http_final_20261110/result.json)、[严格核验](results/spatial_closed_boundary_http_final_20261110/validation.json)、[隔离HTTP回执](results/spatial_closed_boundary_http_final_20261110/http_receipt.json)及[HTTP核验](results/spatial_closed_boundary_http_final_20261110/http_validation.json)分别保留软件与展示证据。夹具不提供生产行动许可，也不是用户实测人体或实际声振。

- 本轮已部署的[小包](bundles/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.zip) 80,042 字节，SHA-256 `6d0757b2df2e32b988e00d2603bd0c513c4b42944f37d5659fdf231dd7814ca4`；[19项清单](bundles/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a_manifest.json)、[构建回执](bundles/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a_build.json)、[固定配置](bundles/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.json)。19项为10个必需源码、原事件清单、独立冻结完整格 oracle、7张 Z16 PNG。未含DB3、模型、GPU环境、旧112帧数据或旧结果。旧[71,743字节准备版](bundles/spatial_closed_boundary_20261110_eac5b67e.zip)及其 manifest/build 回执保留为历史，SHA-256 `4156c50e…`，没有上传，不用于本轮盒端验证。
- 打包版本碰撞的实际记录：先前同名 `e0862d87` 的 4dfb68… 准备 ZIP 在本地重建时被覆盖，旧字节未找到，只保留当时构建输出与摘要，不能再复现为原ZIP；现在该[同名旧准备路径](bundles/spatial_closed_boundary_20261110_eac5b67e_e0862d87.zip)实际 SHA-256 为 `3ae941415bbb375c37fd80d76abe29482995484104e424d6f37260ef45adf97e`，同样未上传且不用于本轮。原因是旧release短ID没有覆盖全部成员。当前 `d1f85a52482a` 版本由全部19项成员路径与哈希计算，builder 对同名 ZIP、配置、sidecar、manifest 和回执使用不覆盖创建，版本混用会拒绝。旧112帧包、原Z16和既有PC/Orin结果没有因此改动。
- 目标独立版本目录：`/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/`，包内 `app/Main_Control/...`、`app/AI_Visualization/...`、`data/spatial_fixture/`、`results/` 和 `.cache/`。固定配置原件已放 `/home/mylin/Downloads/peizhi/control_stack/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.json`。旧 `control_stack/app/data/results`、感知、空间和相机现役目录未被本次命令改写。
- 运行时需要 Python≥3.10、NumPy、Pillow；`GuidanceControl` 和其他包装层只需标准库，不需 `cv2`、pyrealsense2、Torch或GPU。电脑验证 Python3.11.9/NumPy2.4.6/Pillow12.3.0；本次盒端实际文件回放以系统 Python3.12.3/NumPy1.26.4/Pillow10.2.0 成功结束。
- 本轮主控授权窗口后即时核目标 release、ZIP、配置及解包 app/data 均不存在、父目录非链接且无相关进程；远端 ZIP/配置 SHA 与本地一致，`unzip -t`、前后19项解包哈希通过。使用 `nice -n 10`、`taskset -c 7`、单线程环境变量，缓存落新 release `.cache`（回放后约6.5MiB）。一次 CPU 文件回放 exit 0、stdout/summary 指向 `results/spatial_fixture_20261110T090552Z_ff6b30/`，preflight/run stderr 均为空，回放后无残留相关进程。没有启设备或GPU。

[盒端逐帧结果](results/orin_spatial_20261110T090552Z_ff6b30/result.json)、[盒端原验证](results/orin_spatial_20261110T090552Z_ff6b30/validation.json)、[盒端摘要](results/orin_spatial_20261110T090552Z_ff6b30/summary.json)和[本地拉回核验](results/orin_spatial_20261110T090552Z_ff6b30/local_audit.json)保留独立证据。远端原结果SHA `0d96c550…18b824`、原验证 `dcb460c3…640ec`、摘要 `3c2a89ab…c4a0c` 与拉回副本一致；来源代码/7PNG/oracle hash、原SDK/主机时钟、每格来源及动作截止与PC同版相同，动作 `advance→observe→detour_left→observe→observe→detour_left→detour_left`，312/387格、取消6、生产许可false。它是合成文件在现役盒端CPU的真实执行，不是现场通行或声振验收。

本轮已执行的核心命令形式（同版文件已在远端，不能再次直接覆盖上传）：

```text
python3 /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/app/Main_Control/integration/verify_orin_spatial_bundle.py --root /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a --check-deps
XDG_CACHE_HOME=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/.cache PYTHONPYCACHEPREFIX=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/.cache/pycache TMPDIR=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/.cache/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 10 taskset -c 7 python3 /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a/app/Main_Control/integration/run_orin_spatial_fixture.py --config /home/mylin/Downloads/peizhi/control_stack/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_d1f85a52482a.json
```

## 2026-11-10 新版统一入口盒端文件复验

本段只验当前 `IntegrationRuntime` 的合成七帧 Z16→`SpatialEngine.update`→严格来源校验→fixture 引导，以及成人合成 f1/f7 各一次独立正常空间调用。原112帧、82帧、模型和现场设备均未重跑。空间 `engine.py` 为 `eac5b67e…`、`check.py` 为最终 `a982b78d…`；完整代码与原图哈希见[新包清单](bundles/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48_manifest.json)及[电脑严格验证](results/spatial_runtime_z16_crossplatform_20261110/validation.json)。旧 d1、302e release 与结果保持原样。

第一次 `302e630e1f0d` 版本在 Orin 预检24项哈希通过后只执行一次，首帧报 `ValueError: 合成FramePacket与原Z16/时间/来源不一致`，stdout和results为空；[失败摘要、原stderr及前后预检](results/orin_runtime_20261110111450Z_failed/failure.json)已拉回。只读定位为 Pillow 10.2.0 把同一原 f1 Z16 PNG 读成 `I/int32`，旧主控验证门要求 `uint16`；空间模块已有规则接受 `I/I;16` 并先查0..65535再转型。主控只在自身 `_source_depth_matches` 按这一规则窄修，仍核原路径、原图像素、Packet `uint16`、形状、来源/时间。负数、超过65535、8位、彩色、非PNG、改像素、错Packet类型与错路径均拒绝。[定向测试](test_source_depth.py)3项通过；[电脑同源七帧复验](results/spatial_runtime_z16_crossplatform_20261110/validation.json)通过。该错误为一次平台读图兼容修复，不能把失败包改称成功。

新包 [c466 ZIP](bundles/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48.zip) SHA-256 `33c805e1f8c36915fe2ca61c87f8cee9ecddadcf38e70361607ecbfd314a7c95`，24项内容定版本；[固定配置](bundles/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48.json) SHA-256 `f4e7dc6eddf405419df27bb0434e8c71a495df4077630f3279a506298d7cf0b4`。独立目标为 `/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/` 与 `/home/mylin/Downloads/peizhi/control_stack/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48.json`。上传前核精确目标不存在且父目录非链接、无相关采集/模型/文件回放进程；ZIP/配置SHA、ZIP结构/24项、解包后和运行后24项均通过。系统 Python3.12.3、NumPy1.26.4、Pillow10.2.0、cv2 4.6.0 原有可用，未安装或修改感知环境。

这一次新版运行 `exit 0`、stderr空，进程退出后未见相关残留；`nice -n 10 taskset -c 7` 和四个单线程环境变量，缓存只指向本release `.cache`。[盒端摘要](results/orin_runtime_20261110T112334Z_82eeba/summary.json)、[逐帧结果](results/orin_runtime_20261110T112334Z_82eeba/result.json)、[严格验证](results/orin_runtime_20261110T112334Z_82eeba/validation.json)、[拉回核验](results/orin_runtime_20261110T112334Z_82eeba/local_audit.json)与同目录原日志保存。远端原结果仍在此release的 `results/spatial_fixture_20261110T112334Z_82eeba/`；拉回的12个结果文件与远端逐项SHA一致。原来源、SDK域与时间、评估与期限、全部24项代码/7PNG/oracle与新电脑版一致。七帧动作为 `advance→observe→detour_left→observe→observe→detour_left→detour_left`，路径312/387格，取消6，暂停/恢复/结束边界通过，生产许可始终false。成人合成独立 f1/f7 `SpatialEngine.update` 耗时分别478.333/1053.043毫秒，f7无历史格为未知；不能据此认定实时达标。

本次实际命令形式如下；现有release/配置不可直接覆盖重传或再次作为新验收运行：

```text
python3 /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/app/Main_Control/integration/verify_orin_spatial_bundle.py --root /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48 --check-deps
XDG_CACHE_HOME=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/.cache PYTHONPYCACHEPREFIX=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/.cache/pycache TMPDIR=/home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/.cache/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 10 taskset -c 7 python3 /home/mylin/Desktop/Eyes/control_stack/releases/spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48/app/Main_Control/integration/run_orin_spatial_fixture.py --config /home/mylin/Downloads/peizhi/control_stack/spatial_fixture_paths_spatial_closed_boundary_20261110_eac5b67e_c4661dc6fe48.json
```

该结果是合成原图、固定合成姿态/人体/任务和夹具回执的目标设备 CPU 文件执行，不是实测身体通行、真实声振、相机实时采集、整机吞吐或佩戴放行。
