# 教室重建比较与路线采集

## 2026-11-14 已存完整RGB-D连续重建

本轮电脑离线重建把原21段的108张关键帧关联到一个坐标，2,175组输入有2,173个机位，两次前端轨迹重现。可自由旋转查看照片贴图、融合表面、点云及简化占据布局。每视角平均绝对深度差的中位仍约14.5厘米，非完整教室、精确尺寸或盒端实时快扫通过。直接双击[打开连续三维结果.cmd](打开连续三维结果.cmd)；新记录按[连续重建使用说明](连续重建使用说明.md)处理。[结果与证据](evidence/connected_scan_20261114/验证结果.md)

## 2026-11-10 同一三态内核接入现场入口（设备尚未实测）

`live_update.py` 现在以 `SurfaceV1` 作为固定参考的唯一运行内核。设备和历史文件只在取帧适配上不同，共用 `SceneCore.process`、控制状态、三态输出及版本化发布；旧 RayFusion 归档于 `evidence/legacy_ray_fusion_v2.py`，仅供同抽样历史基线。文件模式不导入或查询设备。用既有真实记录执行：`./.venv-v1/Scripts/python.exe live_update.py --source replay --capture captures/20261109_213545_dynamic --out evidence/live_update_v1/full213545`，结束后自动 STOPPED、不挂 HTTP；[同入口结果](evidence/live_update_v1/full213545/查看结果.html)。可复制包内的[31帧真实连续夹具](fixtures/213545_v1/README.md)也可运行：`./.venv-v1/Scripts/python.exe live_update.py --source replay --capture fixtures/213545_v1`。

现场命令为 `./.venv-v1/Scripts/python.exe live_update.py --source device --start --seconds 70`，或[开始三态现场更新.ps1](开始三态现场更新.ps1)；只有显式 `device --start` 才延迟加载 `pyrealsense2` 并访问设备。Windows额外依赖见 `requirements-device.txt`，按既有 DB3 采集 SDK 版本 2.59.1.11053 锁定，但本次未安装、未启相机，三态现场入口尚未实机验收；Linux/Orin另需适配。`开始真实采集.ps1` / `capture_windows.py` 是原单帧采集工具，`start.ps1` 是旧模型查看服务，都不是三态现场入口。`record_live.cjs` 仍可读 `active_dynamic.json` 与新网页 `window.startRecording()`，尚待真实页面录屏核验。

设备源在可核的 System Time 域按 RGB/深度较老原时间计算 500ms 观察期限；过期、未来、未知时钟或断流即撤销当前表面及清空，不用本次处理时间给旧帧续期。前端同时核状态、三层点数据与 RGB 的版本、epoch、源帧；错配或断连立即清旧有效显示。设备记录同时留原 depth 和对齐 color 的 depth，内外参、深度单位、SDK变换方向/列主序、原两路帧号/时间域及处理时刻分开标记。[接线验证记录](evidence/surface_v1/验证记录.md)和[接口/待测](evidence/surface_v1/接口与待测.md)列出故障与恢复边界。

165408 移动批次增加只读 `--pose-input ../Main_Control/integration/results/moving_replay_with_route.json` 开发显示适配；[结果](evidence/live_update_v1/pose165408/查看结果.html)。此位姿来自上游深度参与的顺序离线估计，95帧tracking、14帧lost、3帧initializing，不是历史 COLMAP。严格核 source hash/session/帧/时间域/标定/epoch/pose有效期；仅用原始depth→RGB SDK外参和 `T_anchor_camera` 分 epoch 配准局部点云，lost/epoch变化/EOF撤销旧显示，不做跨像素清空、地面坐标、导航通行或高斯在线更新。跨像素标定与真实移动重定位仍待现场核验。

已保存的上游 pose 可显式按[已核冻结生产包](../Main_Control/integration/bundles/control_stack_replay_20261109.zip)核历史来源：`./.venv-v1/Scripts/python.exe live_update.py --source replay --capture captures/20261109_165408 --pose-input ../Main_Control/integration/results/moving_replay_with_route.json --producer-bundle ../Main_Control/integration/bundles/control_stack_replay_20261109.zip --out evidence/live_update_v1/pose165408_frozen`。[冻结来源开发显示](evidence/live_update_v1/pose165408_frozen/查看结果.html)。默认不传 `--producer-bundle` 仍严格核当前工作树；无关源码变化可使历史pose的默认核验拒绝，显式冻结模式核固定ZIP SHA和包内成员对旧pose的8项hash，不改旧pose声明。数据镜像另须显式 `--source-capture-origin 'E:\AI_Eyes\Scene_Capture\captures\20261109_165408'`，其值必须等于pose原路径；实际 `--capture` 目录可另放但112组文件/原manifest都要与冻结包逐项同hash。输出区分原路径、实际镜像路径及核验方式，不把历史pose宣称为新代码推理结果。冻结包不在小示例包内，完整重算仍需外部原记录/上游JSON/冻结ZIP。

## 2026-11-09 局部表面更新 v1（真实记录离线回放）

入口：[三态结果查看](evidence/surface_v1/查看结果.html) · [验证记录](evidence/surface_v1/验证记录.md) · [接口与待测](evidence/surface_v1/接口与待测.md) · [导出字段与来源](evidence/surface_v1/manifest.json)。本轮由 GPT-6 Sol / xhigh 执行。仅处理已保存的 213545 固定参考动态记录、185537静止记录与 165408 移动相机记录；没有启相机、麦克风、声振、盒端或 GPU。

`surface_v1.py` 是独立的三态内核，不导入 `pyrealsense2`。输入为已对齐彩色坐标的深度米值、彩色图、帧号/时间及位姿有效性。当前有效表面要求本帧原始深度与时空滤波深度一致且固定参考有效；历史但当前未知包含无深度、遮挡或冻结后的旧表面；连续三次不同原始帧、间隔不超过 1 秒的新有效更远深度可确认旧表面与新表面之间留出误差边界后的有限轴向区间。新远表面仍是当前占用，后方未知，不对导航提供可走判定。当前清空在无深度/冻结时失效，历史证据仍留存；新近表面须连续确认才更新占用。非递增帧号/时间拒绝。该段记录原离线内核阶段；现已接入上方 `live_update.py`。

离线命令：先在本目录执行 `./bootstrap-v1.ps1` 创建不继承系统包的 `.venv-v1`，再执行 `./.venv-v1/Scripts/python.exe replay_v1.py`、`compare_v1_v2.py` 和 `check_replay_v1.py`。依赖由 `requirements-v1.txt` 精确锁定；首次安装需要网络取得 wheel，建好环境后回放不需要网络或历史 Temp 环境。`package_v1.py` 生成可复制示例 ZIP，含代码、导出、静态页面、已实测点云和高斯 PLY、七视角图、五秒视频、性能数据及相关许可证；不复制两个原始 DB3 或全部样本。缺少原始记录时页面仍可看，重新运行回放会明确报错。GPU浏览器库和训练环境不属 v1 核心依赖。

给定位、导航、大屏的只读导出在 `evidence/surface_v1/`：`frames.jsonl` 每帧含 capture_id、原深度和彩色帧号与原始时间戳/域、标定来源、epoch、状态、原因、证据类型和历史期限；`clear_events.jsonl` 是按帧的索引，逐像素旧/新深度、旧/新帧时间和坐标在 `clear_events.npz`；选中样本的 NPZ 含当前/未知/清空掩码与表面深度；`manifest.json` 含动态对齐深度的标定、源文件路径/校验值；`moving_165408.json` 含 60 秒 112 组原 RGB-D 的索引、原始深度和彩色内参、深度到彩色外参、COLMAP 离线位姿来源与固定参考拒绝结果。原始 DB3 只读，未解包其全量帧。动态包的原始 depth/color 内参、`tf/ref_0` 变换文本、`System Time` 时间域从 DB3 只读恢复，并逐样本以帧号/时间戳匹配；变换矩阵顺序及 depth 到 color 方向尚未独立核对。NPZ 深度已对齐 color，不能直接当原始 depth 光学坐标。

历史高斯重建所用的165408 COLMAP位姿和尺度未经独立米制核验；2026-11-10新接入的上游顺序离线位姿另见本文件顶部，仍不能用于导航真值。高斯在线更新尚未支持；现有 GPU 展示性能和预渲染回放均不能代表采集至更新的整链性能。

2026-11-09新增：[D435i本轮移动采集真实对照](captures/20261109_165408/comparison/查看结果.html)。已完成60秒采集、深度点云拼接及高斯训练，含现场录屏和离线模型横移视频；相机已停止，范围与限制见本批次结果说明。下文走廊结果保留为早期实验。

当前入口：[离线比较](index.html)。直接双击可查看七个对应视角和横移回放；在 PowerShell 运行 `./start.ps1`，再访问 `http://127.0.0.1:8768/Scene_Capture/index.html`，可真正读取两个 PLY 模型、同步横移和转向。终端 Ctrl+C 关闭服务。服务仅绑定本机。

当前仅为走廊局部。原视频、模型和原始记录均留在原位置；模型来源为 `Big_idea/验证记录/20261109-走廊点云与高斯重建`，原视频为 `Moxing/perception_lab/data/xiamen_capture_v1/raw/videos/V002_chair_wall_side.mp4`。原视频精确拍摄日期未确认；文件接收批次不当作拍摄日期。

下面的旧走廊动态 CPU 渲染仍是可选历史入口，复用本机原重建 Python 环境（Temp/ai-eyes-local-3d-nov09/venv）；该临时环境如被清理需重装 numpy、scipy、numba、pillow、plyfile。它不是上方 v1 回放、导出或静态查看的依赖。v1 示例包的165408点云/高斯与视频可独立查看，但不包含重新训练或自由实时渲染环境。

`renderer.py` 复用原实验 effects.py 的投影与球谐高斯合成实现；`assets/cameras.json` 从原实验 COLMAP 模型导出相机内参和50帧位姿，不重新估计或训练。静态右栏来自 Brush 原始渲染，动态右栏为本模块 CPU 近似重投影；实现不同，不能把两者的速度作同一渲染器比较。

实测：248×440每模型，三次预热后视角请求，点云4.01—4.30ms、高斯336.10—409.28ms，完整显示359—433ms。这是逐次渲染，不是实时漫游；不代表GPU或Orin性能。15fps横移视频是预渲染回放，浏览器1.5秒抽查呈现23帧、掉帧0；未完成50分钟连续展示验证。详见 `evidence/browser_check.json`。`check.cjs` 为本机复验入口，运行前先启动服务。

观察：原位高斯比本轮点云画面完整，椅背、墙面、走廊走向更易辨认；点云地面和细椅腿明显缺失。横移后高斯椅腿和栏杆重影明显，当前模型不宜做大幅自由漫游。暂建议以高斯固定视角作为外观候选，但由用户看完对照后选择；此结果不说明所有点云方法劣于高斯。

素材和最少补采：[采集步骤](采集步骤.md)。当前只找到局部教室视频，不具备完整教室与独立验证照片；路线底图不是已核验导航路线。模板 `route_capture_template.json` 全部待填值保留 null/空数组。

接入格式：大屏可用本机页面或原静态图片/MP4；图像资源路径见页面，原模型和来源摘要见输入审计。动态 `/render?frame=f00608&shift=0&yaw=0` 返回并排PNG，左点云右高斯，尺寸496×440；响应头 `X-Render-Times` 含两模型CPU毫秒数。shift是无米制相对尺度，yaw单位度。导航侧只接收独立核验后的路线资料，不消费3D图像作为通行结论。

本目录不修改 Main_Control/spatial_check 或 AI_Visualization。
