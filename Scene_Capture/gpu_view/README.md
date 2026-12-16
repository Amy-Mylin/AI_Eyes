# 本地GPU查看与短测

运行 `../.venv/Scripts/python.exe server.py`，打开 `http://127.0.0.1:8769/Scene_Capture/gpu_view/index.html`。服务仅绑定本机，依赖全部保存在node_modules，无需外网；保留各依赖LICENSE及package-lock.json。页面明确标为历史模型，不打开摄像头。

可切换高斯/真实深度点云、选择对应相机位置、拖动旋转及滚轮缩放。“测30秒”使用相同虚拟横移轨迹，画布固定1920×1080；测试时gl.finish同步GPU，计时为浏览器RAF帧间隔，不是屏幕扫描或完整输入延迟。

高斯渲染采用GaussianSplats3D 0.4.7（测试用途，官方已声明不再活跃维护），CPU排序＋WebGL绘制，SH=1；点云为Three.js Points，全量约205万点、1像素点大小。原始模型保持不变。首轮启用GPU排序出现黑屏，结果已标无效；关闭该排序路径后确认模型出图，再重新测量。不将失败轮次的60 FPS计为通过。

复验 `node check.cjs gaussian` 与 `node check.cjs cloud`；本机脚本使用现有Chrome/Playwright路径。测量在独立headless Chrome中执行，实际GL设备为NVIDIA RTX5060 Laptop GPU，外部请求被阻断。检查输出截图，不能只依赖帧计数判定成功。

2026-11-09：高斯加载至首帧约0.43秒、点云约0.56秒，30秒内两者渲染循环约60 FPS、P95帧间隔约16.8ms。加载计时含页面模块启动后的模型读取/准备/首帧，排除浏览器冷启动，不保证每次一致。

原生Brush另已加载本轮模型并尝试录制45秒交互（GDI录屏出现黑屏，视频无效）。该原生进程30秒采样的物理工作集峰值约561.5 MB、Windows GPU进程专用显存峰值约838.0 MB；不是网页查看器的内存。Brush界面“Bytes in use 2.50 MB”仅为其内部模型缓冲，不能替代进程完整显存。PresentMon因ETW权限被拒绝，未修改权限、未取得原生帧率；网页数字不冒充Brush原生帧率。

证据目录：`../captures/20261109_165408/gpu_check/`，含summary.json、两类GPU截图、原生录屏和采样明细。仍未验收整间教室、50分钟持续运行、动态场景更新或盒端运行。
