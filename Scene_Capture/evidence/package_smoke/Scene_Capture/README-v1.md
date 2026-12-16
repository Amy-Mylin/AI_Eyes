# Scene_Capture v1 可复制示例包

解压后直接打开 [三态真实回放](evidence/surface_v1/查看结果.html) 和 [已实测点云/高斯对照](captures/20261109_165408/comparison/查看结果.html)。两页及其图片、视频、PLY 模型、性能 JSON 均在包内，可断网查看。GPU显示测试的[摘要与可看录制](captures/20261109_165408/gpu_check/结果说明.md)也在包内，仅为历史显示性能。源文件、接口和边界见 [接口与待测](evidence/surface_v1/接口与待测.md)、[验证记录](evidence/surface_v1/验证记录.md)、[manifest](evidence/surface_v1/manifest.json)。

包内没有两批完整 DB3 或全部 RGB-D 样本；预导出的历史结果可看。若要重新运行 `replay_v1.py`，须把原始记录放到 `captures/20261109_213545_dynamic/` 与 `captures/20261109_165408/`，缺失会明确报错。`bootstrap-v1.ps1` 建立独立 `.venv-v1`，首次安装锁定依赖需要网络取得 wheel，之后纯离线回放不需要网络。

浏览器 GPU 库、自由模型渲染、重新训练、高斯在线更新和盒端运行不属于本包。包内的点云/高斯 PLY 与五秒视频来自采集后的离线处理，不能作为实时更新或通行结论。
