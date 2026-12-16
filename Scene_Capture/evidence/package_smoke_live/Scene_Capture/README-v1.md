# Scene_Capture v1 可复制示例包

## 同一入口的真实文件回放

包内包含31组原帧号与原时间戳保持不变的213545连续RGB-D样本。建立 `.venv-v1` 后运行 `./.venv-v1/Scripts/python.exe live_update.py --source replay --capture fixtures/213545_v1`，会自动结束并输出 STOPPED；已生成的[可看结果](evidence/live_update_v1/fixture213545/查看结果.html)无需运行环境。`live_update.py` 的设备模式只有显式 `--source device --start` 才会访问相机，Windows依赖另见 `requirements-device.txt`；本包未实机验，也未安装设备SDK。

165408 的[冻结来源位姿局部点云](evidence/live_update_v1/pose165408_frozen/查看结果.html)也可直接离线查看。重跑 `--pose-input` 需要原始112组RGB-D、上游 `Main_Control/integration/results/moving_replay_with_route.json` 和对应来源；默认核当前工作树，显式 `--producer-bundle` 可核已验冻结生产ZIP，镜像另须 `--source-capture-origin` 精确映射原路径。冻结ZIP及完整源记录不在本小包，包内仅保存预导出结果、来源证明与当前适配代码，不补造移动位姿。该位姿不是 COLMAP 或导航真值，配准图不做动态清空、地面坐标或通行结论。

解压后直接打开 [三态真实回放](evidence/surface_v1/查看结果.html) 和 [已实测点云/高斯对照](captures/20261109_165408/comparison/查看结果.html)。两页及其图片、视频、PLY 模型、性能 JSON 均在包内，可断网查看。GPU显示测试的[摘要与可看录制](captures/20261109_165408/gpu_check/结果说明.md)也在包内，仅为历史显示性能。源文件、接口和边界见 [接口与待测](evidence/surface_v1/接口与待测.md)、[验证记录](evidence/surface_v1/验证记录.md)、[manifest](evidence/surface_v1/manifest.json)。

包内没有两批完整 DB3 或全部 RGB-D 样本；预导出的历史结果可看。若要重新运行 `replay_v1.py`，须把原始记录放到 `captures/20261109_213545_dynamic/` 与 `captures/20261109_165408/`，缺失会明确报错。`bootstrap-v1.ps1` 建立独立 `.venv-v1`，首次安装锁定依赖需要网络取得 wheel，之后纯离线回放不需要网络。

浏览器 GPU 库、自由模型渲染、重新训练、高斯在线更新和盒端运行不属于本包。包内的点云/高斯 PLY 与五秒视频来自采集后的离线处理，不能作为实时更新或通行结论。
