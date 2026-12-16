# 障碍短时记忆最小试验

本轮结论、原片、最终同版证据与运行命令见[验证结果](验证结果.md)。最终实拍主片为用户确认的手机走廊N04V05；米制误差仅在标注清楚的受控模拟中计算。历史6项初测保留，最终9项单元结果在results/final_math，4800次同版噪声扫在results/final_noise。各入口拒绝覆盖已有输出目录。

状态：仅供测试。此目录独立于现役教室引导入口，只有 Python 和 NumPy，不接相机、播放器或行动许可。

调用 `ObstacleMemory().update(...)`，逐帧给出 `session_id`、`source_epoch`、独立的 `reference_epoch`、`clock_id`、`calibration_id`、`frame_id`、递增 `sequence`、原深度 `observed_s`、位姿 `pose_observed_s` 与 `pose_valid_until_s`、评估 `now_s`、`T_anchor_camera`，以及看见目标时的 `point_in_camera_m`。四个秒数必须同属一次 SDK 回放时钟；不得把主机单调时间混入。可另给 `tracking`、`obstacle_motion`、`motion_contradiction`、`point_uncertainty_m` 和 `pose_uncertainty_m`。同一实例只跟一个 `object_id`。

看见目标时，用 `T_anchor_camera @ point_in_camera_m` 保存锚系点；暂时看不见时，只有同源、同锚、位姿仍有效且未过开发期限，才用 `inv(T_anchor_camera_current)` 算当前相机系估计。返回 `observed`、`estimated` 或 `unknown`、原因、相机相对坐标与距离、估计不确定性及 `stop_suggested`。没有独立实测身体位姿与相机到身体偏置，`body_relative_m` 始终为 `null`，`movement_permission` 始终为 `false`。停步只是基于相机距离或已跟踪目标失证的保守建议，不是身体行进方向或通路判断。

默认 1.5 秒记忆、0.25 秒当前帧/位姿年龄、3 帧序号跳跃、0.25 米同物残差、0.30 米估计不确定性上限和 1.2 米停步距离均为开发选值，没有物理置信保证。已知移动、明显静止假设冲突、失跟、参考重锚、过期、乱序与错源均撤销旧估计；失效后保留同轮时序水位，迟到旧帧不可复活旧点。新观测深度必须为正；当前点与位姿的不确定性之和超预算时直接返回 `unknown`、撤旧点，不返回有效相机坐标。其他有效当前点即使因已知移动而未记忆仍可标 `observed`，但不冒充已存来源。`unknown` 总是建议停步，且不给身体相对位置或通行许可。障碍在视野外悄悄移动而没有反证，这个方法无法发现；估计只能继续标记为静止假设。

盒端示例：

```sh
python3 /home/mylin/Desktop/Eyes/obstacle_memory_probe_20261116/test_memory.py --out-dir /home/mylin/Desktop/Eyes/obstacle_memory_probe_20261116/results/synthetic
```

输出 `trajectory.csv` 和 `summary.json`，均为显式合成静止点与已知真位姿的数学自检；实际原片回放由主控单独接入并标注来源。

噪声对照运行 `python noise_validation.py --out-dir results/synthetic_noise`，输出逐次 `noise_trajectory.csv` 与 48 组汇总 `noise_summary.json`。扫描隐藏 0.5/1/1.5/2 秒、镜头平移 0/0.1/0.3/0.6 米及头转 0/45/90 度；每组默认 100 次。真位置与真姿态独立保存，送入核的首点与位姿加入显式合成噪声，统计估计误差和拒绝率。另有目标画外自行移动 0.5 米却无反证的负例：仍返回静止估计、真实误差 0.5 米；给出移动反证则 `unknown`。这些噪声大小是试验假设，绝非手机、D435i 或最终佩戴实测。手机走廊视频仅有 RGB，没有米制原深度和实测位姿；它只能核出入视野，不能生成三维精度或身体距离通过结论。
