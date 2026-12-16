# CM5完整图像管线测试入口

仅本地文件回放，不开摄像头、不联网、不连接或改板子。复用已有640×480 FP32 ONNX及X04/X05/X06/X14四张长边≤1280参考PNG。主控负责板端独立venv与运行；不要复制Windows .venv。当前仍为19类公开权重，未来10类自训模型须重新导出和调整配置/输出检查。

本轮固定：ORT CPU only、单进程模型常驻、inter-op=1、`session.intra_op.allow_spinning=0`；`--threads 1/2/4`同时设置ORT intra-op及OpenCV线程。spin=0是这次测试条件，不代表所有部署场景最优。

已知`llama-vlm.service`和`edge-ai.service`是**用户服务**。脚本只调用`systemctl --user show`记录起止状态，不停止/启动它们；not-found、查询失败不等于服务停止。未经主控取得许可和确认实际状态，带背景工作负载测试不得称为单模型隔离。

## Linux命令

保持app、configs、models、参考PNG和可选PC mask的相对目录。在项目根目录、已激活ARM64独立venv中运行：

```bash
python app/cm5_pipeline_benchmark_v1.py --threads 2 --restore baseline --warmup 3 --seconds 60 --out results/cm5_pipeline_v1/baseline_t2
python app/cm5_pipeline_benchmark_v1.py --threads 2 --restore per_class --warmup 3 --seconds 60 --out results/cm5_pipeline_v1/per_class_t2
```

必须分别启动新进程比较内存，不能在同一进程切换恢复算法。`--iterations 12`可限制处理帧数；同时给seconds和iterations时先到者停止。可加`--overlay`测叠加图生成、`--save-first`保存首个暖机后结果、`--compare-pc-masks`对首轮四图比较已有PC类别mask；后者为一致性，不是准确率。不要将本地文件回放吞吐称为摄像头更新率。

```bash
python app/cm5_pipeline_benchmark_v1.py --mode validate --threads 2 --out results/cm5_pipeline_v1/validate_t2
```

验证模式在同一logits上比较原多通道双线性恢复与逐类双线性+running argmax，保留双线性缩放、去padding、还原1280语义，未改成低分辨率argmax再nearest。严格`>`更新，并列保留最小类别ID，与np.argmax一致。该模式同时保留两种恢复表示，不能拿它的峰值作内存对照。

## 证据口径

- 冷启动import/session/first_frame在cold_start.json单列，warmup不混P95。
- 每帧read/decode、参考缩放、RGB/resize/normalize、forward、restore、optional overlay和frame_ms写frames.jsonl；完整循环吞吐还包含日志、可选首次保存/PC-mask审计。
- telemetry.jsonl记录/proc/self/status、ru_maxrss（Linux KiB）、/proc/meminfo、温度、频率与负载；vcgencmd get_throttled起止记录。整机meminfo不等于本进程占用。
- 不缓存全部图或输出。仅保留有界数值样本（最多100000帧）；原始日志默认32MiB、遥测8MiB，达到预算停止测试并记录原因。
- 当前PC四图（约492万参考像素）类别图逐像素一致，最大恢复logits差3.24249267578125e-05；四图未出现最大值并列。此结论只限已测四图/当前库版本，**不是任意图或ARM平台完全等值证明**。板端仍需验证，若边界不同按validation.json明报。

PC快速检查证据在本目录pc_validation。脚本不导入Torch。CM5实际运行已完成，见[实测报告](../../results/cm5_pipeline_v1/CM5实测报告.md)；历史PC数字不作为板端结论。

## 本轮新增的等输出叠加候选

`--overlay-impl numpy`保留原实现（默认），`--overlay-impl opencv_lut`使用预构建BGR查表。两种方式均保留原始类别ID、颜色、0.5混合权重和最终尺寸；PC与CM5的4张既有图均逐字节一致，不代表任意输入的总体精度验收。

```bash
python app/cm5_pipeline_benchmark_v1.py --threads 4 --restore baseline --overlay --overlay-impl opencv_lut --warmup 8 --seconds 300 --out results/cm5_pipeline_v1/manual_lut_run
```

运行器会保存overlay_impl字段；独立环境中的已验证模型/配置不因默认参数而自动切换。需要暂停旧服务时，只在用户已授权的维护窗口使用run_cm5_isolated_v1.py；它保存原状态、建立仅运行时生效的启动条件、检查隔离，并在finally移除条件及恢复原活动状态。不要把已知服务查询失败当作停止。
