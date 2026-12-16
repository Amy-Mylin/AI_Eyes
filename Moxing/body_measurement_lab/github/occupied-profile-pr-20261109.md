为主控空间检查提供可调用的穿戴占用档案：按人员和条件版本显式关联记录，保存／导入完整组合并在换人、装备变化、撤销、过期或缺项时撤下旧候选。保留 body-profile/1，新增 body-profile-ext/1 与 body-profile-bundle/1；Python 适配输出空间模块的 body 宽／高／厚／余量及来源和逐字段状态。

本 PR 叠加在队友的 docs/item7-delivery-status-20261108 分支（PR #1）之上，保留其方案和审计，不合并或覆盖 main。唯一模块方案第14节和 README 已更新，原始人员文件、retired 65/27 和冻结模型未改。

验证证据位于 body_measurement_lab/reports/runs/20261109-occupied-profile-spatial-v1/：Node 18项、Python含外部合成深度联调6项、JS/Python差分22场景、Edge离线页面10组通过。普通独立克隆为5项Python核心通过、外部联调1项明确跳过。另单项复核外部空间 check.py 与合成输入的前后哈希一致。网页无控制台异常或HTTP请求。

两位既有真实档案均因缺规范穿戴占用而拒绝候选；成功路径使用明确标记的合成人体夹具及现存合成深度，不代表新真人测量或现场通行。所有路径 walkingPermission=false。高度不取普通身高，余量不默认0；演示通道与正式入口隔离。

交付入口：body_measurement_lab/index.html；Python调用 `python src/body_spatial_adapter.py bundle.json session.json --out result.json`。字段和调用责任见 docs/穿戴占用与空间字段对照.md；档案墙钟时效与空间帧 monotonic 时效分开。

真人穿戴补测、实际读屏、Orin盒端部署和现场/整机验证仍待主控集中安排。早前两次失败的完整原始trace及逐命令起止时间未归档，已在failures.jsonl/run-record.json如实标明，后续单项确认保留精确时间，未补造早前证据。
