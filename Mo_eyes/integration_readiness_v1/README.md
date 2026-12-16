# 眼镜设计包与集成准备 v1：离线检查

设计包入口：[验收结果](验收结果.md)、[安装维护与局部样件](安装维护与局部样件.md)、[眼镜腰盒接口边界](眼镜腰盒接口边界.md)、[集中补测与试配清单](集中补测与试配清单.md)。既有R1五视图保持不变，当前没有新增正式CAD或制造放行。

本目录核对 R1 五视图来源、设计输入与有条件的质量/三点支撑计算。脚本只用 Python 标准库，不访问设备或网络。入口为 `scripts/check_design.py`。输出固定为 `results/current/readiness.json` 与 `review.md`；每次运行覆盖同一输出，输入错误或来源失配时写入本轮失败状态并返回非零，旧成功结果不能继续使用。

## 运行

从任意工作目录执行：

```powershell
& 'C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' 'E:/AI_Eyes/Mo_eyes/integration_readiness_v1/scripts/prepare_registry.py'
& 'C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' 'E:/AI_Eyes/Mo_eyes/integration_readiness_v1/scripts/check_design.py'
& 'C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -m unittest discover -s 'E:/AI_Eyes/Mo_eyes/integration_readiness_v1/tests' -v
& 'C:/Users/Amy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' 'E:/AI_Eyes/Mo_eyes/integration_readiness_v1/tests/capture_regression_evidence.py'
```

可用 `--input <JSON路径> --out <输出目录>` 指定输入和输出。默认输入为本目录 `inputs/design_registry.json`；默认输出为本目录 `results/current`。默认路径由脚本位置推导，不依赖当前工作目录。

`prepare_registry.py` 只在人工审阅 `inputs/设计事实.json` 后显式运行，展开部件/连接默认值、保留原说明字段，并给每个来源写入当时 SHA-256。日常 `check_design.py` 只核已登记哈希，绝不自动更新；来源变化会使本轮结果失败，须先审阅事实与版本再重建清单。

## 输入合同

`schema` 固定为 `glasses-design-input.v1`，`version` 是当轮输入版本，`evidence_kind` 明确为 `actual_project_registry` 或 `synthetic_fixture`，`source_root` 是绝对项目根路径。坐标采用佩戴者右 +X、前 +Y、上 +Z，尺寸 mm、单件质量 g、线力 N。项目内路径均相对 `source_root`，必须存在且 SHA-256 与登记值一致。

- `sources[]`：`id,path,sha256,evidence_type,scope`。五个独立 R1 SVG 用 `evidence_type=r1_view`，`scope` 分别为 `front/top/left/right/rear`，不能重复或缺少；PNG、PDF 和其他设计资料可作为其他证据类型登记并校验哈希。
- `parts[]`：`id,name,role,quantity,included_in_head_mass,mass_g,mass_basis,center_mm,center_basis,envelope_mm,envelope_basis,source_ids,unknowns,critical`。`mass_g` 是单件质量，数量参与累计。basis 取 `measured/factory_reference/design_assumption/unknown`。值为 `null` 时 basis 必须为 `unknown`，且 `unknowns` 写明缺项；头部已知质量须大于 0，未知不能填 0。
- `connections[]`：`id,from_part,to_part,interface_type,connector_envelope_mm,route_length_mm,min_bend_radius_mm,source_ids,unknowns,verified`。端点必须引用已有部件。本轮 `verified` 必须为 `false`；未知值用 `null` 并在 `unknowns` 说明。
- `supports`：`points_mm` 按鼻托合点、左耳、右耳顺序列三个点，或为 `null`；`cable_force_n` 和 `cable_application_mm` 同时给三维向量或同时为 `null`。无外线情景需要明确给 `[0,0,0]`，不能把未知线力当零。
- `approvals`：`appearance_confirmed=false,formal_cad_authorized=false`，与当前尚未取得的确认一致。
- `design_checks[]`：`id,category,status,source_ids,detail`。状态为 `documented/needs_measurement/needs_validation/not_applicable`。`not_applicable` 必须写明理由并引用来源，不计入缺项。若清单覆盖确有来源，可用 `id=all_components_included,status=documented` 表示当前输入列表覆盖了整副头部器件；这仍不表示实体装配或制造通过。
- 可选 `analysis_probes[]`：`id,part_id,axis,coordinate_mm,coordinate_basis,source_ids,description`。用于单件单轴条件质量矩。SC0874 的 R1 横向参考位置可填 X=54 mm，但真实三维质心仍是 `center_mm=null`。4 g 原厂参考质量乘 54 mm 得 216 g·mm，仅为 `conditional_probe`，不进入整副重心或支撑计算。

## 输出判读

`readiness.json` 的 `schema` 为 `glasses-design-readiness.v1`；带 `run_id`、`generated_at_utc`、`tool_version`、执行时 `check_design.py` 的 SHA-256、`evidence_kind/run_type`、输入 SHA-256/版本、来源声明值和实际哈希、实际执行检查、失败原因及集中缺项。`software_status=passed` 只说明离线检查完整运行；缺物理输入时 `design_status=awaiting_physical_inputs`。输入可形成完整的条件计算而尚无实物验证时为 `awaiting_physical_validation`。失败时 `software_status=failed,design_status=invalid_input`。`physical_status` 始终为 `not_tested`。

`mass.known_head_subtotal_g` 是已知部件小计。`assembly_mass_complete` 与 `assembly_center_complete` 分开记录：有清单覆盖证据且全部头部件质量已知时才给 `assembly_total_g`；三维中心另需全部部件中心已知。即使总重可作条件估计，缺中心时 `assembly_center_mm` 仍为 `null`。参考值或设计假设计算只能作条件结果。`support` 只在完整条件质量与三点/外线输入齐备时计算；三点在 XY 平面共线直接拒绝。简化模型假设刚体、重力沿 -Z，三个支撑仅提供竖直正反力，线力按给定作用点产生力矩。水平线力发生时状态为 `unsupported_horizontal_constraint`，不输出三点反力，并报告未平衡的水平力及绕 Z 力矩。真实接触面积、夹持、摩擦、动态和温升均未建模。负反力单独列出，表示该假设下某处接触会卸载，不能据此推断实物必然翻转。

`manufacturing_release`、`balance_verified`、`wearing_verified` 固定为 `false`。五视图完整与哈希相符只证明文件身份，不能证明实体装配、公差、佩戴或制造可行。测试内完整质量和受力数据均为明确合成输入，不对应真实眼镜。

`results/test_summary.txt` 保存测试运行原始摘要；`results/regression_evidence/` 保存同一输出路径的合成成功、畸形记录失败和修复恢复的输入/输出 JSON 及摘要。执行上述证据生成命令可重建快照；其中任何数字都不能转作真实眼镜结果。

本轮真实项目输入见 `inputs/design_registry.json`，对应输出及输入快照见 `results/actual_project_registry_20261109/`。这只说明登记的 15 个来源在运行时哈希一致，以及清单中有 27 个逻辑部件组和 13 条接口连接；完整装配、质量中心、支撑、佩戴和制造仍待实物依据。
