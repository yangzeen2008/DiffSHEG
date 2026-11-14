# C-010 v514 · 四格种子与历史回执检查器

更新于 2026-11-12。独立标准库脚本读取显式传入的回执 JSON。它核对 v513 的四个种子安排、每窗两份有序噪声摘要、共同模型与条件摘要、RK4-50、同首窗的抽样与首 30 帧摘要，以及各格自身的历史链接与前缀等值。同续窗安排的两格须有相同的后续直接抽样摘要。若首窗改变，各格继承的前缀允许不同。

固定合成回执通过 4 格、16 窗、32 份抽样摘要和 12 个历史链接。后续抽样相同的两组对照共有六个续窗，六个均接受跨格前缀不同。13 个负对照按预期被拒绝，覆盖种子、窗序、摘要格式、初始抽样与前缀噪声、首窗提交、自身历史、前缀回填、条件、步数和重复格。

可用 `python -B trace_checker.py --schedule` 查看安排，用 `--self-test` 重做合成检查，或用 `--trace synthetic_valid_trace.json` 检查给定回执。摘要一致性无法认证摘要来自真实推理，也无法证明首窗影响的大小、收益或退化。真实混合格仍未生成；原三个 REGRESSION_STOP、完整成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留。没有新计算预算或默认推理变更。

唯一下一步为 `C010_IAT_FIXED_SEED_FULL_COST_TRADEOFF`，用已发布的整套代价检验固定种子 1234 的段内指标收益是否伴随其它成本退化。

[独立检查器](../../logs/c010_IAT_first_window_seed_offline_trace_contract_JSON_20261111_v1/trace_checker.py) · [合成回执](../../logs/c010_IAT_first_window_seed_offline_trace_contract_JSON_20261111_v1/synthetic_valid_trace.json) · [核验记录](../../logs/c010_IAT_first_window_seed_offline_trace_contract_JSON_20261111_v1/iat_first_window_seed_offline_trace_contract.json) · [唯一下一步](../../logs/c010_IAT_first_window_seed_offline_trace_contract_JSON_20261111_v1/next_single_unit.json)
