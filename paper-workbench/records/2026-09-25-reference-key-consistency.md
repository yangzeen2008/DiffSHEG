# R-2026-09-25-082：正文引文键与参考文献库一致性

## 本轮检查

只读提取[论文草稿](../../article/thesis_draft.md)中`[@key]`的首次出现顺序，与[14项BibTeX库](../references.bib)的条目键逐一比对：正文14个唯一键均存在于库中；库中14项均已在正文引用，缺失与未使用项均为0。正文现增设按首次出现顺序排列的参考文献核对清单；它只是从已有库转写的**临时可读版本**，不新增外部论断、论文或原文已读状态。

顺序为：`cudeiro2019voca`、`fan2022faceformer`、`richard2021meshtalk`、`chen2024diffsheg`、`liu2022beat`、`mehta2024matchttsg`、`liu2025gesturelsm`、`liu2026semconflow`、`zhang2026globaldiff`、`agarwal2026emody`、`lipman2023flow`、`albergo2023interpolants`、`ho2020ddpm`、`zhou2019rotation`。

## 未完成与边界

- 当前正文仍使用`[@key]`而非已渲染编号；学校模板、引用体例、提交要求尚未提供，不能称参考文献排版完成。
- [文献台账](../literature.md)中多篇仅部分阅读。正式提交前应逐篇核对原文和出版方元数据，并复审每个外部论断与所引文献的关系；本轮仅保证**键与已登记元数据的内部一致**。
- 后续增删正文引文或BibTeX条目时，必须重新检查唯一键、顺序和列表，避免手工清单与库漂移。
- 本轮无训练、采样、评估器输出、服务器或推理默认改动；连续性新训练仍NO-GO，独立留出确认链未读。
