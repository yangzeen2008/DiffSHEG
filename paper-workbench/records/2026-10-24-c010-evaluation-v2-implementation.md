# C-010独立新版评价实现与流程验证

2026-10-24。按用户授权实现独立新版评价规则，保留旧数据和评分；不追加训练，不重复已有机制研究。本轮交付的是评价工具与合成流程验证，不是新的人体动作实验、独立参与者研究或质量通过结论。

## 已实现

- [独立离线ZIP](../../logs/c010_coordination_developer_v2_20261024/coordination_developer_v2.zip)，解压打开`index.html`，保留`media`与`evaluation-logic-v2.js`。也可查看[本地页面源码/入口](../../logs/c010_coordination_developer_v2_20261024/public/index.html)。本包沿用12题顺序、A/B映射和12段既有MP4的全部字节，未重编码、改速、平滑或渲染。
- 三条记录轴分开：协调偏好、`technical_issue`、`motion_quality_observations`。动作观察支持抖动、跳变、动作太少、姿态异常、遮挡及其他，侧别/秒位置/备注可选，不是新自然度量表。动作备注在协调选择后开放。
- 原A/B/tie/无法判断保留。动作备注不作废偏好；明确的技术类型或客户端媒体错误单独标记，并保留原始选择与动作备注。没有用文本关键词猜测技术故障。
- 技术原因导致无法完整播放时，可以记录有依据的“无法判断”，无需虚构一次播放或强选A/B。其他选择仍要求完整原速观看。未答不产生选择，无法判断不等于tie，源片缺一个锚点不补0；仍先源片、再说话人等权，覆盖不足保持null。
- 新版导出`coordination-developer-responses-v2.json`，独立包ID、版本、协议SHA和媒体SHA绑定；v1答卷拒绝导入。旧答卷不迁移、不重分类、不重评分，也不合并两个版本。
- 播放门槛纯逻辑检查连续0至片尾覆盖、原速、seek/rate-change失效、重复ended事件、最多3次完整播放；客户端媒体错误可在未作答时单独导出，返回重看后的新错误也不能被已保存答卷遮蔽。

[冻结新版规则及私有映射](../../logs/c010_coordination_developer_v2_20261024/protocol_v2.json)位于研究端，未放进公开ZIP。公开包17文件，包含12视频及页面、逻辑文件、题单、空模板和说明；不含答案映射、合成作答或测试评分。

## 验证结果与边界

| 验证 | 结果 |
|---|---|
| Python行为测试 | 17项通过，含动作批评保留、技术标记、无法判断/缺失分母、源片/说话人权重、坏版本/重复/未知ID/错误SHA、字段与数值拒绝、独占写入 |
| JavaScript纯状态测试 | 12项通过，含播放门槛、seek/倍速/分段、重复结束、三次上限、错误与答卷保存/导出 |
| JS导出→Python CLI计分 | 12题全为明确标记的合成输入；12项技术有效，动作备注保留；状态为`SYNTHETIC_TEST_ONLY`，新增真人数据0 |
| 空模板实际CLI计分 | `NO_SUPPLIED_CHOICES`，提交0、缺12、总体偏好null |
| Python优化模式 | `-O`仍拒绝错误版本，核心校验不依赖assert |
| 页面静态结构/JS语法 | 控件ID、内嵌题单与外部题单一致，脚本语法通过 |
| ZIP与素材 | 全17文件逐字节读回，12视频与旧文件SHA一致 |
| 历史保护 | 构建前绑定的97个旧文件，构建及验证后哈希不变 |

**没有进行真实浏览器DOM、声画播放、下载行为或完整交互验收。** 既有本地页面访问受工具策略限制，本轮没有用服务器、其他浏览器控制通道或DOM模拟器绕过。Node只运行无DOM的纯状态逻辑，`node --check`仅检查语法。客户端播放日志仍不等于独立验收；因此不标记正式盲评/独立研究就绪。

全部测试输入和输出保存在公开包之外，明确标记为合成，未用用户的旧答卷做新计分。没有新问卷响应、招募、模型调用、训练更新、渲染、后处理候选或论文正文改动。原48题可行性方案、24题表情辨认与12题旧开发反馈均保持原样。

## 使用与可复核入口

新答卷以后真实提交时，使用独立计分器；本轮没有安排收集或自动运行：

```powershell
.venv/Scripts/python.exe -B -X utf8 assets/score_c010_coordination_developer_v2.py <新版答卷路径> --output <新的评分路径>
```

输出路径必须不存在，避免覆盖任何旧分数。计分仍只提供开发反馈描述，不计算正确率、显著性或模块因果收益，也不据此放行模型或训练。

- [验证汇总](../../logs/c010_coordination_developer_v2_20261024/validation_report_v1.json)
- [旧文件保护清单](../../logs/c010_coordination_developer_v2_20261024/preservation_before_v1.json)
- [构建与媒体回执](../../logs/c010_coordination_developer_v2_20261024/build_receipt_v1.json)
- [新版计分器](../../assets/score_c010_coordination_developer_v2.py)
- [共享纯状态逻辑](../../assets/c010_coordination_developer_logic_v2.js)
- [页面源文件](../../assets/c010_coordination_developer_index_v2.html)
- [构建脚本](../../assets/build_c010_coordination_developer_v2.py)
- [Python行为检查](../../tests/regression/c010_evaluation_v2_checks.py) / [JavaScript状态检查](../../tests/regression/c010_evaluation_v2_logic_checks.js)

本轮到此完成实现及可运行的纯逻辑/序列化流程验证。剩余真实浏览器验收不能用合成通过替代，不自动转入新素材、招募、模型实验或训练。
