# 同目标曝光全部神经工作完成：风险携入计数STOP与仅CPU收束

本轮真实执行独立v2一次。全部新增512风险前向已完成，完整11,136行风险数据已保存并逐文件SHA验证；无需再运行模型。完整20个候选物理指标及原JSON联合判定尚未执行，六个预注册幅度/姿态signed对比仍待这些指标。没有以风险loss或代码通过宣称联合改善。

## 本次真实STOP及精确原因

正式根为`logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v2`。控制session36019、controller23580/1794130397.7305667，远端owner275600/1794130403.0327363，评价worker273176/1794130403.9197235。此次已越过前一个copy全局缺失点，复制all30/十E9指标后运行了两个新模型的完整固定风险。

原始`fixed_risk/STOP.json`实际记录：

| 字段 | 原始值与解释 |
|---|---|
| risk_root_calls | 768：携入E9的256＋两个新模型实际各256 |
| whole_root_calls | 24512：携入生成24000＋本次真实风险512 |
| rows | 11136：每track3712，E9/A_nine/B_four全部在场 |
| unpersisted_rows / partial_flush_error | 0 / null |
| completed_model_states | 三份；两个新模型的参数/缓冲前后摘要均相同，且与固定update0030模型身份一致；E9状态见证来自既有认证携入 |

原风险断言仍要求`self.calls==768 and b.model_calls==24768`。`self.calls`已携入256，但`b.model_calls`从24000仅加本次512，没有再携入旧E9风险256，因而在循环全部完成后STOP。完整比较数是**24512＋明确携入256＝24768**，这是派生来源计数，不是新worker实跑24768。原始24512、768和STOP不改写；无需改变运算、重复风险或抽噪声。外层owner的stage断言是后续监督错误，非直接原因，也不是科学质量门负结果。

STOP处理已正常flush末尾标量，44个JSON分片共**7,850,627字节**逐大小/SHA一致；重建11,136行，每track3712，canonical digest及全部44绑定保存在`complete_risk_scoring_handoff.json`。读取的是本任务当前标量JSON，不是封存输出；没有重读动作数组或权重。原E9/两个固定端点owner终态完整文件SHA也全部相同，无final_readback_error，不重读旧十权重。

## 生命周期事实及余额

本次owner实际**290.594000000041秒**。本地统一exec session后来不可用，controller创建身份已独立确认退出，但其原生exit code **UNKNOWN**，不补造native0/1；旧`active_session.json`仅保留了早先约20秒的RUNNING观察，不能据此再次轮询或启动同入口。远端owner已发布STOP，独立探针核对owner、venv launcher、PowerShell wrapper及stage三身份，共六个创建身份全部退出。

风险phase的RNG恢复断言在计数断言之后，因此未执行到成功见证；finally代码不能替代见证。此次及此前失败neural最终host RNG/flags全部保持UNKNOWN。三模型参数/缓冲前后摘要一致不是host RNG/flags恢复，也不据此认证whole runtime admission。

owner累计研究1939.282000000123秒、评价1674.392000000109秒。随后退出探针保守1秒、44分片读回实际2.561999999999898秒、首次小日志下载保守2秒、时间戳元数据探针保守2秒，当前累计：

- 研究 **1946.8440000001228 / 7200**，余 **5253.155999999877**；
- 评价 **1681.9540000001089 / 4200**，余 **2518.045999999891**；
- 材料/转传 **630.5411792116647 / 900**，继续累计，不新授900；
- SETUP余 **46.26503038398175**秒，按首份复制capture的mtime＋2与本次owner创建UTC作保守扣除，并扣后置观察；只复制阶段余 **453.15599999987705**秒，风险阶段余 **301.843999999959**秒，后两者保守扣整个owner及后置观察；CPU输入120、评分900、其它原阶段及清理继续由原总截止夹取。

原raw float、SHA、STOP、claim、所有106份源及部分输出保持。旧3小时余额不参与本研究。所有声明旧/新family和partial合计32GiB，RSS16GiB、CUDA10/11GiB、checkpoint3GiB及更严评价子限不扩。

## 完整仅CPU接续交付

新交付三源：`c010_matched_exposure_metrics_only_scope_v3.py`、`c010_matched_exposure_metrics_only_once_lan_v3.py`、`c010_matched_exposure_metrics_only_cpu_entry_v3.py`；106原源保持，合计109绑定。新根为`logs/c010_matched_exposure_metrics_only_real_LAN_20261108_once_v3`。其worker禁止Torch导入，IO移除全部checkpoint读取授权，不可达模型、优化器、反向、采样器或风险前向；只用NumPy构造原评分输入。

原当前all30逐SHA原字节携入并解锁后，读取本次STOP及44个绑定风险分片，按原RiskWriter完整重建index、原完整九项风险summary和新来源receipt。风险值不重算，原字段raw24512与明确携入256并存，receipt的`phase_RNG_restored=null`，注明源神经运行未知。当前worker前向/更新/生成/风险均0，比较计数24768明确只是携入来源总数。

原评分输入组装方法、20个物理producer、原JSON消费者、五核心与全部2890成本数学保持。评分方法仅将“新风险完成”状态准入字符串换为明确“完整风险标量复用”，计数/运算/质量门不变；不伪造原风险phase恢复true。原JSON消费者本身不把risk phase恢复当动作数值质量判定；新结果仍不认证neural runtime。当前CPU角色单独核验Python/NumPy RNG与NumPy错误flags恢复及21个CPU自然退出，不回填任何历史未知。

必要定向控制：原生第一actor通过6项新控制——checkpoint读授权移除与45个风险输入门、外源拒绝、零神经能力/递减时间、11,136假标量完整携入、24512/256/24768及UNKNOWN分列、篡改字节拒绝；随后fixture误把两次动态编译的函数自绑定对象身份当成数学差异而STOP。原输出和原生1/创建身份退出保留，不声称整套PASS。接续仅验证未运行4项：排除未被运算引用的编译器自绑定并逐code/常量证明仅状态字符串变更、真实STOP来源/累计时钟正例与赠还1秒反例、无Torch/NumPy或新研究根，原生0/身份退出。未重做假11,136行携入或旧控制。PowerShell只解析，原生0/身份退出，未启动研究。以上均非动作质量证据。

## 唯一下一步

冻结合同/授权/准入/来源在`logs/c010_matched_exposure_metrics_only_CPU_20261108_v3/`，新远端root和launcher claim尚未创建，本真实失败轮没有第二次研究激活。下一独立研究轮直接一次执行：

`.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Continue-Matched-Exposure-CPU-Metrics-v3.py`

若新claim/session已存在则只续接。仅传三新源、五小控制JSON及launch脚本；不运行任何旧Run/Continue、训练、生成、风险或smoke，不重装/大迁移，不问人工开始口令。该入口完成同一次研究剩余完整CPU评价后，核对当前角色状态、21 CPU自然退出、E9及两端点SHA和全部新创建身份退出，再汇总六个原始signed对比、15核心/8670成本及风险全部收益退化。

当前已降低“风险是否实跑完成/是否需要重算”的不确定性：真实512前向和全行持久化已认证，只需复用。尚未得出曝光干预的完整动作质量和六项因果结论。自然度NOT_MEASURED、协调NOT_ESTABLISHED、独立确认/人群泛化未建立。NO_GO按科学负结果保留，不调门、自动加训或改默认推理。

主要证据：v2本机目录`remote_owner_result.json`、`stop_direct/evaluation/fixed_risk/STOP.json`、`independent_final_exit_readback.json`、`complete_risk_scoring_handoff.json`；v3目录`definition.json`、`preparation.json`、`admission_result.json`、`CPU_control_result.json`、`CPU_resumed_control_result.json`和`PS_parse_result.json`。
