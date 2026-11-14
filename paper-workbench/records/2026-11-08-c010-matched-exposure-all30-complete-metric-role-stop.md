# 同目标曝光：训练及all30完成，E9指标导入角色STOP，剩余评价接续就绪

本工作单元将一个具体权限故障定位到已认证E9指标的不透明导入，并交付同一研究剩余评价入口。两臂真实训练和当前30份预测已完成，完整质量结果及六个预注册物理对比尚未得出。没有重新训练、生成、评分或以CPU控制成功代替质量证据。

## 已实际发生的研究

- 原正式根：`logs/c010_matched_exposure_real_LAN_20261108_once_v1`。控制session42377原生退出1；原入口、claim、STOP、100份研究源及所有预测、部分评分输入保持。
- Expose88与Expose99各60微批、120训练前向、120 VJP、30次clip/Adam更新，Adam1510→1540；合计240训练前向/VJP、60认证更新。`possible_partial_step=false`。两臂都是完整九项及独立双噪声I估计器，I/AT只是进程槽名，不是新的I/AT估计器比较或九项/四项消融。
- 每臂四窗各240次逻辑曝光、共同6720背景行、固定update0030端点；四窗重叠不能当独立样本。两个训练角色实际host RNG、运行flags及NumPy错误flags恢复true。
- 当前生成新增16000前向，携入既有E9的8000，比较合计24000；30/30回执均60帧、cold_self_history、生成阶段label_payload_reads=0。停止后独立只按原始字节核对30个NPZ大小/SHA全部一致，没有解码数组或补采样。

## 直接STOP与证据边界

直接worker日志为`Role cannot write metrics/val_chain_00000_seed_1234_E9.json`。执行到原`install_current_E9_score_inputs`，worker按原字节复制E9评分输入与既有指标，但原IO只允许physical_scorer写指标。此时风险尚未调用；`fixed_risk`不存在、`metrics`目录为空，`scoring_inputs`只有第一份E9 NPZ及JSON。它是工程故障，不是联合质量门负结果。

原生新risk终态计数为null/缺失；另按直接控制流推导新risk调用0、新物理producer0，两种证据不能互换。生成阶段GT读取0，但all30后已不透明复制一份含target评分包并解析E9指标JSON，不能写成整个评价都没有标签读取。整个失败评价worker的最终host RNG/flags无成功terminal见证，保持`UNKNOWN_NO_SUCCESS_TERMINAL`；历史neural未知也保持，不用finally代码或未来新角色成功回填。

原owner末尾已在研究角色退出后完整读取E9及两个固定端点，均无final_readback_error：

| 文件 | 字节 | SHA256 |
|---|---:|---|
| E9 ckpt_e009.tar | 1878148394 | 7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9 |
| Expose88 update0030.tar | 1878156973 | 4e3abfcd557522fe0e0696fc7a6e5a98c0ca50269715fd863bfb88d9680fd23d |
| Expose99 update0030.tar | 1878156973 | c486558a1e16ed35b5a2d50e77ccaefd831b15f630cb156500bd9ddde68eff38 |

13个已登记远端创建身份及本地controller10368/1794122725.7195702均独立核对退出。先前被进程执行策略拒绝的只读观察器PID未留存，保留native1/脚本前失败，不伪造其独立退出见证；后续合规观察器和退出证据分别保存。不轮询已退出session，不重复读旧十个权重。

## 最小修复及受影响控制

新独立四源只接剩余评价，不改已执行100源、数学或质量门。`CarriedMetricIO`仅将十个明确E9指标输出改为worker的create_once不透明导入；每份输出必须匹配认证输入大小及SHA，且在当前all30逐SHA解锁后封口。新候选20份指标仍只准physical_scorer写，覆盖、重试、未知指标、checkpoint写及篡改字节继续拒绝。旧预测通过逐SHA原字节复制到新独占captures，携入24000的来源明确，新worker生成0，不再调用采样器或抽噪声。

实际安装RuntimeIO的假字节控制最初因fixture的save回调对顶层JSON重复mkdir根目录而STOP；生产`evaluation_json`已有parent!=root条件，不据此改生产逻辑。保留原actor输出、claim及未留存PID事实，不重做已发生的30假文件复制。接续只验证未运行项：11项PASS，原生0，actor及launcher按创建时间退出。假NPZ不是动作数组，结论仅为IO控制。

新元数据/时钟控制首次误读仅存在于远端的material_index路径而STOP，已留存native1/创建身份退出、0项已通过。v2改用已下载且与原绑定逐字节SHA一致的JSON，仅运行尚未执行14项：旧训练/当前生成family精确绑定、十E9与GT门、外源拒绝、累计deadline拒绝续时、SETUP及复制阶段余额、到期不续相、唯一生成dispatch AST替换及原CPU数学入口编译。原生0/创建身份退出。PowerShell仅Parser.ParseFile，原生0/身份退出，未执行launch。此前39项及本次11项均未重跑。以上25控制与解析不增加研究质量观测。

## 余额与独立接续

原owner实际1615.625秒，加退出探针保守1及只读SHA接续保守1：研究累计**1617.625/7200**，余**5582.375**；评价累计**1352.734999999986/4200**，余**2847.265000000014**。SETUP保守余**96.8572940826416**，GENERATE_ALL30保守余**782.375**，后者只做原字节复制；原risk600、score900、其余阶段及清理被原累计总截止夹取。材料/传输累计**626.0411792116647/900**，新小文件转传另加实际耗时，不重授900或7200。原float与推导口径保留。

冻结交付在`logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v1/`，包括definition、start_AUTHORIZED、admission、两份原始停止/退出证明及preparation。104绑定=原100+四新源；所有旧/新family及partial合计32GiB，不各给32。原RSS16GiB、CUDA allocated10/reserved11GiB、checkpoint3GiB、更严评价子限和启动/运行资源门保持。

唯一下一步：在后续独立研究轮执行`tools/lan-training-setup/Continue-Matched-Exposure-Risk-Metrics-v1.py`一次；若已有新claim/session则只续接。新正式根为`logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v1`，本失败轮尚未创建远端根、launcher claim或新研究角色。该入口只运行新增512风险前向、20物理producer及一次原JSON消费者；携入原E9风险256/3712行及十指标，完整比较仍24768前向/11136风险行/30指标。额外训练更新0，新增生成0，六个原始signed own-minus-other幅度/姿态对比、五核心及全部2890成本不改，不问人工开始口令。

终态需新角色实际RNG/flags、21 CPU自然退出、E9及两个端点SHA和所有新创建身份退出见证；旧失败worker未知永久保留。随后才报告六个原始对比、全部收益与退化及原联合判定。任何NO_GO是科学结果，不以工程修复名义放宽阈值或自动加训。当前只降低了剩余评价执行故障的不确定性，尚未降低主因/联合改善的实证不确定性。

证据：旧本机执行目录的`remote_owner_result.json`、`stop_direct_readback.json`、`independent_final_exit_readback.json`；新接续目录的`preparation.json`、`admission_result.json`、`io_control_STOP_v1.json`、`io_control_result_v2.json`、`metadata_control_result.json`、`metadata_control_result_v2.json`及`PS_parse_result.json`。原完整I/AT负结果与讨论v5保持。
