# C-010 结果与讨论 v233：理想归一化暖Acc代价中，归一化项大于直接形状项

2026-11-11，触发UTC2026-11-10T19:08:14.755Z。接续[v232](2026-11-11-c010-results-discussion-draft-v232.md)。**在原固定λ/r及理想实数表示梯度方向下，两种暖Acc代价均正，归一化项严格大于直接S项，Htrue；归一化份额区间[.6324426263165176,.6324528837528268]。** 该63.244%–63.245%仅是理想一阶代数的比例，不是实际FP32有限因果份额。

## 定义与证书

A、S、W沿用旧表示FP32向量，A/S/W身份与Gram及固定组合元数据精确绑定。λ=.017539706719236、r=.002073672602416671均是旧关闭试验存值，没有新选择。令a=||A||，v=||A+λS||，则组合对单Acc的理想暖Acc一阶损失差为r·AW/a−r·(AW+λSW)/v。形式多项式恒等式把它分为N=r·AW·(1/a−1/v)与D=−r·λSW/v。N来自归一化稀释有利A投影，D来自直接负S·W投影。

| 量 | Float认证区间 |
| --- | --- |
| a | [18.927596325970583,18.927596641088073] |
| v | [18.9958974584103,18.995897807203804] |
| N：归一化项 | [.00016235682065441603,.00016235840395702777] |
| D：直接S项 | [.00009435543116366602,.00009435550794359338] |
| N+D | [.000256712251818082,.0002567139119006212] |

v下界严格大于a上界，因此N>0；SW严格负使D>0；N下界大于D上界。独立80Decimal同意。normV²用AA+2λAS+λ²SS的有向带符号区间；两norm的Float及Decimal sqrt上下界分别经exactFraction平方校验，Decimal sqrt后next_minus/next_plus，不假设sqrt服从有向舍入。精确负号copy_negate避免默认精度截断。两种等价求和/差形式只要求区间相交，不强制依赖性不同的区间相等。5有理角色例含λ=0、两种主导、相等正贡献和错误SW符号拒绝；另有形式多项式恒等式。

[两贡献及全部结果](../../logs/c010_warm_penalty_JSON_CPU_20261111_v1/readback/result.json)、[两norm](../../logs/c010_warm_penalty_JSON_CPU_20261111_v1/readback/norm_combo.json)、[和差恒等式](../../logs/c010_warm_penalty_JSON_CPU_20261111_v1/readback/sum_contrast_certificate.json)。

## 与已存有限差异的联系和边界

旧单Acc暖loss_acc_rec=.3339576721191406，旧组合=.3341858685016632，实际成对增加.0002281963825225830078125。独立理想contrast区间[.00025671075486519834,.0002567154088534696]，observed−ideal在[−.000028519026330886628,−.000028514372342615306]。

减少的不确定性是：暖Acc相对退化不能仅由直接负S·W的未归一化项解释，在理想归一化模型里，归一化项反而占更大份额。该理想模型同时与已存有限差异有明确小缺口。实际FP32位移·W未测，旧代码逐坐标FP64乘加与组合范数舍入未认证，真实网络/AD/前向、有限非线性或路径因素仍可混入剩余差；不能称为曲率或实际因果比例。

旧组合/单Acc候选继续关闭，完整32UP42rawUP2cosDOWN以及成对42UP12cosDOWN等全部成本保留，理想正贡献不使它们变为联合改善。I/AT负结果/v5、自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN与所有旧STOP未知计数不回填。0新模型/参数向量/候选/训练，不改默认推理。

## 全部代价和恢复

2norm证书、2贡献证书、1和差、1保存有限比较、5有理角色、1多项式恒等式；模型/数组/数值模块/AD/FK/FD/solver/向量/候选/训练均0。四审查/25source8dependency8gate负fixture。新CPU30whole24worker6exitsoft20forecast8，实际whole3.312/worker0.984/独立退出1.203秒。源准备wall157.984秒含pin/noactive1.641秒不重复相加；传输/preflight2.688秒另计，后续本机协调发布未全计时且非零，无本地科学内核。

输入214411B，18输出19893B；RSSpeak/final25735168B，worker family18846499661/外部18846241248B分列。原CPU1/RSS256MiB/input2output2单1MiB/family32GiB/freeRAM16/disk48GiB守门保持；PythonRNG未变、无数值模块、最终资源PASS/typed恢复一次发布/native双0/noalive18SHA，7738旧绑定保持。数据/权重/SHA/STOP/claim及用户改动保留，无Git提交推送。[范围](../../logs/c010_warm_penalty_complete_JSON_20261111_v1/warm_penalty_decomposition_scope.json)、[账本](../../logs/c010_warm_penalty_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_warm_penalty_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`CLOSED_FP32_STEP_WARM_ACC_TANGENT_ATTRIBUTION_NO_INSTALL`：补上从理想方向到已关闭实际FP32位移之间的缺失观测。按原精确源码及旧scalar常量只重建两个既存−端点的CPU虚拟G状态，必须逐臂匹配旧delta SHA/norm，不装入模型、不做候选前向、不写向量、不重新准入。A/S/W重算作旧SHA精确控制；首次测两旧位移与其差对W的3个一般64×32内积证书。

3个Float64差阵先验证为FP32源的精确差：零或安全指数差≤28，最多1024异常坐标用Fraction逐个核验，超限或不符STOP；内积界须包含FP64乘法舍入，不能沿用“FP32乘积在FP64精确”的假设。与旧理想contrast和实际有限差比较，仍不把剩余差归因曲率。3VJP/3新dot、2native2full9/FK2Torch2、0新参数候选/安装/训练，拟新180whole150worker15exit/原资源；当前未发预算未启动，无余额继承，旧闭候选和全部成本未知保持。[完整唯一下一单元](../../logs/c010_warm_penalty_complete_JSON_20261111_v1/next_single_unit.json)。
