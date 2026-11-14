# C-010：新产物训练IO与配额策略已实现，尚未安装或接入运行器

接续[新端点固定风险静态接线](2026-11-02-c010-auxiliary-bundle-fixed-risk-wiring.md)，本轮只实现[独立IO策略及有界writer](../../assets/c010_owned_training_io_v1.py)和[元数据准备器](../../assets/prepare_c010_owned_training_io_v1.py)。没有安装审计钩子、打开研究载荷、写真checkpoint/动作/RNG，或运行模型、训练、采样、评分及新旧测试。

原assets/c010_owned_dependency_io_v1.py保持原SHA，仍是旧零更新入口的只读研究载荷策略。新类继承它的进程内缓存路由，但覆盖自己的读写审计；没有修改旧类或放宽旧v4入口。

## 精确路径、角色与发布

静态枚举412个固定文件槽位，不按“.npz/.tar可以写”给整个目录放行：

- 两臂各e010–e014，共十个最终tar、十个partial和十个绑定真实worker PID的partial.tmp槽位、十个RNG旁件。只允许tmp→partial→tar的原子链，禁止直接打开最终tar写入、覆盖或删除；同一时刻只允许一个检查点序列化事务。失败保留暂存，不自动续写或重试。
- 固定十例×三轨的30份capture及回执、30份评分NPZ及元数据、30份指标JSON和各自日志；物理评分子进程只能写被分配的一份指标包。
- 固定风险最多44份row分片及其index/summary/completion/STOP；联合质量三个比较的成本/退化分片各最多12份，另有index和状态JSON。
- 原53份归档源码、固定根目录/臂恢复回执、owner控制文件及日志。最终发布文件只读，正文不允许通过链接、任意rename或删除逃逸。

缓存/temporary是单独受限的例外：只在本次新根内允许非研究载荷临时文件，单文件16 MiB、合计512 MiB；含NPY/NPZ/TAR等载荷后缀链仍禁止。所有目录/文件盘点拒绝符号链接、reparse point及多链接文件，树深最多16、文件最多4096。-B必需；归档模块导入可能发起的__pycache__读探测仅在对应pyc不存在时放行，不允许生成或读取本次根中的字节码文件。

owner、worker、单例physical_scorer和decision_consumer有不同写权限。安装时需要真实输出根、实际worker PID、原owner祖先/创建时间、当前进程身份、角色、协议SHA与nonce环境匹配；当前这些运行字段均未发放。子进程attach必须由owner确认已有目录盘点，并验证生成manifest及30份capture绑定后解锁生成后的读写权限。这里的身份检查是本程序的可信调用契约，不是第三方生产者或操作系统身份认证。

父checkpoint、原统计数组、已冻结输入包/源码archive及训练cache保持只读；训练树仅worker读取。dev标签及风险训练包、固定风险/评分产物在全部30份生成文件绑定成立后才解锁。原归档LMDB读取路径使用readonly=True、lock=False的源码已核对，本轮未打开LMDB或证明任意原生调用的只读隔离。

## 配额与实际保障范围

| 类别 | 原协议边界或新分项约束 |
|---|---:|
| 单次总输出 / 非checkpoint部分 | 24 GiB / 2 GiB |
| 单份完整checkpoint或序列化暂存 | 2 GiB |
| RNG、JSON、capture与评分NPZ单文件 | 1 MiB |
| 全部日志合计 | 64 MiB |
| 依赖缓存＋temporary | 512 MiB |
| 固定风险 / 联合判定子树 | 各32 MiB |
| 运行中磁盘空闲下限 | 16 GiB |

34个日志槽位的逐文件上限总和恰为64 MiB：events与worker stdout各16 MiB、30个指标日志各1 MiB、owner与判据stdout各1 MiB。没有把它误算成每份日志都可以独占64 MiB。

BoundedWriter按实际UTF-8/二进制字节及文件extent在每次write前检查，支持JSON/ZIP使用的write/seek/tell接口，异常时保留未完成文件；不向子进程导出无界fileno。普通创建只允许一次，日志仅追加。检查点事务先预留序列化槽位，再核对原子链结果及RNG；目录盘点核算实际字节、进程内未完成预留与分组上限，最多每两秒刷新，显式force可立即盘点。

**不能据此声称硬磁盘隔离或跨进程原子配额已经实现。** Python audit看不到每个原生库字节写入或继承FD的stdout；原生checkpoint只能在事务前预留、过程中依靠独立owner盘点、结束后复核，可能在盘点间隙超量。预留账本目前进程内有效，尚无跨进程共享broker。未来owner还必须持续盘点整个新根，并以有界管道泵收集stdout；原有raw writer/原生序列化不能因为策略源码存在就被算作已完全受控。

## 安装位置与本轮证据

策略要求owner先创建并绑定独占新根，在Torch/NumPy、归档依赖和模型导入之前安装，并在解释器启动前设置进程内缓存环境。现有Base.run目前自行建根且先导入数值库，尚没有这个早期接入点；本轮没有改旧后端/训练入口或冒充已接入。新owner/worker必须明确接上install、生成解锁、checkpoint_transaction、有界writer及定时inventory。缺少这些调用时，策略不会生效。

初次元数据导出因我把规则数量手算成512而触发断言停止；实际生成表是412条。失败发生在策略安装及真实产物操作之前。[失败源码与记录](../../logs/c010_owned_training_io_preparation_failure_CPU_20261102/failure_v1.json)已保留；仅修正元数据计数断言后再次导出，未改变写路径或配额，不是模型/训练/IO运行重试。

[禁用IO manifest](../../logs/c010_owned_training_io_CPU_20261102/disabled_training_IO_manifest_v1.json)和[新禁用接线规格](../../logs/c010_owned_training_io_CPU_20261102/disabled_training_IO_wiring_spec_v1.json)均保持execution/training/ready=false，输出根、writer PID和协议绑定尚为null。枚举表使用PID=1作为显式模板占位，不是实际writer或运行许可。[静态回读](../../logs/c010_owned_training_io_CPU_20261102/static_readback_v1.json)记录两源码编译、路径/数量/日志上限核对及旧只读规则不变。

实际install、审计钩子安装、有界writer、checkpoint事务、真实产物写入、研究载荷读取、模型/前向/VJP/更新、评分、新合成/旧套件测试全部0。仅做源码和规则表枚举，没有运行文件负测试，也没有取得动态IO/配额正确性证据。父点/旧结果绑定沿用既有元数据，不重新读取其载荷认证。旧代码、规格、v4和判据验收证据保持，无后台队列。[最终交接](../../logs/c010_owned_training_io_CPU_20261102/final_handoff_v1.json)。

## 下一唯一非训练项

只实现默认关闭的**完整owner/worker早期接线骨架**：连接新根/进程身份、数值导入前IO bootstrap、阶段/调用预算、周期目录盘点和stdout有界泵、停止/清理与回执，复用已有训练/风险/质量阶段代码。保持所有训练/执行开关关闭，不发放许可或启动命令，不实际拉起研究worker，不运行模型/前向/VJP/更新/采样/评分或读写研究载荷；旧零更新入口及研究不重跑。运行器骨架完成也不等于动态验收或训练准入。
