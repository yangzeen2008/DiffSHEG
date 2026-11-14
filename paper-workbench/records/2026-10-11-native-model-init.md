# 原生模型初始化首次超时及文件身份检查修复准备

日期：2026-10-11；实验：E-200；决策：D-153；记录：R-2026-10-11-042。

本轮接通了同一原生worker的窄模型初始化入口，但唯一现场尝试在原240秒期限到达后失败。外层总观察240.401683秒；父端记录240.0114392秒。两个Job均清空并checked关闭，原parent/worker的held Popen/native句柄均核实退出码2并物理关闭。没有worker_done终态文件，因此模型加载、GPU查询、encoder、真实输入数组解码、前向计数及worker QUERY finally均为UNOBSERVED，不能由ready、低RSS或源码设计补成成功。

原控制FAIL和本次实际FAIL完整保留，没有延长期限或重复原生启动。新增的CPU元数据去重原型只用于下一版本的准备；它尚未接入本次冻结执行器。

## 已实现的入口

- [bootstrap v2](../../assets/development_sampling_native_model_init_bootstrap_v2.py)、[parent v2](../../assets/development_sampling_native_model_init_parent_v2.py)和[worker v2](../../assets/development_sampling_native_model_init_worker_v2.py)约束同一出生、同一owner QPC、同一Job和固定request/ready文件。状态设计为TARGET_QUERY_ONLY→MODEL_INIT_ONLY→CLOSED，历史PASS不能直接签发新的现场权限。
- [窄准入](../../assets/development_sampling_model_init_admission_v2.py)关联原16份材料、固定设备UUID、模型输入卡及原源码；[实际Monitor](../../assets/development_sampling_actual_model_monitor_v2.py)与[目标GPU查询](../../assets/development_sampling_native_gpu_target_v2.py)设计为进程内固定绝对路径NVML调用、原资源观察和所属清理。NVML初始化后，即使后续guard失败也必须进入shutdown清理；这里描述实现要求，没有实际GPU成功回执。
- [源绑定后端](../../assets/development_sampling_source_bound_model_init_backend_v2.py)使用[精确源码加载器](../../assets/development_sampling_inference_source_loader_v3.py)的9个原文件、6个叶模块和3个路径空壳，设计上保持E9原加载和bank操作、encoder完整SHA、strict load、eval、requires_grad=False、grads=None、RK4/50与关闭后处理。真实field hook始终拒绝前向，窄入口授权额度为0；实际观察到的前向计数仍是未知。
- [驱动](../../assets/probe_development_sampling_native_model_init_v2.py)保留原900秒/10000 calls/2GiB allocated/8GiB RSS/32MiB export预算，并收窄为240秒初始化、4GiB RSS、0 field；外层独立270秒watchdog，清理等待共用首次入口起的2秒期限。未签发完整采样、reference、科学Journal或训练权限。

## 原控制失败和新版本的不同有效覆盖

首版冻结83份源码后，唯一20项CPU检查为19 PASS、1 FAIL；未启动native。失败来自AST测试把encoder传入monitor.action的self.model.eval绑定方法误要求成嵌套调用，原源码操作顺序与主加载AST并未由此被证明错误。[原失败回执](../../logs/e200_native_model_init_20261011/control_receipt_v1.json)、[原日志](../../logs/e200_native_model_init_20261011/controls_stderr_v1.txt)与首版全部原字节保持。

新namespace冻结93份源码1,941,113字节，9份执行链源码迁移到新namespace，其中7份仅机械映射，bootstrap和driver另增加原19+新1聚合及原FAIL保全门；以[一个新AST检查](../../tests/regression/development_sampling_model_init_eval_v2_checks.py)补准确的eval调用约定。原19项保存PASS及唯一新项PASS组成20个不同有效检查；新项内部计时0.0482646秒，不重跑原19项。新版本仍明确绑定原整套FAIL，不把它改写成20/20现场通过。

## 唯一实际观察

| 项目 | 保存事实及范围 |
|---|---|
| 现场终态 | FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT；外层3条错误、父端2条期限错误保持 |
| 启动次数 | parent、worker、外层watchdog Job、内层NativeJob各1次；无自动重试 |
| 原时限 | 初始化240秒、外层270秒；原owner QPC不续期 |
| 时长 | 外层240.401683秒；parent 240.0114392秒，包含执行及终态观察 |
| 所属树RSS轮询峰 | 外层55,283,712字节（52.722MiB）；worker 28,258,304字节（26.949MiB），不是模型内存或GPU成本 |
| request/ready | 原request 48,520字节；ready 151,268字节。只确认初始注册、QUERY和前置身份快照 |
| 退出与清理 | 原parent/worker退出码2；两份held Popen/native关闭均保存8阶段及关闭后invalid-handle 6；Job652/592空且checked关闭；内层备用process.kill进入0次 |
| worker终态 | worker_done缺失；QUERY finally/显式CloseHandle、NVML、模型、encoder、bank解码及实际forward计数UNOBSERVED |
| 历史保全 | 6,792份、2,228,440,597字节raw SHA保持；冻结93源和原8运行库4,867,917字节保持 |
| 正文与科学状态 | 正文88,504字节及原SHA保持；quality=NOT_EVALUATED、formal margin=NOT_SET、旧VJP FAIL/完整梯度0/2、训练NO_GO保持 |

父进程硬停止发生在初始化期限失败后的所属清理路径，不是新增不响应STOP的实验案例。API、轮询和落盘没有OS硬实时保证；观测240.402秒不能称为精确240秒结束。worker被结束后，进程退出不补造其finally、CUDA释放或模型关闭成功。

## 文件身份检查的CPU核查

原bootstrap的每次guard遍历93份源和8份运行库；对每个文件重复lstat所有祖先目录，再核对原身份。raw材料分块读前后也会触发guard。相同目录的重复检查可能拖慢读取；本次没有阶段日志，不能据此唯一定位240秒现场停滞点。

新增[纯元数据原型](../../assets/development_sampling_identity_pass_v1.py)只在同一轮内复用已观察的目录，每个文件仍进行两次plain/身份检查，原source五字段和runtime四字段不减。下一轮重新观察全部目录；schema和路径声明在IO前验证，原SHA仍须独立核验。它不读取科学数组、不签发任何执行权限，也不构成原子文件系统快照或完整框架/DLL/ABI闭包。

一次新CPU补充检查及同一批93+8文件的原/新单轮元数据比较，见[离线驱动](../../logs/e200_native_model_init_v2_20261011/probe_identity_pass_cpu_v1.py)、[新检查](../../tests/regression/development_sampling_identity_pass_v1_checks.py)、[源码复核](../../logs/e200_native_model_init_v2_20261011/identity_pass_source_review_v1.json)及[唯一CPU回执](../../logs/e200_native_model_init_v2_20261011/identity_pass_cpu_receipt_v1.json)。该补充项发生在原生FAIL之后，不加入先前20项准入覆盖，不替代新鲜现场验证。

唯一新检查PASS，失败/错误/跳过0，日志内部0.317秒。临时93+8文件夹具核对当轮目录去重、跨轮重新观察、两次文件身份检查、source/runtime漂移、模拟reparse及非法schema先于IO拒绝；夹具内部多轮是该一个测试的断言范围，不是重复现场启动。

对原冻结93源及8运行库各比较一次：原逻辑635次lstat（202次文件、433次目录），新逻辑223次（202次文件、21个目录各1次），减少412次；两者同样覆盖122个不同路径，检查前后源及运行库raw绑定保持。单轮CPU耗时分别0.0200193和0.0107019秒，只作这次文件系统观察，不建立时延分布或GPU提速比。旧逻辑通过原bootstrap AST提取require、identity、_identity_checks三个纯元数据函数执行；没有import原native bootstrap、执行QPC/Job检查、读取科学数组或调用模型。新原型和本次补充CPU驱动均在原冻结93源之外，没有改变失败现场执行字节。

## 复核、归档及论文关系

- [新冻结协议](../../logs/e200_native_model_init_v2_20261011/protocol_v1.json)、[源码同行复核](../../logs/e200_native_model_init_v2_20261011/source_peer_review_v1.json)、[原19+新1控制回执](../../logs/e200_native_model_init_v2_20261011/control_receipt_v1.json)
- [实际FAIL](../../logs/e200_native_model_init_v2_20261011/actual_outcome_v1.json)、[parent回执](../../logs/e200_native_model_init_v2_20261011/parent_receipt_v1.json)、[ready](../../logs/e200_native_model_init_v2_20261011/worker_ready_v1.json)、[保存事实离线复核](../../logs/e200_native_model_init_v2_20261011/actual_independent_review_v1.json)
- [行政helper](../../logs/e200_native_model_init_v2_20261011/seal_documentation_v1.py)及[归档目录](../../logs/e200_native_model_init_v2_20261011)：唯一工作台check、八份文档独立复核和最终失败归档分别保存为documentation_workbench_check_v1.json、documentation_independent_review_v1.json、final_receipt_v1.json。行政路径不重跑控制、原生现场或模型。

实际保存事实的复核者参与后端及其控制实现，明确披露身份；其离线审PASS只核实本次FAIL、原材料保全和原句柄清理，不表示独立认证自己编写的测试。源码及文档复核者未参与本轮新执行器、元数据原型或root文档编写；旧Mon7/J4自有适配只核冻结字节。行政helper由本轮原生actor及聚合门作者实施，另行独立审查；原首版unused helper保持。

本轮对论文的直接贡献是暴露实际初始化的执行断点，并保证失败任务不进入采样成本或质量统计。没有生成新动作，没有新增25/50步成本、质量、自然度、梯度等价或训练准入结果，正文及科学图保持。E199资源停止支线已经收束；当前应集中解决模型入口，不继续扩展停止测试。

下一项将CPU去重原型接入一个新冻结版本，补有界阶段检查点以区分材料读取、framework导入、GPU查询与模型加载；保持同一240秒/0 forward预算，取得新鲜初始化和清理正例后，再接完整50步reference、科学Journal/coordinator及独立issuer。不能复用本次ready或旧E184 PASS续期，也不能将本次失败归档称作初始化完成。
