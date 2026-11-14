# 推理源码逐文件加载与真实后端接线

日期：2026-10-11；实验：E-196；决策：D-149；记录：R-2026-10-11-038。

本轮补齐实际推理执行前的源码约束。原冷后端虽核对9份文件的SHA，包的搜索路径仍开放整个项目目录，Python也可能使用已有pyc。新加载器从原文件捕获原始字节，只允许6个指定叶模块执行；3份初始化文件仍绑定原文件身份和SHA，但由空搜索路径的包壳代替执行。新冷后端及full v3工厂已接线，真实GPU准入尚未签发。

## 实现与验证

- [逐文件加载器](../../assets/development_sampling_inference_source_loader_v1.py)：原文件类型、祖先路径、大小、inode、时间戳和SHA前后复验；使用捕获字节compile，不读取pyc；保留拒绝未绑定项目模块的Finder。
- [源码绑定冷后端](../../assets/development_sampling_source_bound_cold_backend_v1.py)：继承原v7的其他方法。初始化只增加入口权限/原ROOT检查和源码捕获，并替换一处推理模块导入调用；其余初始化AST与原版本一致。
- [full v3工厂](../../assets/development_sampling_full_backend_v3.py)：材料前后复验，保持原权限对象，复用full v2的执行和已知引用清理。首次初始化异常保留原对象，清理异常另记为secondary，不重试。
- [一次性检查驱动](../../assets/probe_development_sampling_inference_loader_v1.py)与[26项新检查](../../tests/regression/development_sampling_inference_source_loader_v1_checks.py)：默认describe不导入框架或模型；控制和原源码捕获各只允许一次。

| 项目 | 本轮实际结果 |
|---|---|
| 新CPU控制 | 26/26 PASS；失败、错误、跳过均0；内部计时2.0648804秒 |
| 当前原始推理源码 | 9份、92,193字节，原文件身份及SHA一致；实际项目模块执行0 |
| 允许执行的叶模块 | models.transformer、models.flow_matching、datasets.rotation_converter、utils.motion_metrics、utils.rotation_repair、utils.prefix_conditioning |
| 绑定但不执行的初始化文件 | models、datasets、utils共3份；utils原初始化文件为空，使用单独的原身份记录 |
| 本轮冻结源码 | 28份：27份正字节文件及唯一0字节初始化文件 |
| 保留历史 | 6,607份、336,944,200字节；原E195最终回执及29份源码快照保留 |
| 正文 | article/thesis_draft.md原88,504字节不变；SHA256为35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a |
| 本轮执行范围 | 1个普通Python控制进程；真实native Job、GPU、模型调用、优化器更新均0；科学数组及checkpoint解码0 |

控制使用临时目录的假叶模块，验证合法时间戳pyc不会替代原源码；同字节换inode、修改元数据、reparse路径、未绑定模块、reload、重复使用与fixture重框架导入均拒绝。Finder及fixture导入包装器记录第一次拒绝；即使叶模块捕获拒绝异常，也不能登记成功或继续执行新叶模块。

未捕获的源异常保持原对象；源码已捕获的拒绝只保留首个错误类型/消息事实，后续终态抛出新的加载错误，不宣称恢复那个已捕获对象。测试结束时清理自己的临时命名空间；实际worker保持Finder直到退出，没有公开close或重试入口。本实现约束项目源码导入，不是防恶意Python代码或monkeypatch的沙箱。

真实入口先经过canonical v3权限检查；dict、bool、object.__new__伪对象及fixture在回调、文件读取或框架导入前拒绝。非当前ROOT的临时目录即使SHA相同也不能取得实际权限。未来live issuer必须对已经消费的权限做幂等校验，并返回原稳定权限对象，不能再次消费或续期；原源码inode快照与live capability的关联仍待接通。

## 证据与复核范围

- [冻结协议](../../logs/e196_inference_source_loader_20261011/protocol_v1.json)
- [源码同行审查](../../logs/e196_inference_source_loader_20261011/source_peer_review_v1.json)
- [唯一控制回执](../../logs/e196_inference_source_loader_20261011/control_receipt_v1.json)
- [唯一原源码捕获](../../logs/e196_inference_source_loader_20261011/actual_source_custody_v1.json)
- [实际文件与历史独立复核](../../logs/e196_inference_source_loader_20261011/actual_independent_review_v1.json)

冷后端/full工厂作者独立审查加载器与根驱动；加载器作者不作为自身实现的独立审查者。根代理及控制作者核对冷后端AST与工厂复用规则。控制作者在实际结果复核中核对保存的26项输出、一次性消费记录、28份原源码、9份捕获行及完整历史原字节；这是保存证据的离线关联，不能回溯证明执行时未观察到的现场。文档另由非文档作者复核，并披露其加载器作者身份。

## 与论文的关系及下一步

这一步使后续25/50步对照能指向明确的项目源码字节，避免同名未绑定文件或缓存源码改变实际执行内容。本轮只核验6个叶模块的静态项目导入边及9份原文件，没有导入Torch/NumPy/真实模型，不宣称框架、DLL或ABI完整闭包，也没有新的质量、GPU成本、加速比或梯度结果。

下一步接通fresh六阶段proof及final seal、native worker材料权限、actual Monitor/Journal、真实coordinator和独立完整50步reference issuer，再进行有界零更新GPU执行。当前v3 issuer及完整入口仍拒绝实际运行；旧E184/E195记录不授予本轮GPU权限。未重复E195完整CPU调度。

质量保持NOT_EVALUATED，formal margin保持NOT_SET，旧VJP FAIL及完整梯度0/2保持，训练准入NO_GO。默认推理链和论文正文未改。上一项实测见[原生CPU完整参考调度](2026-10-11-native-cpu-full-reference.md)。
