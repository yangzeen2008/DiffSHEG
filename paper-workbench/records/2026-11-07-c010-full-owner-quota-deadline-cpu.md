# C-010 完整owner的共享额度与发行截止保护：CPU准备

2026-11-07。本轮只落实完整owner中的共享额度／绝对截止这一必要子步骤。没有启动owner或研究worker，没有发行身份／claim／grant，没有读取权重、数组或封存输出，没有Torch／NumPy／GPU查询；真实更新、生成和评分均为0。完整运行入口和完成验收仍未完成，不能启动正式对照。

新增 `assets/c010_antithetic_full_owner_controls_v1.py`。一个FamilyQuota实例跨I、AT和独立评价子树，统计当前family的全部文件名字节；不再把每组local budget或评价子限误当作共享32 GiB保护。单tar及partial仍限3 GiB，超出则保留失败样本并终止，不可通过下一次较小扫描“恢复”。旧评价更严的非checkpoint／cache／日志／风险及决定子限保持。

扫描只访问当前family的文件元数据，不扫描整个工作区、不读取载荷；限制遍历深度32和条目65536。拒绝reparse／symlink及无法取得真实文件身份的情况。原OwnedOutput独占发布会短暂同时存在final与.partial两个hardlink名称：只允许同inode的精确发布对，两个名称仍保守地各计一次；其它或额外hardlink拒绝。此保护是观察后STOP，不是磁盘分区、空间预留或绝对避免native瞬时超额的保证。

监控适配只在原StageSupervisor的try块入口加入当前role合同／nonce／owner起点绑定和已发行deadline夹取，并将原owned_bytes接到同一个FamilyQuota。原登记、创建身份、全树RSS16 GiB、CUDA10／11 GiB、60秒遥测、STOP、定向清理与退出代码AST保持。训练从原发行stage_started计2700秒，评价从原worker_active_started计4200秒；均夹owner的10800秒及清理保留，监控启动较晚不能重新授时。

8组新增控制覆盖三子树共同计数、33 GiB声明触发32 GiB STOP、单文件3 GiB上限、同实例跨三阶段、迟启动监控不续时、合同变更拒绝、worker子根不能替代family根、临时发布hardlink。只有极小CPU控制文本和hardlink是真实文件；大文件大小、进程、身份、时钟和退出均为合成对象，不是实际训练计数或真实进程退出证明。

首个fixture在第8组“第三个hardlink应拒绝”的断言STOP，已保留源码及回执。现场元数据定位到Windows Python3.9的DirEntry.stat返回inode／nlink／device均为0，而同文件Path.lstat返回真实共同inode和nlink=3。生产扫描已改用不跟随链接的Path.lstat，并要求有效身份字段。只执行受影响的真实元数据扫描增量：三子树7字节、合法双名称保守计数、第三hardlink终止及不可重试均通过。前7组完成仍只是初次traceback之前的控制流证据，没有伪造完整PASS，也没有重跑这些未受影响的监控／纯额度控制。原context／CPU角色／训练作用域或模型smoke均未重跑。

旧56份运行源码和原元数据保持，新模块加入后为57份候选运行来源；两个新fixture及只导入声明的旧合成进程helper另存绑定。真实完整root仍不存在，无研究进程在执行。

本轮减少了两个工程不确定性：跨组总量保护不再依赖局部额度；监控晚接不能吞掉已消耗时间。它没有提供新的FM质量或训练充分性证据，也未完成整轮owner的实际运行验证。

下一只接完整owner／worker入口和登记、训练与隔离评价的bootstrap／遥测适配、当前端点／closure与原生完成／恢复／文件SHA／创建身份退出绑定，再做新增必要集成。共享额度及截止模块已准备，不再单独重复这些研究或旧smoke。保持原各五轮／755更新、训练6020前向和VJP／1510更新、评价24768前向、五核心与2890成本门、10800秒；全部具体工件和准入齐全后，正式对照仍需明确启动授权。有条件训练许可保持，不恢复永久禁训。

证据：[准备合同及剩余入口](../../logs/c010_antithetic_full_owner_controls_CPU_20261107_v1/plan_v1.json) · [57候选来源](../../logs/c010_antithetic_full_owner_controls_CPU_20261107_v1/preserved_bindings_v1.json) · [控制证据边界](../../logs/c010_antithetic_full_owner_controls_CPU_20261107_v1/control_summary_v1.json) · [初次CPU停止与实际元数据差异](../../logs/c010_antithetic_full_owner_controls_CPU_20261107_v1/CPU_STOP_v1.json) · [仅受影响的真实元数据增量](../../logs/c010_antithetic_full_owner_metadata_delta_CPU_20261107_v1/result_v1.json)
