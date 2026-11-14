# 远端完整离线环境通过与白名单迁移续接

80包3535139275字节官方发布SHA（MMCV为已验官方源的私有纯Python构建）完成后，软件经本机LAN传输原生退出0；远端逐包完整SHA、离线安装、pip check均原生退出0。原offline_delivery_v1在平台探针最后CUDA归零断言STOP，旧controller/PS/日志与STOP全部保留。7本地软件身份与原v1的13远端/2本地身份独立按创建时间确认退出。没有模型加载、优化器构造/step、生成或评分。输入未迁移前失败，未读取all30标签内容。

直接原因已查明：PyTorch2.7官方文档明确cuBLAS工作区不会因普通empty_cache释放，需显式_clearCublasWorkspaces。新的受影响平台角色只加清理，不更改deterministic/TF32/矩阵数学或资源门。v2实际报告清理前67108864字节、清理后0，合成16元素矩阵/梯度、NumPy RNG与tensor序列化往返及固定版本/Blackwell sm120均通过。最高allocated67111936/reserved69206016字节，RSS982036480字节，远小于原限额。原生exit0，5个登记环境身份在外层独立回查均退出。它是平台算子验收，不是模型或质量结果。来源：https://docs.pytorch.org/docs/2.7/notes/cuda.html#cublas-workspaces。

v2复用已安装且版本逐项核验的83个软件发行项，未重装或重传大包。新独立工作根offline_delivery_v2；Deliver-Lan-Offline-v2.py会话18076、创建身份见active_session/delivery_claim_v2，当前environment PASS，正在同一原白名单输入的本机不透明SHA，然后原生SCP、远端完整SHA。只续接同一运行，失败不复用v1/v2 root或原样重试。准备7200秒仍从13:43:56.737Z起，研究10800秒另起且目前实耗0。

首次远端正式候选LAN v1未激活、源码和定义保持；LAN v2进一步仅处理已知平台兼容：
- 当前角色TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1恢复旧2.1省略参数时的torch.load默认，所有被读父点/新快照仍由原SHA/IO权限绑定。
- 官方2.7安装包Adam.__setstate__源码确认新增decoupled_weight_decay=False，而原2.1摘要没有该键。只在旧归档摘要输入中省略这个确切False元数据；原生Adam状态、参数、moments、step实现和全部损失/数学不变，True/0/None均拒绝。只用plain dict的最少CPU控制确认不改源对象，原完整训练port和已验V4 factory的code对象完全相同，仅私有backend构造挂载摘要适配；评价复用同一构造绑定。没有创建optimizer或做额外model smoke。
- 唯一训练代码读取根从本机C:/Users/yangz/.../Python39映射到远端已绑定F:/study/DiffSHEG/.lan-runtime/python3913，另一个venv根和其余训练数学/数据字段不改。原61来源保持并增加LAN v2两入口，共63绑定；原59科学源逐SHA保持。
- 正式定义、授权、源文件仍在传输完成后才发行到远端；新LAN once_v2根尚无claim，所有真实计数以之后当前owner/native回执为准，拿不到记null。

完整当前证据：wheel_manifest.json、offline_v1_exit_readback.json、remote_platform_result_v2.json、delivery_state_v2.json、remote_research_handoff_v2.json及control_parse_result_v2.json，均位于logs/c010_lan_offline_delivery_20261107_v1/。迁移对父点和数组只做授权的字节/SHA读取，不反序列化或语义访问标签；不要把model_reads=0字段误读成没有做不透明文件校验。科学质量证据增量0，不能以算子PASS或低资源占用宣称动作改善。
