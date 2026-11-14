# 真实加载端代码校验修复

日期：2026-10-13；E-239；D-193；R-2026-10-13-082。

按真实正常路径优先的方法，将Gate代码对象比较改为包含16字段、精确类型递归常量的内容比较。保留canonical模块、函数globals、私有对象身份、零前向及资源停止约束。旧E238授权前失败与所有旧源码保持；新版本仅修比较器及一致的版本指针。

真实加载Gate3、outer20、parent20、worker20、bootstrap20源码，调用四个实际Gate验权函数，全部返回正常；检查25个真实Gate函数，mock callbacks=0，未签发令牌、未加载模型或GPU。原件：[正常加载回执](../../logs/e239_stable_native_loader_cpu_20261013/real_loader_receipt_v1.json)。

为保持原入口合同，保留的54项及12项IO检查各执行一次全部通过，没有新增模拟异常套件。实际producer暂存和四reader元数据返回正常。原件：[实际CPU结果](../../logs/e239_stable_native_loader_cpu_20261013/actual_outcome_v1.json)。这些既有检查仍含模拟资源，不作为模型或物理停止正例。

82份当轮源码绑定，Native静态合同仍另计；H1206历史raw/id5与正式正文不变。原900/240/270秒、2秒cleanup、source128/1MiB/16MiB、Native32MiB加1MiB保留不变。

本轮使用作者自检与确定性raw核验，independent_review=false，不冒称非作者独立复核。归档是进入一次有界零前向模型初始化的工程前提，不是GPU成本、质量或梯度科学结果。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。

