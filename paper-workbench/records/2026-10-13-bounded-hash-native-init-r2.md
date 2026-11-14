# 真实worker初始化通过、物理句柄关闭通过，父回执发布受限

日期：2026-10-13；E-246；D-200；R-2026-10-13-089。

当前真实worker终态PASS_NATIVE_MODEL_INIT_WORKER。E9 checkpoint encoder哈希为47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5，与原目标相同；552个参数张量、156042224元素，全部float32/cuda:0/eval、requires_grad=false、grad=None。完整模型初始及终态哈希、材料前后复核返回；forward_calls=0、optimizer_updates=0。没有采样、训练、质量评价或sealed输出读取。

材料捕获8.2112868秒、初始化前复核8.038627秒（E242为48.6888206/47.9283729秒）；encoder hash44.6596011秒、完整state hash55.599804秒、terminal hash37.6287525秒。backend_initialized160.7488421秒，outer201.8881328秒，原240/270秒期限未扩展。内部安全检查67842次，原算法/材料/SHA未改。此前超时位置已越过。

worker QUERY物理关闭通过；outer Job为空、checked CloseHandle成功，原Popen WaitForSingleObject=0，CPython Handle.closed=true，随后GetHandleInformation返回0/error6；关闭失败列表为空。新增同两秒期限信号等待返回0，未续期。backend owned refs已释放、模型weak ref不存活；不冒称单独CUDA reclamation已实测。

整体仍FAILED_BOUND_NATIVE_INIT_OPERATOR / FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT：parent正常路径末尾的完整诊断回执超过support.publish原2MiB上限，parent_receipt未写出，不能作为整体PASS。明确修复点为回执表示，不是模型哈希或资源停止。下一代采用有界无损压缩保存完整父回执；保留原raw发布大小、原消费者4MiB解码上限及所有验权/模型完成字段，不删除事件，不增加预算。

原件：[worker完整结果](../../logs/e244_native_entry_candidate_20261013/worker_done_v1.json)、[原Native actual](../../logs/e244_native_entry_candidate_20261013/actual_outcome_v1.json)、[parent发布错误](../../logs/e244_native_entry_candidate_20261013/parent_stderr_v1.txt)、[操作器actual](../../logs/e246_bounded_hash_native_init_20261013/actual_outcome_v1.json)。事后Win32_Process查询owner32844/parent37656/worker30260无匹配；原关闭证据本身已通过，不用事后查询替代。

作者自检，independent_review=false。整体旧失败保留；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。两项工程修复具有真实证据，但25/50 GPU成本及完整reference仍未取得。
