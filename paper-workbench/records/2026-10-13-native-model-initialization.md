# 实际父进程入口失败与资源回收

日期：2026-10-13；E-240；D-194；R-2026-10-13-083。

E239已修代码序列化误拒，真实Gate/四加载端正常；本轮操作器的两项检查也使用真实raw loader，mock callbacks=0。一次实际初始化尝试已通过归档门、签发范围、加载令牌及outer，创建原生Job并启动真实parent PID20288。

父进程CLI仍直接调用run()，没有先加载canonical Gate并取得parent令牌，报Original canonical activation gate and bound native entry token required。worker未启动，模型和GPU查询未发生。整体FAILED_BOUND_NATIVE_INIT_OPERATOR；旧目录不重跑、不补写成功。

[原生实际结果](../../logs/e239_native_entry_candidate_20261013/actual_outcome_v1.json)、[父进程traceback](../../logs/e239_native_entry_candidate_20261013/parent_stderr_v1.txt)、[操作器结果](../../logs/e240_real_native_init_operator_20261013/actual_outcome_v1.json)保持。Job为空、checked CloseHandle返回1、Popen物理句柄关闭及invalid-handle复查保存，cleanup horizon仍2秒。这是本次所属CPU进程回收的事实；不宣称GPU显存或模型关闭成功。

本轮为作者自检，independent_review=false。H1268/raw/id5、82当轮核心源、旧失败及正式正文保持。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。下一项只修实际CLI的初始化遗漏，在独立新版本/新协议做真实入口验证；保留这次完整失败。

