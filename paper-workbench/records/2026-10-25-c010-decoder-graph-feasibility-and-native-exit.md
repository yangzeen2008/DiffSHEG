# C-010：解码块图重放的数值实证、提速与原生退出阻塞

## 当前结论

隔离原Transformer解码块的图重放值得继续：一个真实块的两种输入均逐字节等价；进一步完整U第0例四窗捕获完成，34个原始数组全部逐字节相同，保存的计算时间由v4的142.40秒降至69.96秒。

**完整尝试没有通过运行验收。** worker在完整capture及worker结果写出后、图生命周期收据写出前，以原生异常退出；owner正确判失败并清理资源，评分子进程未启动。后续独立CPU审计只确认保存数组的等价，不能把失败尝试改标完成。质量仍为 `NOT_EVALUATED`，没有训练或自动重试。

## 为什么选择解码块

当前父forward包含表达/手势临时路由切换，源mask生成还读取length值，候选适配器存在mask计数及张量值检查。完整调用不宜直接打包。实际解码块输入是固定形状的隐藏特征、音频特征、时间嵌入和src mask；原候选头注入位于decoder外，因此可以让父状态、路由、候选注入、RK4及双方历史检查继续执行，仅隔离内部计算。

没有缓存整个音频路径：它受时间嵌入影响。也没有改精度、TF32、求解步数、动作平滑、损失或权重。原训练与完整质量执行器均未切换。

## 单块真实可行性通过

[独立探针](../../assets/probe_c010_decoder_block_graph_v1.py)复用真实U32及原第0例条件，仅完成第一个reference场，截获`reference.encoder_exp.temporal_decoder_blocks.0`输入；下一场在pre-hook前限额退出，候选场0，不产生可评分部分动作。原类为`LinearTemporalDiffusionTransformerLayer`，主要输入形状为[1,34,512]、[1,34,256]、[1,2048]、[1,34,1]。

3次预热、1次建图、两种固定输入比较及32次局部计时，共38次独立块forward调用请求（包括建图调用）、34次图重放请求。输入0为实际捕获输入，输入1仅给隐藏特征加0.001。原场输出与独立eager相同，两种eager/graph比较也逐字节相同，[独立CPU读回](../../logs/c010_decoder_graph_probe_real_20261025T104952Z/actual_run/CPU_readback_v1.json)通过。

eager32次约0.104593秒、graph32次约0.048889秒，局部观测速比2.1394；两侧均做逐次预算检查和端点同步。此为一次非交错局部比较，不代表整体速度。实际Torch为2.1.0+cu121。[生命周期](../../logs/c010_decoder_graph_probe_real_20261025T104952Z/actual_run/lifecycle_v1.json)记录owner14.766秒、资源全闭。

## 完整案例：数值通过，生命周期失败

[独立图组件](../../utils/c010_decoder_graph_inference_v1.py)在34个解码块上分别建立输入缓存和图，不共享参考/候选缓存，每次重放更新张量输入并复制输出后返回。输入结构、shape、stride、dtype、device和requires_grad必须符合已捕获签名。父/历史/随机数/候选头检查留在图外，不支持AD或eager失败回退。[9项CPU输入复制检查](../../logs/c010_decoder_graph_copy_checks_20261025/CPU_check_v1.json)通过，包括保持目标storage、嵌套数据更新及签名变化拒绝；非真实GPU生命周期证明。

[固定案例运行器](../../assets/measure_c010_decoder_graph_inference_v1.py)实际完成1600个完整场调用（reference800、candidate800），0AD/优化器/更新/评分标签。额外块工作另设34次建图、102次预热、27200次重放上限；**最终manager收据未能写出，不能把这些预算数字宣称为已独立读回的实际总数。**

[保存的worker结果](../../logs/c010_decoder_graph_inference_real_20261025T105600Z/actual_run/worker_result_v1.json)无计算阶段异常，capture耗时69.959802秒，包含首次建图和预热。随后worker退出码3221226505（0xc0000409），没有decoder_graph_receipt、正式CPU reader或completion。依据[生命周期](../../logs/c010_decoder_graph_inference_real_20261025T105600Z/actual_run/lifecycle_v1.json)，owner90.719秒时已回收全部Job进程；峰值Job RSS 1,867,968,512字节。worker报告allocated/reserved峰值2,400,510,464/2,552,233,984字节，未触发本次3/4 GiB上限。

[另立的已存数组审计](../../logs/c010_decoder_graph_inference_real_20261025T105600Z/saved_array_audit_v1.json)读取原保存字节，独立确认34数组全部逐字节相等，包括四窗、提交结果、双方历史、mask和噪声，最大差0。它不读取标签、不重新生成动作、不发布成功运行收据。

相对同例v4的观测速度约2.04倍，相对最初约158秒版本约2.26倍；这是保存计算区间的单例比较，整体运行仍失败，不能宣称可用运行时已经提速或批准质量。按69.96秒/例粗估32例约37.31分钟，显示性能路径有希望，但不是时限保证，还未验证W及其他案例。

## 原生退出证据及边界

[Windows事件快照](../../logs/c010_decoder_graph_inference_real_20261025T105600Z/native_exit_event_v1.json)将应用错误与确切worker PID4352（0x1100）、时间18:57:22和Report ID2e9a5030-6c3a-41aa-bafc-83a834a037d1匹配；模块ucrtbase.dll、异常0xc0000409、偏移0xa527e。对应WER归档仅见Report.wer，所指临时dump已不存在，没有取得原生栈。

当前只定位到“完整计算/worker结果发布之后、图收尾收据发布之前”的阶段。原组件该区间会恢复方法、逐图reset和释放引用，故图资源收尾值得重点处理，但**没有证据指认某个具体reset/析构调用或确定底层库根因**。旧失败、原图组件、事件及数组不改写。

## 已实现的独立收尾方案，尚未真实运行

[v2进程边界组件](../../utils/c010_graph_owned_exit_v2.py)恢复原模块方法并保持图的强引用，不逐图reset；在所有CUDA工作同步、父状态hash验证及完整结果/收据持久化后，由已确认身份的自有worker用`os._exit`结束。随后仍必须由原owner核对真实退出码、Job清理，并由独立CPU进程比较数组。这是使用进程边界隔离原生资源释放，**不声称修复PyTorch/CUDA析构实现**。

[独立v2运行器](../../assets/run_c010_graph_exit_boundary_v2.py)保留1600场、34图/102预热/27200重放及330秒worker上限，0更新/标签；新模板[默认关闭](../../logs/c010_decoder_graph_exit_boundary_v2_20261025/disabled_protocol_v2.json)，没有创建新启动scope或队列。[6项新CPU边界检查](../../logs/c010_decoder_graph_exit_boundary_v2_20261025/CPU_check_v2.json)确认方法恢复、保持资源引用、不调用reset、拒绝重复释放、拒绝非自有进程退出及禁用入口拒绝；未执行真实GPU退出验证。

本轮实际完整场调用合计1601（单块探针1+完整案例1600），外加上述单块请求；训练/AD/优化器/评分标签均0。两个实际scope均已消费，不自动重跑。下一仅一次新v2固定案例生命周期实证，先证明正常退出、资源回收及原始输出等价，再讨论完整质量流程；不追加训练，不重复单块可行性或旧接口检查。原完整质量9 GiB启动线及冻结评价规则不变。
