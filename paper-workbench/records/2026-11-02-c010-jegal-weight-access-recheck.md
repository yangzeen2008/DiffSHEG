# C-010：权重获取续查仍阻塞，不重复输入准备

承接[官方输入已取得、权重连接阻塞](2026-11-02-c010-jegal-native-input-block.md)。本轮未重新下载样例、恢复字段、安装依赖或运行模型，而是核对新的下载通道。**仍未取得JEGAL权重，原生面板保持未运行、质量未评价。** 不能据此判模型失败。

新增观察与实际动作：

- 仓库当前head仍为原固定`4754102c`。[修改下载说明的官方提交](https://github.com/Sindhu-Hegde/jegal/commit/4c350d14fd0bb199ae763805629427de2af4f5d3)只补命令并修复重复`https://`的文字链接，没有另一个权重托管位置。
- 本机将牛津站解析为198.18.0.x虚拟地址；Google与Cloudflare的DNS over HTTPS均返回真实地址129.67.94.2。仅给本次curl指定真实地址、保留TLS主机名校验后，连接仍超时。该观察不能把DNS认定为唯一原因。
- 读取到注册表保留的本机HTTP代理地址127.0.0.1:7890，ProxyEnable为0；本地端口可连接。仅在下载请求中显式使用它，HTTPS CONNECT返回200后仍超时，HTTP及TLS1.2请求也未取得文件。没有改系统代理、DNS、路由、证书校验或全局环境变量。
- 作者Hugging Face模型列表为空；其[GestSync空间](https://huggingface.co/spaces/sindhuhegde/gestsync/tree/main)确有338009918字节的旧`model_rgb.pth`。它不是JEGAL本体，也未被认证为本次所需骨干的相同权重，因此没有下载或替换。
- 未找到可直接复用的用户SSH别名配置；没有联系远端机器、使用未知凭据或启动远端GPU。

以上是有界入口与请求路径核对，不证明权重在全网不存在，也没有排除全部网络原因。实际新增权重保存字节、模型调用、分数、采样、参数更新及依赖安装均为0。原两个示例、固定四变体与科学门槛原样保留；本轮没有伪造16个余弦值或把失败计作科学对照。

**当前决定：这条原生评分路线保持外部输入阻塞，不再反复试相同网络路径或建立无权重环境。** 恢复前提是原权重可达或出现可核验的作者镜像；届时复用已有样例与源码，只完成未做部分。没有后台轮询、质量修复或训练队列，不要求用户补人工评分。

[续查回执](../../logs/c010_jegal_native_inputs_20261102/weight_access_recheck_v1.json)记录请求方式、超时、版本和镜像边界；[上一轮获取结果](../../logs/c010_jegal_native_inputs_20261102/acquisition_result_v1.json)、[15份输入校验](../../logs/c010_jegal_native_inputs_20261102/independent_input_readback_v1.json)继续有效，失败与旧质量STOP保持。
