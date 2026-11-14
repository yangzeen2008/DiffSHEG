# 联合速度网络图与训练生成流程交付

R-2026-10-16-004 / D-269。完成论文图3-1的PNG、SVG和PDF导出，并重写第三章3.6的图文说明。本轮是方法表达交付，没有新增科学实验、参数点、GPU调用或质量改善。

图分三部分：一次联合场内的表情先行条件路径；训练的一次速度回归/重建/运动学监督；逆向积分与自身历史生成。依据[归档配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)、[联合网络](../../models/transformer.py)、[FM训练与积分](../../models/flow_matching.py)和[前缀复用](../../utils/window_stitching.py)。两个动作主干、HuBERT投影与时间/身份/历史嵌入分别独立，只有前置音频时序编码共享。默认SG路径与已存完整物理参考图已在正文区分；原图源和先前论文稿保留。

第二章还修正了τ的表述：0是数据端、1是噪声端，生成按1→0积分，不再把τ直接称为从噪声到动作的递增进度。

PNG和Poppler重新渲染的PDF均已视觉检查，字体、数学符号和箭头可读，无遮挡。SVG有336个矢量路径、无嵌入位图；PDF为单页、嵌入字体且无位图。SVG采用字体轮廓，不依赖接收端安装中文字体；未单独用浏览器渲染SVG。绘图代码逐一检查了17个框内文字的实际边界。PDF导出的字体子集工具提示MERG表被丢弃，重新渲染未见缺字。

交付：[PNG](../../article/figures/v5_a_joint_velocity_architecture_v1.png)、[PDF](../../article/figures/v5_a_joint_velocity_architecture_v1.pdf)、[SVG](../../article/figures/v5_a_joint_velocity_architecture_v1.svg)、[Mermaid](../../article/figures/v5_a_joint_velocity_architecture_v1.mmd)、[可复现绘图源码](../../article/plot_v5_a_method_architecture_v1.py)、[正文3.6](../../article/thesis_draft_2026-10-16_method_figure.md)。

现有CPU材料仍只有一个单区域完整参数法向与六聚合图，其余区域的真实参数响应不能凭图示或标量代数补造。E314维持用户选择的未授权/未启动状态。正式质量、受控条件消融、独立验证与效率实验保持未完成；本轮不新增E实验号或质量主张。
