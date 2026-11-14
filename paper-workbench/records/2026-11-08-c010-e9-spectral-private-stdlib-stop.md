# E9频率诊断：私有标准库读取STOP与独立v3接续

2026-11-08；同一E9最多8根前向诊断工作单元，未追加训练、采样或质量评分。

## 本轮真实结果

独立v2实际启动一次，远端原生退出1，整体1.7612693秒；worker内部1.25秒包含其中，不重复相加。精确来源选择元数据已经通过，随后在source_install阶段打开原源码归档时，zipfile按需加载CP437，被新角色自身审计拒绝：

`F:\study\DiffSHEG\.lan-runtime\python3913\Lib\encodings\__pycache__\cp437.cpython-39.pyc`

直接原因是只允许项目venv读取、漏列venv依赖的私有base Python标准库。实际库文件存在；不是缺模型、软件版本不兼容或质量门负结果。错误发生在Torch导入、数组解码及模型恢复之前：root_calls_started/completed均0，VJP/更新/采样/评分均0，模型before/after和恢复字段仍null。此前输入不透明SHA可能已读取载荷字节，不能声称所有文件读取0。初始化CUDA计数0也不是一次资源测量。

v2角色281784/1794082257.7505527、launcher273044/2026-11-07T20:10:57.7397298Z和本地controller3128/1794082255.451795均独立按创建时间核对退出。原STOP、claim、源码和原始日志保持，见 `logs/c010_e9_field_spectrum_CPU_20261108_v2/stop_stdlib_and_exit_diagnosis.json`。

## 已完成的受影响修复与验证

独立v3只从精确绑定的sys.base_prefix开放Lib、DLLs和python39.zip读取；不开放整个.lan-runtime，不开放标准库写入。Python3.9.13及base路径须匹配发行声明。原8前向readout AST与v1/v2一致，源、目标、噪声、组别和频率数学不变。旧来源不覆盖。

真实远端CPU actor使用实际v3审计函数及原归档安装代码，成功触发CP437读取，导入原UniDiffuser类定义和Torch2.7.1+cu128/NumPy/SciPy；没有构造模型、初始化CUDA、读取checkpoint或训练数组。实际打开未授权E9和训练bank被拒绝，实际标准库写入在创建前被拒绝。成功控制原生0、1.7802372秒，角色271764/1794082774.6878965和launcher273000/2026-11-07T20:19:34.6765778Z独立核对退出。

两次先行控制错误保留：第一次helper把CRLF规范化后重编码做字节SHA而拒绝正确候选；第二次控制PS选择器未全部替换，误指向已用的旧控制根并在claim前拒绝。两者不是研究模型尝试。第一次角色262884及launcher274084、第二次已知launcher290456均按创建时间退出；第二次preclaim child未登记，身份未知，不补造独立退出认证。其原生退出1及traceback保留。最终控制只修受影响字节读取/路径并完成完整导入链，不重跑旧套件。

控制原始源码、两次stderr、三个native回执、成功result、退出和未激活证明均在 `logs/c010_e9_field_spectrum_CPU_20261108_v3/`。新预算代码以两份旧STOP/native精确SHA实际执行stdlib验证，拒绝重置剩余时间；新PS解析0错误、未执行正文。CPU控制只是工程证据，不是频率或动作质量结果。

## 累计预算与当前边界

300秒独立诊断累计扣两次native：1.7548697+1.7612693，以及两次停止后探针各保守3秒，合计9.516138999999999秒，余290.483861秒。3秒是保守扣取，不伪称精确探针实测。内部worker耗时不再叠加；CPU工程验证另属准备。旧3小时正式任务账不变，其余额不授权新批次。

最多8根前向仍全部未消费；不因此增加总300秒、RSS16GiB/CUDA10/11GiB、输出16MiB、单复制4MiB或原所有family合计32GiB。三个CPU控制root及work路径也保守加入共享额度，不各授32GiB。禁优化器/VJP/更新/采样/新质量评分/dev或封存输入。自然度、协调及原正式neural最终host RNG/flags未知保持。

本轮减少的不确定性：确认上一轮元数据修复已通过，定位此次拒绝为私有标准库路径策略遗漏，并在实际远端原导入链验证该具体修复。科学频率假说尚未获得任何模型观测；本轮新神经前向和质量证据增量均0。

## 唯一下一步

v3尚未激活；远端正式RUN/WORK/PREP/asset均不存在，本地launch_claim不存在。真实失败同轮不再次启动模型。下一轮直接运行：

```powershell
.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Run-E9-Field-Spectrum-v3.py
```

只完成同一冻结E9诊断，若已存在session只续接，不重复入口、不做旧smoke/套件或更多准备。实际结果须核对8前向、Parseval、模型不变、RNG/flags恢复、E9最终全SHA及创建身份退出后才解释；失败保留STOP并定位，不原样重启。即使完成也只是两个已暴露训练样本的频率回归描述，不能据此宣称主要根因、群体PSD或联合质量改善。
