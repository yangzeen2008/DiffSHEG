# -*- coding: utf-8 -*-
"""Publish the metadata-selected existing E9 comparison; no array loading."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_existing_baseline_support_retry1_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-existing-baseline-support.md'


def bind(p):
    f=ROOT/p
    return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def main():
    r=json.loads((OUT/'inventory_v1.json').read_text('utf8'));assert r['status']=='METADATA_ONLY_ONE_DIRECT_E9_SOURCE_OVERLAP'
    for b in r['input_bindings']:assert bind(b['path'])==b
    table=['| 当前源片 | 旧E9六源 | 后续E9四源 | 所查v5-A验证源目录 |','| --- | --- | --- | --- |']
    for x in r['current_sources']:
        table.append('| '+x['clip']+' | '+('同源，覆盖100–159帧' if x['E9_six_source_match'] else '无')+' | '+('有' if x['E9_later_four_source_match'] else '无')+' | '+('有' if x['v5A_val_catalog_match'] else '无')+' |')
    text='''# C-010：已公开旧基线输出的同源可比性库存

**找到一个无需新生成的基础动作质量对照：旧E9已公开两源任务中的Lawrence108，与当前源6覆盖相同的100–159物理帧，并使用相同的前四缓存记录。已经固定下一轮只读CPU对照计划，本轮没有加载预测数组、权重或模型。**

## 已检查范围

限定到已公开的E9六源、后续E9四源，以及v5-A已发布100窗验证对应的val目录元数据。不是全部历史实验输出的穷尽搜索，也不声称其他历史v5-A开发材料一定没有同源片段。仅读取源码/JSON/日志和文件身份，不打开任何NPZ数据、预测脸部JSON、原始媒体或sealed/holdout候选输出。

'''+ '\n'.join(table)+'''

旧E9六源和当前八源仅Lawrence108交集。其旧支持为100–279帧/180帧，当前为100–159帧/60帧；将旧输出按同样四窗0:30、20:30、20:30、20:30截取，便能对上当前4秒。前四缓存索引均为28776、28777、28778、28779，原BVH路径与两个历史SHA绑定元数据一致。相同文件内容的当前全量原始媒体SHA本轮没有重新计算。

v5-A已发布100窗作业记录使用val缓存，当前val源目录52片与当前八个train源片无交集，故本次不选择它作同源对照；没有逐帧重新读取其验证输出。后续E9四源是Wayne114、Scott104、Solomon81、Lawrence87，也无交集。

## 选定对照及必须保留的限制

- 已有E9归档：`bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/normalized_outputs.npz`，使用`step_50`，两名义种子144123/244123，旧batch位置1。
- 当前对应：三配方各两个种子的源6，同段GT；旧与当前均为principal141＋face51、15fps、34帧窗、20帧前缀、4帧前视、RK4/50、纯输出无平滑。
- 旧E9任务原始batch=2、当前batch=8；源位置分别1和6。因此相同名义种子不能证明相同初始噪声或相同数值核执行。后续只能作同源描述性质量对照，不能把差异直接归因为训练步数、某条件公式或一个模块。
- 配置统计量ID一致，但本轮没有打开数组比较统计量和Mel/HuBERT；预测归档仅检查大小/文件身份并继承原完成收据SHA，本轮没有重算该归档SHA。下一轮先逐项核验真实数组和物理GT，任何不符先停止解释。
- E9是既有训练模型的候选参照，不预先认定它动作自然、优于当前输出、可发布或可用于人评。

唯一精确同源交集是本次选择依据；未查看预测数组或同段新质量指标来挑选更好看的样例。

## 下一项

只读CPU加载已冻结的这组公开E9输出和对应旧输入，先复核SHA、表示/统计量、前四Mel/HuBERT/说话者窗口，以及同段GT旋转/脸部身份。通过后在同一源骨架/60帧上比较头手步幅、折返、加速度和SO(3)角步长。GT身份容差0.001度/脸部1e-6只用于身份核验，不是质量门槛。不开GPU、不新增生成、不加载网络或权重、不训练、不渲染人物、不招募或评分。

- [八源库存与输入绑定](../../logs/c010_existing_baseline_support_retry1_20261021/inventory_v1.json)
- [已固定的单源CPU对照计划](../../logs/c010_existing_baseline_support_retry1_20261021/selected_existing_E9_comparison_plan_v1.json)

首版元数据脚本误将motion_path的文件身份条目当成SHA绑定，在出版前停止、未读取数组；保留[失败记录](../../logs/c010_existing_baseline_support_20261021/failed_attempt_v1.json)。第二版改用已有冻结几何计划中对应BVH的SHA元数据，本次已完成，未覆盖旧脚本或记录。原48动作质量问题及E580/E583的PILOT_NOT_PROMISING保持，论文正文不变。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010旧基线同源库存完成**：所查E9六源与当前八源唯一交集为Lawrence108，100–159帧/前四缓存记录一致；固定已有50步两种子输出作下一CPU质量对照。batch2/8不同，种子不代表噪声逐元素匹配；尚未加载预测或判断质量。见[库存与计划]({link})。'
    old='- 当前唯一下一项为CPU盘点已公开开发记录的旧E9/v5-A输出元数据：与当前八源的物理帧交集、统计量/表示、种子和采样/前缀可比性，选择一个具体基础动作质量对照；不读取sealed/holdout候选输出、不加载模型/权重、不新增生成、GPU、训练或人物渲染。'
    new='- [x] `P1` 完成指定E9六源/后续四源与v5-A验证源目录的八源元数据交集，唯一Lawrence108固定60帧及两个已有50步输出作描述对照；不声称随机张量匹配或质量通过。[库存与计划](records/2026-10-21-c010-existing-baseline-support.md)。\n- 当前唯一下一项为CPU复核冻结的Lawrence108已有E9输出：先验SHA/统计量/Mel-HuBERT/GT身份，再在同一源骨架60帧比较头手连续性和SO(3)步长；仅复用已公开开发输出，不新增生成/GPU/模型加载/训练/人物渲染或人评。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    context=bind('logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')
    with (OUT/'current_handoff_and_result_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='ONE_EXISTING_E9_SOURCE_SELECTED_METADATA_ONLY',inventory_binding=bind(NS+'/inventory_v1.json'),
             comparison_plan_binding=bind(NS+'/selected_existing_E9_comparison_plan_v1.json'),record_binding=bind(RECORD),publisher_binding=bind('assets/publish_c010_existing_baseline_support_v1.py'),
             current_generation_bank_source_plan_binding=context,selected_source='4_lawrence_0_108_108',current_source_index=6,physical_frame_range=[100,160],
             old_archive_payload_read=False,baseline_quality_measured=False,matched_initial_noise_claim=False,
             new_model_calls=0,new_updates=0,render_calls=0,sealed_holdout_outputs_read=False,
             next_task='CPU read frozen public E9 arrays, validate exact inputs first, then one-source descriptive motion comparison.'),f,ensure_ascii=False,indent=2)
    for b in r['input_bindings']:assert bind(b['path'])==b
    print('PUBLISHED ONE_EXISTING_E9_SOURCE_SELECTED_METADATA_ONLY')


if __name__=='__main__':main()
