# -*- coding: utf-8 -*-
"""Plot all existing sources and publish the bounded three-arm interpretation."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e584_existing_three_arm_comparison_v1 as a
NS=a.NS
SELF='assets/publish_e584_three_arm_comparison_v1.py'


def main():
    r=a.read(NS+'/three_arm_descriptive_comparison_v1.json')
    for b in r['original_score_bindings']+r['case_bindings']+r['source_bindings']:a.check(b)
    a.require(r['case_count']==96 and r['training_initialization_seeds']==1,'Complete fixed three-arm integration')
    a.require(all(s['ratios'][m]!=1 for pair in r['pairwise'].values() for row in pair['sourcewise'] for s in row['generation_seed_pairs'] for m in ('pose','face')),'No ties in descriptive seed-sign counts')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    fig,axes=plt.subplots(1,2,figsize=(13.8,7.5),sharey=True)
    labels=[row['clip'] for row in r['pairwise']['velocity_over_zero']['sourcewise']]+['Equal-source overall']
    for ax,metric,title in zip(axes,('pose','face'),('Pose RMS (47 joints)','Face RMSE (51 coefficients)')):
        points=[0]
        for pairname,color,marker,offset,label in (('velocity_over_zero','#26799c','o',-.12,'velocity / zero'),('x0_over_zero','#bd612b','D',.12,'x0 / zero')):
            pair=r['pairwise'][pairname]
            for i,row in enumerate(pair['sourcewise']):
                v=100*(row['ratios'][metric]-1)
                seedvals=[100*(s['ratios'][metric]-1) for s in row['generation_seed_pairs']]
                ax.scatter(seedvals,[i+offset-.035,i+offset+.035],s=19,facecolors='none',edgecolors=color,alpha=.45,linewidths=.8,zorder=2)
                ax.plot([0,v],[i+offset,i+offset],color=color,alpha=.55,linewidth=2)
                ax.scatter(v,i+offset,color=color,marker=marker,s=35,zorder=3,label=label if i==0 else None)
                points.extend(seedvals+[v])
            overall=100*(pair['global_ratios'][metric]-1)
            ax.scatter(overall,8+offset,color=color,marker=marker,s=55,zorder=3)
            ax.annotate(f'{overall:+.2f}%',(overall,8+offset),xytext=(7,0),textcoords='offset points',va='center',fontsize=10,color=color,weight='bold')
        lo,hi=min(points),max(points);pad=max(1.2,(hi-lo)*.16)
        ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(8.8,-.7)
        ax.axvline(0,color='#77828e',linestyle='--',lw=1)
        ax.axhline(7.5,color='#d7dce2',lw=.9)
        ax.grid(axis='x',color='#e5e8ed',linewidth=.7);ax.set_axisbelow(True)
        ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=12)
        ax.set_xlabel('Relative error change versus zero input (lower is better)',fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+g}%'))
        ax.tick_params(axis='y',length=0,pad=8)
        for side in ('top','left','right'):ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#bbc3cd')
    axes[0].set_yticks(range(9),labels,fontsize=10)
    axes[1].legend(loc='upper left',bbox_to_anchor=(0,1.23),frameon=False,ncols=2,fontsize=10)
    fig.suptitle('Three existing arms at the same 240-update budget',fontsize=18,weight='bold',x=.02,ha='left',y=.98)
    fig.text(.02,.927,'Zero input is the common reference. All 8 exposed source clips are retained; one training initialization.',fontsize=11,color='#4a5664')
    fig.text(.02,.06,'Filled markers: ratios of two-seed mean errors. Open circles: individual generation-seed pairs, not confidence intervals.',fontsize=10,color='#4a5664')
    fig.text(.02,.028,'Overall averages seeds within source, then sources before taking the ratio. Existing saved results only; no new training.',fontsize=10,color='#4a5664')
    fig.subplots_adjust(left=.215,right=.98,top=.83,bottom=.16,wspace=.18)
    images=[]
    for suffix in ('png','svg'):
        path=ROOT/NS/('all_sources_three_arm_v1.'+suffix)
        with path.open('xb') as stream:fig.savefig(stream,format=suffix,dpi=160,facecolor='white',metadata={'Date':None} if suffix=='svg' else None)
        images.append(a.bind(path.relative_to(ROOT).as_posix()))
    plt.close(fig)
    def n(x):return format(x,'.9g')
    def pct(x):return format(100*(x-1),'+.3f')+'%'
    lines=['# E584：已有三组短训的直接比较与源片敏感性','',
        '**只复用现有结果：96例评分、241组训练输入/随机记录逐项三方匹配，0新增GPU/更新/生成。E580和E583原短筛均保持未通过。**','',
        '## 对主线的含义','',
        '现有短训没有支持“加入直接表情条件就同时改善手势与脸部”的主张。干净表情条件x0相对无表情输入仍是脸部/姿态取舍；velocity的总体姿态差异小而且依赖源片，不能把未达预定5%收益解释成稳定有害或普遍无用。当前不推广置零为默认，也不扩大这三组短训。','',
        '| 固定第240步，先种子后源片平均 | 姿态RMS（弧度） | 脸部RMSE（原系数） | 相对zero姿态变化 | 相对zero脸部变化 |','|---|---:|---:|---:|---:|']
    for recipe in ('zero','velocity','x0'):
        arm=r['all_arms'][recipe]['240'];pair=None if recipe=='zero' else r['pairwise'][recipe+'_over_zero']
        lines.append('| '+recipe+' | '+n(arm['pose'])+' | '+n(arm['face'])+' | '+('基准' if pair is None else pct(pair['global_ratios']['pose']))+' | '+('基准' if pair is None else pct(pair['global_ratios']['face']))+' |')
    lines+=['','![全部源片与生成种子的三组比较](all_sources_three_arm_v1.png)','',
        '实心点是两个生成种子的平均误差之比，空心圈是两个配对种子各自的比值，不是置信区间。向左误差更小、向右更大；源片顺序未按结果排序。',[ ][0] if False else '',
        '## 为什么这些现有结果可以直接放在一起','',
        '三组使用同一完整初始化tensor-state哈希；每组丢弃一次smoke后正式240更新。逐项核对全部241组索引、输入哈希、CPU/CUDA随机状态及时间/噪声/前缀哈希完全相同，不仅是终点数值相似。重复的32例velocity绑定逐字节相同，因此只计一次，共96例，而不是把两份参考复制成128例。','',
        '真实训练方法闭包和FM采样器中没有额外的`fm_expression_condition`行为。独立实验类只在手势输入拼接前把51通道置零，E582完整真实CPU检查已验证x0/velocity置零路径输出一致；新实际零通路使用velocity选项。这里只复核该既有接线证据和源码，不重新调用模型。','',
        '**x0/zero是看过结果后的整条输入通路描述性比较，不是E583事前注册的新质量试验。** 它同时涉及已知前缀的跨模态信息，不能当成信号公式、未知未来表情、方向、detach或有效容量的独立消融；原来的两次固定短筛不改判。','',
        '## 源片与生成种子的一致性','',
        '| 比较 | 指标 | 源片均值更好 / 更差 | 两种子均更好 | 两种子均更差 | 种子正负相反 |','|---|---|---:|---:|---:|---:|']
    for key in ('velocity_over_zero','x0_over_zero','x0_over_velocity'):
        pair=r['pairwise'][key]
        for metric,label in (('pose','姿态'),('face','脸部')):
            c=pair['consistency'][metric]
            lines.append('| '+key+' | '+label+' | '+str(c['source_mean_better'])+' / '+str(c['source_mean_worse'])+' | '+str(c['better_both_generation_seeds'])+' | '+str(c['worse_both_generation_seeds'])+' | '+str(c['mixed_generation_seed_signs'])+' |')
    lines+=['','velocity的姿态均值在6/8源片上更差，但Scott_0_17两种子均改善，源片平均改善约9.36%；Solomon_0_105两种子均退化，平均约11.81%。这些方向相反的现象必须一起保留，不能只展示总体0.64%或挑一个成功源。','',
        'x0相对zero：7/8源片姿态更差、6/8源片脸部更好；两个生成种子的全源汇总均呈姿态变差、脸部改善。它更支持当前短训下的双模态取舍，尚不是机制归因或人口总体结论。','',
        '## 只用于敏感性检查的逐一移除计算','',
        '| 比较 | 指标 | 逐一移除一源片后的变化范围 | 逐一移除一说话人后的变化范围 |','|---|---|---:|---:|']
    for key in ('velocity_over_zero','x0_over_zero'):
        for metric,label in (('pose','姿态'),('face','脸部')):
            c=r['pairwise'][key]['consistency'][metric]
            lines.append('| '+key+' | '+label+' | '+pct(c['leave_one_source_ratio_min'])+' 至 '+pct(c['leave_one_source_ratio_max'])+' | '+pct(c['leave_one_speaker_ratio_min'])+' 至 '+pct(c['leave_one_speaker_ratio_max'])+' |')
    lines+=['','以上全部移除版本均保留在JSON中，**不是筛选“较好子集”**；正式主结果仍含全部8源。移除一源后velocity姿态均值可跨过0，说明总体方向对源片构成敏感。移除一源/说话人后的x0姿态变差、脸部改善方向仍保留，但这种描述性稳定不等于显著性或可泛化。','',
        '训练初始化只有1个。两个种子是生成种子，不能声称已重复两次独立训练。8源来自4位说话人、每人2源，同说话人来源也不能假设完全独立；没有计算人口置信区间、p值或未见来源收益。没有为改善统计重新选片、换种或改终点。','',
        '## 当前决定与边界','',
        '结束这组240步开发pilot的扩大路线，保留所有正反结果。当前证据不支持把velocity或x0的联合优越性作为已证事实，也不足以直接删掉表情通路、按这8片训练门控或推出新结构。若后续另提方法，须有能区别于这些负对照的新假设；当前没有新的GPU/训练队列。','',
        '本轮为一次已有数据CPU整合，约'+n(r['CPU_seconds'])+'秒；未加载模型、检查点或数组，未读取保留/封存数据，未改论文正文或默认推理。所有96例原173指标和5985物理量保持原文件绑定。','',
        '[完整96例索引、三方训练匹配、逐源/种子/说话人敏感性](three_arm_descriptive_comparison_v1.json) · [SVG图](all_sources_three_arm_v1.svg) · [原x0/velocity](../e581_saved_pilot_tradeoff_20261020/result_summary_zh_v2.md) · [原velocity/zero](../e583_zero_expression_pipeline_20261021/result_summary_zh.md)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    summary=a.bind(NS+'/result_summary_zh.md')
    notice='> **2026-10-21 E584已有三组结果整合完成**：96例/241组输入随机记录三方匹配，x0相对zero姿态+2.92%、脸部−1.42%；velocity姿态差异对源片构成敏感。保留1训练初态/2生成种子边界，不改原短筛结论、默认或扩训。见[三组直接比较]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md').encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    a.require(b'| E-584 |' not in raw,'One descriptive integration record')
    row='| E-584 | 已有三组CPU整合与源片敏感性 | x0/velocity/zero同初态/241组训练记录/96例 | x0相对zero姿态+2.92%、脸部−1.42%；velocity姿态总体方向随源片构成改变 | [完整整合](../'+NS+'/result_summary_zh.md) | 事后描述；1训练初态，非新增试验/稳定伤害/泛化证明 | CPU完成，0GPU/更新，不改默认或扩训 |'
    path.write_bytes(raw.replace(b'| E-583 |',row.encode()+nl+b'| E-583 |',1))
    handoff=dict(status='COMPLETE_EXISTING_THREE_ARM_INTEGRATION_NO_NEW_EXPERIMENT',summary_binding=summary,
        audit_binding=a.bind(NS+'/three_arm_descriptive_comparison_v1.json'),image_bindings=images,original_E580_status='PILOT_NOT_PROMISING',
        original_E583_status='PILOT_NOT_PROMISING',case_count=96,training_initialization_seeds=1,generation_seeds=2,
        next_action=r['next_action'],new_GPU_calls=0,new_updates=0,default_promotion=False)
    with (ROOT/NS/'current_handoff_and_result_v1.json').open('x',encoding='utf8') as stream:json.dump(handoff,stream,sort_keys=True,ensure_ascii=False,allow_nan=False)
    with (ROOT/NS/'publication_v1.json').open('x',encoding='utf8') as stream:json.dump(dict(status='PUBLISHED_E584_THREE_ARM_INTEGRATION',source_binding=a.bind(SELF),
        summary_binding=summary,image_bindings=images,handoff_binding=a.bind(NS+'/current_handoff_and_result_v1.json')),stream,sort_keys=True,ensure_ascii=False,allow_nan=False)
    print(json.dumps(dict(status=handoff['status'],images=images,summary=summary),ensure_ascii=False))


if __name__=='__main__':main()
