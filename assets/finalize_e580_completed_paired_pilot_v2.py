"""Framework-free readback and operational report for the completed, fixed paired pilot."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
SELF='assets/finalize_e580_completed_paired_pilot_v2.py'


def main():
    p.c.framework_free();run=ROOT/p.RUN;out=ROOT/p.NS
    actual=p.read(p.RUN+'/continued_actual_outcome_v1.json');gpu=p.read(p.RUN+'/GPU_result_v1.json');score=p.read(p.RUN+'/CPU_score_result_v1.json')
    p.require(not actual['errors'] and actual['status']==score['status'] and score['cases']==64,'Complete fixed paired pilot and all scoring')
    p.require(gpu['counts']==dict(forwards=6886,updates=482,smoke_updates=2,pilot_updates=480),'Exact original expected counts')
    p.require(len(gpu['arms'])==2 and len(gpu['evaluations'])==8 and len(gpu['probes'])==4,'All paired endpoints')
    exits=[]
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    for phase in ('GPU','CPU'):
        record=p.read(p.RUN+'/'+('CPU_review_continuation_v1/' if phase=='CPU' else '')+phase+'_owned_outcome_v1.json')
        p.require(not record['errors'] and record['resources_closed'],'Original '+phase+' job/process handles closed')
        member=record['owned_cleanup']['popen_close']['original_process']
        exits.append(dict(phase=phase,exit=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))))
    for binding in [gpu['common_initial_state']]+[r['model_only_state'] for r in gpu['arms']]+[r['binding'] for r in gpu['evaluations']]+score['case_bindings']:
        p.check(binding)
    rows=[p.read(binding['path']) for binding in score['case_bindings']]
    p.require(len(rows)==64 and len({(r['recipe'],r['step'],r['seed'],r['clip']) for r in rows})==64,'All64 unique source/seed/recipe/checkpoint cases')
    p.require(all(len(r['native173'])==173 and len(r['physical5985'])==5985 for r in rows),'Every native/primitive value retained')
    finals={row['recipe']:row for row in score['source_equal_weight_summaries'] if row['step']==240}
    for recipe in ('x0','velocity'):
        for field,sourcefield in (('pose','pose_RMS_radians'),('face','face_RMSE_coefficients')):
            # Each source has precisely two nested seeds, then equal eight-source weighting.
            source_means=[]
            for index in range(8):
                cases=[row for row in rows if (row['recipe'],row['step'],row['source_index'])==(recipe,240,index)]
                p.require(len(cases)==2,'Two nested seeds/source')
                source_means.append(math.fsum(case[sourcefield] for case in cases)/2)
            p.require(math.fsum(source_means)/8==finals[recipe][field],'Independent final source-weight readback')
    ratios=score['prospective_ratios']
    def number(value):return 'UNRESOLVED' if value is None else format(value,'.8g')
    lines=['# E580：双配方真实短训及全部评分完成','',
        '结果状态：`'+score['status']+'`。本次修复版完成两臂各240步正式训练，加2步丢弃smoke，共482次真实优化器更新、6886次完整网络前向。未扩展训练或改变默认推理。',
        '', '## 实际结果','',
        '| 固定终点、等源片指标 | x0 | velocity | x0 / velocity |',
        '|---|---:|---:|---:|',
        '| 全47关节SO3姿态RMS（弧度） | '+number(finals['x0']['pose'])+' | '+number(finals['velocity']['pose'])+' | '+number(ratios['pose'])+' |',
        '| 全51通道脸部RMSE（原系数） | '+number(finals['x0']['face'])+' | '+number(finals['velocity']['face'])+' | '+number(ratios['face'])+' |']
    for group,ratio in ratios['activity'].items():
        lines.append('| '+group+'幅度对GT的绝对log距离 | '+number(finals['x0']['activity'][group])+' | '+number(finals['velocity']['activity'][group])+' | '+number(ratio)+' |')
    lines+=['','活动距离越小越接近GT幅度，不能把少动直接称为更自然。以上对每片的两个种子先平均，再对8片等权平均；不是把重叠窗口或帧当成独立样本。',
        '', '固定训练探针：']
    for gate in score['learning_gate']:
        lines.append('- '+gate['recipe']+'主FM loss '+number(gate['initial'])+' → '+number(gate['terminal'])+'；下降检查'+('通过' if gate['passed'] else '未通过')+'。')
    lines+=['','预先固定的开发短筛要求：姿态比值≤0.95、脸部比值≤1.02，左右臂/手指四组活动距离比值各≤1.05，且两臂学习检查通过。零或数值不可分辨活动记UNRESOLVED，不用epsilon强行通过。',
        '', '## 完整性与边界','',
        '64例固定源片/种子/配方/初末状态全部保留，每例173项原指标和5985个物理量，终点16对逐例的全部173差异均保留。原GPU进程退出后才运行独立CPU评分，并核对自历史拼接、SciPy SO3及脸部主指标。已保存共同新初态、两个终态模型状态、全部原始生成及评分记录，无可续训优化器检查点。',
        '', '这比较现有x0与velocity完整条件配方，包含表情前缀锚定语义差异；不能解释为某一公式的独立因果收益。24训练源片与8监控源片在本次训练中分离，但均为已曝光开发源；本结果不是未见测试、统计显著性、泛化、创新、音唇同步或自然度证据。旧E521严格保护失败保持原结论。',
        '', '首次原执行器尝试的1次smoke更新另计并保留，修复版从共同新初始化重做完整协议，未接着旧smoke训练。用户随后明确要求按推荐方案直接处理修复及必要重试，不再询问。',
        '', '## 实际成本与清理','',
        '原CPU复核阶段触及180秒上限后，保留原失败回执；修复频繁目录扫描后只重做已有输出的CPU评分，未增加GPU调用或更新。CPU续复核沿用原owner起点/绝对截止时间，未续期。包含原CPU阶段及续复核的总owner耗时'+number(actual['owner_seconds'])+'秒；GPU allocated/reserved峰值'+number(gpu['peak_GPU_allocated_bytes']/(1<<30))+'/'+number(gpu['peak_GPU_reserved_bytes']/(1<<30))+'GiB；GPU worker主存峰值'+number(gpu['peak_RSS_bytes']/(1<<30))+'GiB。GPU和CPU工作进程的原Job/Popen句柄已关闭，并独立核对PID/创建时间退出；无后台续训或默认推广。',
        '', '[真实执行终态](../'+Path(p.RUN).name+'/actual_outcome_v1.json) · [GPU精确计数和两臂](../'+Path(p.RUN).name+'/GPU_result_v1.json) · [完整CPU评分](../'+Path(p.RUN).name+'/CPU_score_result_v1.json)', '']
    with (out/'completed_pilot_summary_zh_v1.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    notice='> **2026-10-20 E580双配方真实短训完成**：修复版两臂各240步、含smoke482更新/6886前向，64例及每例173指标/5985物理量完整复核；结果`'+score['status']+'`，GPU/CPU资源已关闭。见[真实结果]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+p.NS+'/completed_pilot_summary_zh_v1.md').encode('utf8')+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    row='| E-580-R2 | 修复版完整匹配配方短训 | 同初态/同384窗/每臂240步/8片两种子监控 | 482更新6886前向，64例完整评分；'+score['status']+'；姿态比'+number(ratios['pose'])+'、脸部比'+number(ratios['face'])+' | [真实完整结果](../'+p.NS+'/completed_pilot_summary_zh_v1.md) | 已曝光开发pilot；非纯公式因果/泛化/正式质量准入 | 已完成，资源闭，不自动续训或推广 |'
    p.require(b'| E-580-R2 |' not in raw,'One full-run ledger row');path.write_bytes(raw.replace(b'| E-580-R1 |',row.encode('utf8')+nl+b'| E-580-R1 |',1))
    p.save(out,'completed_pilot_publication_v1.json',dict(status='PUBLISHED_COMPLETED_MATCHED_PILOT',scientific_status=score['status'],
        source_binding=p.bind(SELF),summary_binding=p.bind(p.NS+'/completed_pilot_summary_zh_v1.md'),run_namespace=p.RUN,
        exact_counts=gpu['counts'],all_original_process_exits=exits,all_cases=64,automatic_extension=False,default_promotion=False))
    p.c.framework_free();print(json.dumps(dict(status=score['status'],counts=gpu['counts'],ratios=ratios,learning_gate=score['learning_gate'],owner_seconds=actual['owner_seconds']),ensure_ascii=False))


if __name__=='__main__':main()
