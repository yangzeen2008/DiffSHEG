"""Publish full four-column readback without running the proposed proof search."""
from pathlib import Path
from fractions import Fraction as F
import json,subprocess
ROOT=Path(__file__).resolve().parents[1]
SOURCE='assets/publish_e562_four_column_information_v1.py'
FINALIZER='assets/finalize_e562_four_column_joint_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def publish(a,complete,review,bank,independent,actual_det,independent_det):
    e=a.e;NS=a.NS
    e.require(complete['status']=='COMPLETE_E562_FOUR_COLUMN_JOINT_INFORMATION_AND_DESIGN'
        and complete['CPU_seconds']<90 and complete['CPU_peak_RSS_bytes']<2<<30,'Bounded actual information-only analysis')
    from assets.derive_e562_four_column_information_v1 import analysis,independent_core
    e.require((ROOT/a.SOURCE).read_text('utf8')==analysis(),'Reproducible full four-column reconstruction source')
    generated=independent_core()+"\n    from assets.publish_e562_four_column_information_v1 import publish\n    publish(a,complete,review,bank,independent,actual_det,independent_det)\n\n\nif __name__=='__main__':main()\n"
    e.require((ROOT/FINALIZER).read_text('utf8')==generated,'Reproducible independent readback source')
    prior=e.read(a.PREV+'/actual_shared_direction_response_information_v1.json')
    projection=review['old_exact_proof_projection'];slopes=projection['support_rows']
    e.require(len(slopes)==4 and all(F(r['slack_derivatives_exact'][3])>0 for r in slopes)
        and len(review['original_own_and_combined_adjoints'])==3
        and projection['exact_residuals'][:3]==['0','0','0']
        and projection['exact_residuals'][3]==prior['old_exact_weights_new_column_projection_exact'],
        'Four own support derivatives and original exact projection preserved')
    e.require(review['original_own_and_combined_adjoints']==prior['own_case_adjoints']+[prior['combined_adjoint']], 'All original two-case and joint adjoint records retained')
    e.require(actual_det!=0 and independent_det!=0 and projection['exact_saved_response_rank_four'],'Both measured and independent-formula rank4 witnesses')
    design=e.read(NS+'/next_one_CPU_four_column_obstruction_design_v1.json')
    e.require(design['maximum_solver_calls']==1 and design['solver_seconds']==20 and design['owner_seconds']==120
        and design['new_solver_calls']==0 and design['automatic_retries']==0,'Only one later proof-multiplier search designed')
    lines=['# E562：四列同点响应的完整联合检查','',
        '**新增共享方向提供了第四列独立的保存响应，且原矛盾的四个关键条件均呈一阶下降；但单独沿该列前进仍不足以满足完整条件。当前无需新增GPU实测，应先做一次CPU必要条件检查。**','',
        '## 新信息与保留的限制','',
        '原三列矛盾涉及Scott两项保护和Wayne两项误差。其精确证明乘子在原三列的余量导数投影严格为0，在本次新列为+{:.12g}。旧证明仍排除原三列保存模型，但该组旧乘子不能直接排除四列模型。'.format(projection['new_column_projection_float']),'',
        '四支持行、四响应列组成的行列式为精确非零有理数，约{:.12g}；独立输出公式的四阶行列式也非零。这是保存响应矩阵秩4的证据，不是全参数空间秩、网络导数误差认证或四列联合可行性。行列式含原指标单位，其大小不用于判断指标重要性。'.format(float(actual_det)),'',
        '| 原四支持条件 | 新列原生导数 |','|---|---:|']
    for r in slopes:lines.append('| {} · {} | {:.12g} |'.format(('Scott','Wayne')[r['case_index']],r['metric'],-float(F(r['slack_derivatives_exact'][3]))))
    lines+=['','四项下降、两案例组合及联合伴随均保留原独立复核；没有把总量下降替代单项或保护检查。','',
        '| 新列当前一阶趋势 | Scott | Wayne |','|---|---:|---:|']
    for kind,state,description in (
        ('native','failed','已失败原生：趋好 / 趋差 / 零'),
        ('native','positive_slack','已通过原生：余量增加 / 侵蚀 / 零'),
        ('physical','failed','已失败物理侧：趋好 / 趋差 / 零'),
        ('floor','failed','已失败原始下限：趋好 / 趋差 / 零')):
        values=[]
        for c in review['case_summaries']:
            signs=c['new_column_slack_signs_by_kind'][kind]
            values.append('{}/{}/{}'.format(signs.get(state+'/improves',0),signs.get(state+'/erodes',0),signs.get(state+'/unchanged',0)))
        lines.append('| {} | {} | {} |'.format(description,*values))
    lines+=['','Wayne有35条失败原生和35条失败物理侧在新列下继续趋差；两组存在重叠，不能相加为70个独立失败。对于任意正的抽象单列坐标，负余量且继续趋差的行都无法由该列单独修复。这不排除组合方向或有限非线性变化。','',
        '## Scott严格局部保护与原下限','',
        '| 两项更严格局部保护 | 当前正余量 | 新列余量导数 |','|---|---:|---:|']
    for r in review['all_stricter_local_rows']:lines.append('| {} | {:.12g} | {:.12g} |'.format(r['metric'],float(F(r['constant_exact'])),float(F(r['slack_derivatives_exact'][3]))))
    floor=review['original_failed_floor_rows'][0]
    lines+=['','Scott两项严格局部保护的余量导数均为正；其他63项已通过原生指标的余量被侵蚀，但已有正余量，侵蚀不等于当前失败。未选步长，未计算余量/斜率比例。',
        'Wayne唯一失败原始下限仍为相对帧29（从0开始）的eyeLookDownRight；新列对其余量导数为+{:.12g}，仅表示保存的一阶模型趋好，尚无有限点通过结果。'.format(float(F(floor['slack_derivatives_exact'][3]))),'',
        '## 完整合同与最小下一检查','',
        '独立逐项重建并读回27,168条AND（346原生、23,940物理上下侧、2,880原始下限、2严格局部上界）、84区域别名、14组OR及27,360备选。原三列每条精确余量及导数保持，新第四列来自两案例同E521实测；全部OR候选顺序保留，没有选见证。346个当前原生分支均唯一且不在绝对值折点；有限移动后的分支稳定性未知。','',
        '下一项只用这些保存记录做一次必要AND矛盾证明搜索。先准备并验收隔离CPU执行器、真实STOP/截止/原进程与Job/句柄清理，再最多一次调用求解器：发现阶段20秒，统一owner120秒，主存2GiB。搜索变量仅为非负证明乘子，不是修正系数。',
        '候选至多5行，回到原未缩放有理数独立验证：乘子非负、和严格为1、四列加权残差严格为0、加权当前余量严格为负，才承认保存局部模型矛盾。原全部OR保留；必要AND矛盾足以排除其OR扩展。否则只报UNDECIDED，超时/错误/超支持同样未定，不重试或换求解器，不写可行。','',
        '**本轮仅CPU保存JSON分析，0求解器、0GPU/AD、0新方向/参数点/更新。质量仍Scott173/173、Wayne75/173。四列联合可行性尚未求解，原数值一致性预算不是真实网络导数误差界。**','',
        '[完整四列合同](exact_four_column_full_first_order_contract_v1.json) · [联合信息](four_column_joint_information_review_v1.json) · [独立逐行读回](independent_full_four_column_readback_v1.json) · [下一CPU检查设计](next_one_CPU_four_column_obstruction_design_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E562四列联合信息与完整合同复核完成**：原四支持行保存响应秩4，旧三列证明不再消去新列；四单项下降、Scott两严格局部余量增加，但Wayne仍35原生/35物理失败趋差，单列不足。'
        '27168AND/84别名/14OR及27360备选全保留；0求解/0GPU，质量173/75保持。下一仅一次有界CPU四列必要条件证明检查。见[联合检查]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E562四列联合信息与完整合同复核完成' not in raw.decode('utf8'),'Fresh E562 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-562 |' not in raw and raw.count(b'| E-561 |')==1,'Fresh E562 ledger row')
    row=('| E-562 | 同E521四列联合信息与完整合同 | 两例四实测列/全27168AND/14OR/精确投影及秩4 | 四支持行下降、两Scott局部保护趋好，但新单列仍不足；0GPU/0求解 | '
        '[联合检查](../'+NS+'/result_summary_zh.md) | 保存响应信息增加；非四列可行性/有限质量/真实误差保证 | 下一一次CPU四列必要条件证明搜索，保留全部OR |')
    path.write_bytes(raw.replace(b'| E-561 |',(row+nl).encode('utf8')+b'| E-561 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+[a.SOURCE,FINALIZER,SOURCE,'assets/derive_e562_four_column_information_v1.py'])
    e.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    for b in complete['input_bindings']:e.check(b)
    paths=[v.relative_to(ROOT).as_posix() for v in sorted((ROOT/NS).iterdir()) if v.is_file()]+[a.SOURCE,FINALIZER,SOURCE,'assets/derive_e562_four_column_information_v1.py']+DOCS
    a.save('post_delivery_check_v1.json',dict(status='PASS_E562_FULL_FOUR_COLUMN_INFORMATION_AND_DESIGN_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=independent,every_old_three_column_AND_and_OR_derivative_preserved=True,actual_saved_response_rank=4,
        next_scope_binding=e.binding(NS+'/next_CPU_four_column_proof_execution_scope_v1.json'),
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E562_DELIVERY',all_AND_rows=27168,all_OR_alternatives=27360,exact_saved_response_rank=4,new_GPU_calls=0,new_solver_calls=0,broken_links=0)))
