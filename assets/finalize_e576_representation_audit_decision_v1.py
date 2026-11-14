"""Independent saved-branch/source review and operational delivery; no arrays."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import ast,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import decide_e576_representation_audit_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e576_representation_audit_decision_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'Independent decision reads source/JSON only')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('facts_binding','decision_binding','protocol_binding','next_scope_binding')]:e.check(b)
    facts=e.read(done['facts_binding']['path']);decision=e.read(done['decision_binding']['path']);plan=e.read(done['protocol_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    e.require(not done['archive_contents_read'] and not done['production_source_edited'] and not done['method_implementation_started']
        and done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30,'Bounded original source/JSON-only decision')
    for item in (done,facts,decision,plan,scope):e.require(all(item[k]==0 for k in a.ZERO),'No GPU/AD/solver/correction or training')
    registry=e.read('logs/e569_retained_Scott_two_case_response_20261020/saved_five_column_two_case_response_registry_v1.json')
    original=e.read(registry['cases'][1]['columns'][4]['response_binding']['path'])
    by_metric={r['metric']:r for r in original['native_rows']}
    rows=facts['all56_original_amplitude_rows'];e.require(len(rows)==56 and len({r['metric'] for r in rows})==56,'Complete56 own amplitude metrics, no duplicate or omitted branch')
    counts=Counter()
    for row in rows:
        old=by_metric[row['metric']];b=old['branch'];relation='UNDER' if b['abs_sign']==-1 else 'OVER'
        e.require(row['actual_physical_amplitude']==b['amplitude'] and row['relation_to_target']==relation
            and row['absolute_error']==old['value'] and row['original_cap']==old['cap'] and row['passed']==old['passed'],'Original saved branch and unchanged scientific decision')
        counts[('PASS' if old['passed'] else 'FAIL')+'/'+relation]+=1
    e.require(dict(counts)==facts['amplitude_branch_counts']=={'FAIL/UNDER':31,'FAIL/OVER':9,'PASS/UNDER':4,'PASS/OVER':12},'Independent full56 amplitude partition')
    for anchor in facts['source_anchors']:
        e.check(anchor['binding']);tree=ast.parse((ROOT/anchor['binding']['path']).read_text('utf8'))
        node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==anchor['symbol'])
        e.require((node.lineno,node.end_lineno)==(anchor['line'],anchor['end_line']),'Actual current source symbol and location')
    tree=ast.parse((ROOT/'utils/rollout_objectives.py').read_text('utf8'))
    compute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_rollout_objectives')
    expressions=[ast.unparse(n) for n in ast.walk(compute) if isinstance(n,ast.Call)]
    e.require(any('(a - b).square().sum(-1)' in x for x in expressions)
        and any('(a - b).square()' in x for x in expressions),'Independent AST confirms target-difference derivative loss, not self-jerk')
    proof=e.read(decision['exact_obstruction_binding']['path']);weights=list(map(F,proof['proof_weights_exact']))
    residuals=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,proof['support_rows'])),F(0)) for j in range(5)]
    constant=sum((w*F(r['constant_exact']) for w,r in zip(weights,proof['support_rows'])),F(0))
    e.require(all(w>=0 for w in weights) and sum(weights)==1 and residuals==[F(0)]*5 and constant<0
        and all(r['case_index']==1 for r in proof['support_rows']),'Actual Wayne obstruction retained without cause/global inference')
    archives=[x['binding'] for x in plan['archive_metadata_only']]
    e.require(archives==scope['archive_bindings'] and len(archives)==4 and plan['total_proposed_archive_bytes']==sum(x['bytes'] for x in archives)==1188867
        and not plan['archive_content_verified_this_stage'],'Only metadata availability checked; no archive integrity claim yet')
    for b in archives:e.require((ROOT/b['path']).is_file() and (ROOT/b['path']).stat().st_size==b['bytes'],'Independent original small archive availability')
    e.require(plan['maximum_attempts']==scope['maximum_attempts']==1 and plan['owner_seconds']==scope['owner_seconds']==120
        and plan['worker_RSS_bytes']==scope['worker_RSS_bytes']==2<<30 and scope['new_method_options']==0
        and not plan['model_or_training_implementation'] and scope['automatic_retries']==0,'One next CPU archived audit, no implementation or automatic retry')
    e.require(not decision['causal_mechanism_identified'] and not decision['new_architecture_required_by_proof']
        and not decision['novelty_or_effectiveness_claimed'],'Representation mechanism remains hypothesis, not consequence of certificate')
    verified=a.save('independent_branch_source_and_scientific_decision_readback_v1.json',dict(status='PASS_E576_ORIGINAL_SOURCE_AND_SAVED_BRANCH_DECISION',
        all56_original_amplitude_rows_reconciled=True,independent_amplitude_branch_counts=dict(counts),
        actual_Wayne_proof_residuals_exact=list(map(str,residuals)),actual_Wayne_proof_constant_exact=str(constant),
        native_derivative_MSE_not_prediction_self_jerk=True,proposed_archive_metadata_only_checked=True,
        archived_output_integrity_not_claimed_this_stage=True,no_causal_architecture_or_training_inference=True,**a.ZERO))
    publish(done,facts,plan,verified)


def publish(done,facts,plan,verified):
    brief='停止原五方向修正路线；Wayne幅度失败31项偏小/9项偏大，jerk为目标误差，尚不足以支持改网络'
    lines=['# E576：先分清误差，再决定是否值得改变表示','',
        '**'+brief+'。下一步只值得做一次已有输出的CPU机制审计，不重新生成、不训练。**','',
        '## 本轮新增的可核验事实','',
        '| 已有Wayne幅度条件 | 低于目标 | 高于目标 | 合计 |','|---|---:|---:|---:|',
        '| 未通过 | 31 | 9 | 40 |','| 已通过 | 4 | 12 | 16 |','| 合计 | 35 | 21 | 56 |','',
        '这些是同一开发案例的重叠指标，不能算56个独立样本。五份实测方向响应保存的全部原始幅度分支、当前值、阈值和通过情况一致；本轮没有修改评分、阈值或输出。',
        '整段左手指动作幅度约0.0677743弧度，属于低于目标且未通过的分支。不能把该问题理解成所有区域都动得太多，或认为统一平滑/缩放即可解决。','',
        '原`compute_rollout_objectives`中的gesture jerk是预测与目标的局部旋转导数向量差的平方误差，face acceleration同样是目标误差。它们不是预测动作自身的jerk能量；大误差可能来自导数大小、时序/向量对齐或两者。只看原MSE无法分开这些量。原局部坐标差分也不是世界坐标或协变角加速度。','',
        '## 当前科研决定','',
        'E575已经排除当前E521点、五方向保存一阶模型内的Wayne单例修复。停止重复求这些系数、给原基底加条件门控或自动轮换回传；这不证明有限非线性或其他全参数方法不可能。',
        '现有证据还不能把某种强度/形态结构当作解法。原始47关节/51表情表示、SO3成对幅度、面部方差以及all/子区域的重叠意味着：评价中的区域幅度不等于可自由独立控制的生成坐标。原网络已经使用音频、说话人和生成历史；没有“证明要求必须换架构”的结论。','',
        '## 唯一值得保留的最小检查','',
        '已有Wayne的B1、原CFM、E521三个有限输出，加原GT/统计量评分包，总计 **1,188,867字节，约1.19MB**。本轮只核对元数据、文件存在和大小，尚未读取或重新验证归档内容。下一次CPU执行须先核验原哈希、来源、dtype与完整173指标复现。',
        '对各导数阶、区域及full/seam/interior支持，保存P（预测导数平方均值）、T（目标导数平方均值）与C（交叉内积均值），分别检查：','',
        '`E = P + T - 2C = (sqrt(P)-sqrt(T))² + 2(sqrt(P*T)-C)`','',
        '前项是导数RMS大小差，后项是该支持上的向量/时序对齐差；它们不是对原动作幅度的因果分解，更不能直接命名为“抖动成因”。SO3姿态误差不套用此向量分解。零能量时不强行归一化；近静止和接近π分支必须披露数值分辨率。',
        '独立保留全部56幅度记录和原173/物理/下限/OR门槛，使用真实30/40/50提交边界。不给动作拟合缩放、时间平移或新系数，不把GT作为部署输入。数值重建容差单独记录，科学门槛仍为0。','',
        '这次审计的价值是以很小CPU成本区分原MSE隐藏的量，避免盲目改网络。最多一次120秒、2GiB；准备或复现失败即保存STOP，无自动重试。即使分解清楚，也须给出具体表示机制的收益/成本判断；如果只重复原标量事实、未提供可检验收益，就停止该候选，不继续堆计划、实现或训练。','',
        '**本轮源码/JSON检查完成，0归档数组读取、0GPU/AD/求解/新方向/新点/更新。现有质量仍Scott173/173、Wayne75/173；没有新质量改善或创新性证明。**','',
        '[真实幅度与源码语义](actual_amplitude_and_metric_semantics_inventory_v1.json) · [路线与成本决定](scientific_route_stop_and_minimum_information_value_decision_v1.json) · [唯一CPU审计设计](one_saved_output_derivative_magnitude_alignment_audit_design_v1.json) · [独立复核](independent_branch_source_and_scientific_decision_readback_v1.json) · [下一执行范围](next_one_CPU_saved_output_mechanism_audit_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    notice='> **2026-10-20 E576表示机制收益决策完成**：'+brief+'。仅保留一次约1.19MB已有三方法输出的CPU导数幅值/对齐审计，先复现原173及全部物理保护；无重新生成、GPU、实现或训练，质量173/75不变。见[科研决策]({link})。'
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E576表示机制收益决策完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-576 |' not in raw and raw.count(b'| E-575 |')==1,'Fresh ledger row')
    row='| E-576 | 表示机制收益与停止决策 | 全56幅度分支/真实源码/已有三方法数据元信息 | 31偏小及9偏大失败，目标jerk误差不等于自身抖动；暂不改网络 | [科研决策](../'+NS+'/result_summary_zh.md) | 无因果/新表示有效性/质量改善保证 | 唯一约1.19MB已有输出CPU幅值对齐审计，无自动后续实验 |'
    path.write_bytes(raw.replace(b'| E-575 |',(row+nl).encode('utf8')+b'| E-575 |',1))
    def command(args):
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(result.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE])
    e.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    for b in done['input_bindings']:e.check(b)
    paths=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E576_SCIENTIFIC_DECISION_DELIVERED',bindings=[e.binding(path) for path in paths],
        independent_binding=verified,next_scope_binding=done['next_scope_binding'],archive_contents_read=False,
        scientific_child_processes_started=0,method_implementation_started=False,training_admitted=False,
        production_source_changed=False,manuscript_or_default_changed=False,all_delivery_commands_exited=True,
        workbench_update=update,workbench_check=check,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E576_DELIVERY',failed_amplitude_under=31,failed_amplitude_over=9,
        archive_bytes_proposed=plan['total_proposed_archive_bytes'],archive_contents_read=False,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
