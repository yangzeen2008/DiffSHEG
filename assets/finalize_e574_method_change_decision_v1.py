"""Independent source and cross-case algebra review; no method implementation."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e574_method_change_decision_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e574_method_change_decision_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'Method decision reads no arrays/maps/weights')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('coupling_binding','options_binding','spec_binding','protocol_binding','next_scope_binding')]:e.check(b)
    coupling=e.read(done['coupling_binding']['path']);options=e.read(done['options_binding']['path']);spec=e.read(done['spec_binding']['path']);protocol=e.read(done['protocol_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['arrays_or_maps_read'] and not done['production_source_edited'],'Bounded source/JSON-only method decision')
    for row in (done,coupling,options,spec,protocol):e.require(all(row[k]==0 for k in a.ZERO),'No scientific execution, policy weights or candidate created')
    proof=e.read(a.PROOF);bank=e.read(proof['contract_binding']['path']);weights=list(map(F,proof['proof_weights_exact']))
    rows=proof['support_rows'];blocks=[]
    for ci in (0,1):blocks.append([sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,rows) if r['case_index']==ci),F(0)) for j in range(5)])
    e.require(coupling['per_case_exact_weighted_column_residuals']==[list(map(str,r)) for r in blocks] and any(blocks[0]) and any(blocks[1])
        and all(blocks[0][j]==-blocks[1][j] for j in range(5)) and coupling['relaxed_block_residuals_exact']==[str(x) for r in blocks for x in r],'Independent block residuals: current certificate uses cross-case cancellation')
    own=[[r for r in bank['conjunction_rows'] if r['case_index']==ci] for ci in (0,1)];groups=[[g for g in bank['OR_groups'] if g['case_index']==ci] for ci in (0,1)]
    e.require(coupling['case_AND_row_counts']==[len(r) for r in own]==[13585,13583] and all(F(r['constant_exact'])>=0 for r in own[0])
        and coupling['case_OR_counts']==[7,7] and coupling['case_OR_alternative_counts']==[13680,13680],'Full case-specific obligations and unchanged Scott baseline witness')
    e.require(all(len(r['slack_derivatives_exact'])==5 for case in own for r in case) and sum(len(g['alternatives']) for g in groups[1])==13680,'Wayne full original5-column matrix and OR inventory')
    e.require(coupling['no_claim_that_relaxation_is_feasible'] and coupling['no_claim_that_deployable_gate_can_realize_arbitrary_case_vectors']
        and coupling['local_relaxation_result_cannot_prove_finite_quality'],'No arbitrary case-vector oracle or feasibility inference')
    for anchor in options['source_anchors']:
        e.check(anchor['source_binding']);text=(ROOT/anchor['source_binding']['path']).read_text('utf8')
        node=next(n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==anchor['symbol'])
        e.require((node.lineno,node.end_lineno)==(anchor['line'],anchor['end_line']),'Actual source interface anchors, no framework import')
    stage_ast=ast.parse((ROOT/'utils/rollout_stage0.py').read_text('utf8'))
    keys=next(ast.literal_eval(n.value) for n in stage_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_FEATURE_KEYS' for t in n.targets))
    e.require(keys=={'audio_emb','person_id','length','add_cond','pe_type'},'Existing deployment feature whitelist; no GT/case score added')
    e.require(options['existing_model_already_conditioned_on_audio_speaker_and_history'] and options['fixed_global_parameter_correction_does_not_make_outputs_input_independent']
        and [o['id'] for o in options['options']]==['A','B'],'Two distinct mechanisms and correct description of the original conditional model')
    e.require(options['options'][0]['decision']=='PREFERRED_CONDITIONAL_SPEC_ONLY_AFTER_CHEAP_NECESSARY_CHECK'
        and options['options'][1]['decision']=='DEFER_NO_AUTOMATIC_IMPLEMENTATION_OR_TRAINING'
        and spec['necessary_Wayne_check_result']=='NOT_RUN' and not spec['implementation_started'] and not spec['policy_parameters_created'],'Conditional recommendation, no ready method/learning task')
    e.require(spec['do_not_weaken_existing_E521_state_hash_guards'] and spec['new_method_requires_distinct_state_hash_and_provenance'] and spec['no_default_behavior_change'] and spec['no_training_admission'],'Original model/generation and state identity protections retained')
    e.require(protocol['full_joint_contract_binding']==proof['contract_binding'] and protocol['source_case_index']==1 and protocol['unchanged_column_roles']==bank['columns']
        and protocol['required_original_AND_rows']==len(own[1]) and protocol['required_original_OR_groups']==len(groups[1])
        and protocol['maximum_solver_calls']==scope['maximum_solver_calls']==1 and protocol['solver_seconds']==20 and protocol['owner_seconds']==120 and protocol['worker_RSS_bytes']==2<<30
        and protocol['automatic_retries']==0 and protocol['all_original_OR_retained'],'One future necessary-relaxation proof-only screen, not same shared-problem retry')
    e.require(scope['status']=='CPU_ONLY_PREPARE_AND_IF_PREFLIGHT_PASSES_ONE_WAYNE_NECESSARY_SCREEN'
        and all(scope[k]==0 for k in ('new_GPU_calls','new_AD_calls','new_parameter_directions','new_parameter_points','new_coefficients','optimizer_updates','automatic_retries')),'Next scope limited to CPU mechanism falsifier')
    reviewed=[];selected={b['path']:b for b in done['input_bindings']}
    for folder in (a.PREV,'logs/e571_five_column_necessary_obstruction_20261020'):
        receipt=e.read(folder+'/post_delivery_check_v1.json')
        for b in receipt['bindings']:
            if b['path'] in selected:e.require(selected[b['path']]==b,'Original admitted finite/certificate evidence binding');reviewed.append(b['path'])
    verified=a.save('independent_source_and_cross_case_mechanism_review_v1.json',dict(status='PASS_E574_SOURCE_CONTRACT_AND_CROSS_CASE_RELAXATION',
        source_anchors=options['source_anchors'],independent_case_block_residuals_exact=[list(map(str,r)) for r in blocks],original_evidence_bindings_reconciled=reviewed,
        all_Wayne_AND_rows_and_OR_supports_retained=True,Scott_original_point_satisfies_own_AND=True,Wayne_relaxation_feasibility='UNKNOWN',
        policy_or_oracle_not_created=True,finite_quality_not_claimed=True,**a.ZERO))
    publish(done,options,verified)


def publish(done,options,verified):
    lines=['# E574：先检验条件门控是否有机会，再谈实现','',
        '**比较两个方法机制后，优先保留“部署条件驱动的修正系数门控”作为待证候选；先做一次Wayne单案例CPU必要条件检查。若现有五个方向连Wayne自身都局部无解，就不值得实现这个基于原方向的门控。区域强度/形态分解暂缓。**','',
        '本轮仅检查源码、既有有限失败和精确证据，未实施网络、门控或训练，没有生成参数点、系数或新输出。两种候选均没有效果或首创证明。','',
        '## 比较的两个具体机制','',
        '| 机制 | 真正改变什么 | 与现有证据的关系 | 当前决定 |','|---|---|---|---|',
        '| A：部署条件驱动的修正门控 | 修正系数由部署可见音频/风格特征预测，一次确定整段固定参数状态；不再对所有输入强用同一修正系数 | 当前矛盾使用了两例加权响应的非零相互抵消；放开共享坐标后原这组证据不再直接适用 | 先CPU检验必要条件，未批准实现/训练 |',
        '| B：区域动作强度与形态表示 | 用部署条件预测区域/时间强度并与物理形态联合建模，超出当前固定五列参数修正空间 | 失败涉及区域幅度与jerk，需要保留强度而非仅压低jerk；尚无分解有效性的因果证据 | 更大结构与训练设计，暂缓 |','',
        '原网络本来就依赖音频、说话人和生成历史。A改变的是“参数修正策略是否也依赖条件”，不能说原固定参数网络输出与输入无关。A也不是按Scott/Wayne ID分支，或测试时根据GT挑选B1/CFM/E521。','',
        '## 为什么必须先做这个CPU检查','',
        '原六条证明的每例加权五列响应都非零，但两例逐列正好相互抵消。允许两个抽象案例坐标向量后，这组乘子不再消去十列分块矩阵。不过这种放开只是任何可部署共享门控的必要放松：不证明任意案例向量能由音频策略实现，更不证明有限质量可提升。',
        'Scott已有E521点满足自身13585条必要AND，因此不需再搜它的可行点。真正未知的是Wayne自身13583条必要AND在现有五列下是否也有精确矛盾；其7组OR和13680备选仍全部保留。',
        '下一仅一次CPU证明搜索：最多20秒求解、120秒owner、2GiB工作进程，至多6条原始支持行，精确核验非负乘子和为1、五列残差为0、原加权常数为负。搜索的是证明乘子，不是门控或参数系数。',
        '找到证明，则否决这个固定点、既有基底上的一阶门控修复路线；没有证明则为UNDECIDED，不能据此宣布可行或启动训练。这与重试原两案例共享坐标问题不同：它在实施新机制前检验一个更宽松的必要条件。','',
        '## 最小实现规格及尚未满足的门槛','',
        '候选表达为`theta(z)=theta_E521+D beta_phi(z)`。D只指已有五方向，未构造向量；beta仅是数学接口，未定义任何数值。部署输入只取首个已可见窗口的合法音频/风格特征，一次输出整段固定策略，不能在RK4子步或生成前缀内偷改系数。',
        '禁止GT动作、指标分数、参考误差、clip/case查表、未来生成动作及密封输出作为门控条件。未来训练必须有明确来源划分与共享部署策略；这两个有开发暴露的案例不是独立测试。',
        '若未来实施，要用独立诊断适配器，保留原E521构造和哈希检查。新的条件参数状态必须有新身份与来源，不能绕过`evaluate_joint`的E521绑定冒充旧状态；自身173/物理/下限/局部/OR科学门槛仍保持。零策略的原E521一致性是未来对照要求，不是本轮新候选。',
        '门控训练和有限生成成本尚未核定；本轮没有训练或GPU执行计划。B也不会在A失败后自动启动。','',
        '**本轮0GPU/AD/求解器/新参数点/生产改动。质量仍Scott173/173、Wayne75/173。下一仅CPU必要机制筛查。**','',
        '[两方案比较](two_source_grounded_method_options_v1.json) · [跨案例耦合证据](cross_case_certificate_coupling_and_necessary_relaxation_v1.json) · [有条件的实现规格](conditional_gate_bounded_implementation_spec_not_ready_v1.json) · [CPU反证检查设计](one_CPU_Wayne_only_five_column_obstruction_design_v1.json) · [独立复核](independent_source_and_cross_case_mechanism_review_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E574两方法机制比较完成**：优先候选为部署条件驱动的修正门控，原模型已是条件模型；当前证据依赖两例响应抵消，但单例Wayne必要可行性未知。先一次CPU单例全13583AND/7OR机制反证检查；强度形态分解暂缓。0实现/GPU/AD/求解/新点，质量173/75保持。见[方法决策]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E574两方法机制比较完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-574 |' not in raw and raw.count(b'| E-573 |')==1,'Fresh ledger')
    row=('| E-574 | 条件修正门控与强度形态机制比较 | 实际源码/跨案例证明分块/完整单例必要问题 | 门控先过Wayne单例CPU反证门槛，强度分解暂缓；0实现/GPU/AD | [方法决策](../'+NS+'/result_summary_zh.md) | 原证据不排除条件机制，但无有限质量/部署可行性保证 | 下一一次CPU机制必要筛查，不训练/新点 |')
    path.write_bytes(raw.replace(b'| E-573 |',(row+nl).encode('utf8')+b'| E-573 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE]);e.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E574_METHOD_OPTIONS_AND_MINIMUM_FALSIFIER_DELIVERED',bindings=[e.binding(p) for p in files],independent_binding=verified,next_scope_binding=done['next_scope_binding'],
        method_options=2,method_implementation_started=False,new_ready_GPU_plan_issued=False,training_admitted=False,production_source_changed=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E574_DELIVERY',method_options=2,implementation_started=False,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
