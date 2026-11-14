"""Independently reconcile all local rows and ready one owned CPU proof run."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter
import ast,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e540_two_column_proof_contract_v1 as p
from assets import execute_e541_two_column_obstruction_v1 as executor
from assets.audit_e273_single_real_field_precision_v1 import not_live
e=p.e;NS=p.NS
SOURCE='assets/finalize_e540_two_column_proof_contract_v1.py'
EXECUTOR='assets/execute_e541_two_column_obstruction_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    complete=e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['contract_binding'],complete['protocol_binding']]:e.check(b)
    e.require(complete['status']=='COMPLETE_E540_TWO_COLUMN_PROOF_CONTRACT_DESIGN' and complete['new_solver_calls']==0,'CPU design without numerical solver execution')
    bank=e.read(complete['contract_binding']['path']);designed=e.read(complete['protocol_binding']['path'])
    old_scope=e.read(p.PREV+'/next_CPU_two_column_first_order_design_scope_v1.json')
    contract=e.read(old_scope['input_bindings'][3]['path']);data=[e.read(b['path']) for b in old_scope['input_bindings'][1:3]]
    native=[{r['metric']:r for r in d['native_rows']} for d in data]
    e.require(len(bank['conjunction_rows'])==27168 and len({r['row_id'] for r in bank['conjunction_rows']})==27168,'Every distinct original conjunctive row')
    for i,row in enumerate(bank['conjunction_rows']):
        if i%256==0:e.budget()
        case=contract['cases'][row['case_index']];kind=row['kind']
        if kind in ('native','stricter_local'):
            r=native[row['case_index']][row['metric']]
            cap=r['cap'] if kind=='native' else next(x['local_prediction_upper'] for x in case['local_caps'] if x['metric']==row['metric'])
            s=F(cap)-F(r['value']);g=[-F(r['plus_direction00']),-F(r['plus_direction01'])]
        elif kind=='physical':
            index=row['primitive_index'];r=data[row['case_index']]['primitive_rows'][index];original=case['physical_primitives'][index]
            e.require(row['primitive_key']==r['key']==original['key'],'Exact original physical identity')
            upper=row['original_side_index']%2==0
            s=F(Decimal(original['upper_exact']))-F(r['value']) if upper else F(r['value'])-F(Decimal(original['lower_exact']))
            g=[F(r[k])*(-1 if upper else 1) for k in ('plus_direction00','plus_direction01')]
        else:
            e.require(kind=='floor','Only original fixed row kinds')
            index=int(row['row_id'].split('/')[-1]);original=case['floor1440'][index]
            e.require(row['primitive_index']==original['primitive_index'] and row['original_floor']==original['original_floor'],'Original floor link retained')
            r=data[row['case_index']]['primitive_rows'][row['primitive_index']]
            s=F(r['value'])-F(original['original_floor']['required_raw_floor']);g=[F(r[k]) for k in ('plus_direction00','plus_direction01')]
        e.require(F(row['constant_exact'])==s and list(map(F,row['slack_derivatives_exact']))==g,'Independent exact first-order row reconstruction')
    kind_counts=dict(Counter(r['kind'] for r in bank['conjunction_rows']))
    e.require(kind_counts==dict(native=346,physical=23940,floor=2880,stricter_local=2),'All original kinds without drops')
    ids={r['row_id'] for r in bank['conjunction_rows']}
    e.require(len(bank['canonical_aliases'])==84 and all(r['alias_of_row_id'] in ids for r in bank['canonical_aliases']),'All original region aliases')
    alternatives=0
    for row in bank['OR_groups']:
        case=contract['cases'][row['case_index']];original=next(g for g in case['OR7'] if g['metric']==row['metric'])
        e.require([r['primitive_index'] for r in row['alternatives']]==original['candidate_primitive_indices'] and not row['witness_selected'],'Every original OR alternative, no fixed witness')
        le=original['operator']=='some_cell_le';bound=F(Decimal(original['bound_exact']))
        for alt in row['alternatives']:
            r=data[row['case_index']]['primitive_rows'][alt['primitive_index']]
            s=bound-F(r['value']) if le else F(r['value'])-bound;g=[F(r[k])*(-1 if le else 1) for k in ('plus_direction00','plus_direction01')]
            e.require(F(alt['constant_exact'])==s and list(map(F,alt['slack_derivatives_exact']))==g,'Exact OR alternative expression')
            alternatives+=1
    e.require(len(bank['OR_groups'])==14 and alternatives==27360,'Complete OR disjunction')
    # Algebraic sanity on real complementary physical sides, without discovering a proof support.
    first=next(i for i,r in enumerate(bank['conjunction_rows']) if r['kind']=='physical')
    upper,lower=bank['conjunction_rows'][first:first+2]
    e.require(all(F(a)+F(b)==0 for a,b in zip(upper['slack_derivatives_exact'],lower['slack_derivatives_exact']))
        and F(upper['constant_exact'])+F(lower['constant_exact'])>0,'Real complementary sides cancel derivatives but have positive, not contradictory, width')
    compile((ROOT/EXECUTOR).read_text('utf8'),EXECUTOR,'exec')
    tree=ast.parse((ROOT/EXECUTOR).read_text('utf8'))
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='linprog']
    e.require(len(calls)==1 and designed['protocol']['maximum_solver_calls']==1,'Exactly one explicit future numerical discovery call')
    env_binding=e.binding('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    environment=e.read(env_binding['path'])
    executor.test_guard('STOP',environment);executor.test_guard('DEADLINE',environment)
    exits=[]
    for mode,expected in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        out=e.read(NS+'/'+mode+'_owned_outcome_v1.json');result=e.read(NS+'/'+mode+'_guard_result_v1.json')
        e.require(not out['errors'] and out['resources_closed'] and executor.closed(out['owned_cleanup']) and result['condition']==expected,'Actual production guard and native cleanup passed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    original=e.read('logs/e538_strict_common_anchor_direction01_20261020/execution_plan_v1.json')
    sources=[EXECUTOR,p.VERIFIER,'assets/probe_e250_cold_sampling_cost_v2.py','assets/finalize_e431_screen23_v1.py',
        'assets/worker_platform_cache_e390_v1.py']
    input_bindings=[complete['contract_binding'],complete['protocol_binding'],env_binding,original['platform_binding']]+[e.binding(x) for x in sources]
    run_plan=p.save('ready_one_CPU_obstruction_execution_plan_v1.json',dict(status='READY_ONE_BOUNDED_CPU_PROOF_DISCOVERY_NOT_EXECUTED',
        input_bindings=input_bindings,exact_contract_binding=complete['contract_binding'],designed_protocol_binding=complete['protocol_binding'],
        environment_binding=env_binding,platform_binding=original['platform_binding'],protocol=designed['protocol'],
        owner_seconds=120,worker_seconds=90,worker_watchdog_seconds=100,solver_seconds=20,host_RSS_bytes=2<<30,
        actual_STOP_and_deadline_preflight=True,no_GPU_or_parameter_coordinate_solution=True))
    independent=p.save('independent_full_contract_and_CPU_preflight_v1.json',dict(status='PASS_E540_ALL_ORIGINAL_ROWS_AND_ACTUAL_CPU_GUARDS',
        exact_contract_binding=complete['contract_binding'],run_plan_binding=run_plan,conjunction_rows=27168,per_kind=kind_counts,
        canonical_aliases=84,OR_groups=14,OR_alternatives=27360,original_process_exit_facts=exits,
        numerical_solver_calls=0,parameter_coefficients_computed=False,full_saved_model_feasibility_still_unknown=True))
    next_scope=p.save('next_one_CPU_obstruction_execution_scope_v1.json',dict(status='READY_NEXT_CONTINUATION_ONE_CPU_PROOF_DISCOVERY',
        plan_binding=run_plan,independent_binding=independent,input_bindings=[run_plan,independent]+input_bindings,
        scope='A later continuation may execute one named E541 owned CPU necessary-conjunction proof search. One at-most20s LP, original120s owner/90s worker/2GiB; only nonnegative proof multipliers, exact support admission or UNDECIDED. No parameter coefficient solution, GPU/AD, finite point, retry, new direction, other case or training.',
        maximum_solver_calls=1,maximum_support_rows=3,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        supersedes_unexecuted_adapter_preparation_scope='next_CPU_obstruction_executor_preparation_scope_v1.json'))
    report=ROOT/NS/'result_summary_zh.md';text=report.read_text('utf8')
    text=text.replace('下一步准备一次CPU必要条件矛盾检查','单次CPU必要条件矛盾检查器也已就绪')
    text+='\n执行器已实现并通过真实跨进程STOP/截止及原进程、Job、句柄清理检查。本轮两次CPU守卫测试均无求解器或GPU调用。下一次继续可直接运行唯一命名E541检查，不再需要单独准备执行器；一次LP至多20秒，共享owner120秒、工作90秒、主存上限2GiB。结果只接受精确的保存局部模型矛盾或保持未定。\n\n[实际CPU预检](independent_full_contract_and_CPU_preflight_v1.json) · [唯一后续执行范围](next_one_CPU_obstruction_execution_scope_v1.json)\n'
    with report.open('w',encoding='utf8',newline='\n') as f:f.write(text)
    notice=('> **2026-10-20 E540双列一阶完整合同及CPU检查器就绪**：27168原AND行、84区域别名、14OR/27360备选精确重建；'
        '不选OR见证、不求修正系数。本轮0LP/0GPU，真实STOP/截止及2CPU原资源闭。下一继续可直接执行唯一E541必要条件证明搜索，严格证据或未定。'
        '见[合同与检查器](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E540双列一阶完整合同及CPU检查器就绪' not in raw.decode('utf8'),'Fresh E540 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-540 |' not in raw and raw.count(b'| E-539 |')==1,'Fresh E540 experiment')
    row=('| E-540 | 双列局部一阶完整合同/CPU证明检查器 | 全27168必要AND、84别名、14OR/27360备选，精确行及至多3行证明复核 | '
        '完整独立重建、真实STOP/截止/2CPU资源闭；0LP/0GPU | [合同与检查器](../'+NS+'/result_summary_zh.md) | '
        '未来矛盾只限保存双列局部模型；无证据则未定 | 下一继续可直接执行唯一E541 CPU证明搜索，不求参数/新点/训练 |')
    path.write_bytes(raw.replace(b'| E-539 |',(row+nl).encode('utf8')+b'| E-539 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in complete['input_bindings']+input_bindings:e.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).rglob('*')) if x.is_file()]+[p.SOURCE,p.VERIFIER,SOURCE,EXECUTOR]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E540_FULL_LOCAL_CONTRACT_AND_CPU_CHECKER_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=independent,next_execution_scope_binding=next_scope,new_solver_calls=0,new_GPU_calls=0,new_coefficients=0,
        new_parameter_points=0,optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,
        original_process_exit_facts=exits,workbench_update=update,workbench_check=check,diff_check=diff,next_work='One later named E541 CPU proof discovery'))
    print(json.dumps(dict(status='PASS_E540_DELIVERY',AND_rows=27168,OR_alternatives=27360,new_solver_calls=0,new_GPU_calls=0,ready_for_later_CPU_run=True,broken_links=0)))


if __name__=='__main__':main()
