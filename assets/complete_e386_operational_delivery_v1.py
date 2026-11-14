"""Complete only the E386 operational receipt after its old experiment-ID guard stopped."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e386_second_directions_v1 as b
p=b.p
SOURCE='assets/complete_e386_operational_delivery_v1.py'


def main():
    p.common.framework_free();b.no_actual_case();protocol=p.load('batch_protocol_v1.json')
    summary=p.load('execution_summary_20261018_v1.json');proposal=p.load('prospective_second5_actual_batch_v1.json')
    p.require(summary['status']=='PASS_E386_REMAINING14_PLAN_SECOND5_CPU_STARTUP_COMPLETE_GPU_NOT_STARTED'
        and summary['prepared_second_batch_indices']==[6,7,8,9,10] and summary['current_projected_columns']==6
        and len(summary['indexed_CPU_startup_views'])==5 and all(r['returncode']==0 for r in summary['indexed_CPU_startup_views']), 'All completed CPU source/startup checks retained')
    p.require(summary['prospective_batch_binding']==p.snapshot(p.BATCH_NS+'/prospective_second5_actual_batch_v1.json')['binding']
        and proposal['batch_protocol_binding']==p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding']
        and proposal['startup_binding']==p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding']
        and proposal['batch_source_binding']==p.snapshot(b.SOURCE)['binding'], 'Original concrete future batch bindings unchanged')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for name in ('CPU_preflight_outcome_v1.json','native_smoke_result_v1.json'):
        r=p.load(name);c=r['owned_cleanup'];p.require(not r['errors'] and c['job_empty'] and c['job_close']['closed']
            and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Completed CPU original resources closed')
    stop=p.save('operational_delivery_stop_v1.json',dict(status='E386_OPERATIONAL_EXPERIMENT_ID_GUARD_STOP_CPU_RESULTS_UNCHANGED',
        stopped_source_binding=p.snapshot('assets/finalize_e386_second_direction_preparation_v1.py')['binding'],
        observed_exception_type='RuntimeError',observed_exception_message='Unique E386 experiment row',
        cause='The operational finalizer tested absence of historical E-384 instead of the new E-386 row. It stopped after proposal, summary and three operational notices; no scientific execution failed.',
        stopped_source_preserved=True,scientific_execution_sources_not_changed=True,new_GPU_calls=0))
    title='E386第二批5方向CPU准备与启动检查完成';changed=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']
    for name in changed:p.require((ROOT/name).read_text('utf8').count(title)==1,'Existing operational notice retained exactly once')
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-386 |' not in text,'New experiment row only')
    pos=text.index('| E-385 |');target=p.BATCH_NS+'/execution_summary_20261018_v1.json'
    row=(f'| E-386 | 第二批5方向CPU准备 | 原索引6至10；900秒整批/240秒整列硬停 | 5图完整SHA/552名称范数、560预期及首批5真实索引重放、三层停止/5启动通过 | [第二批具体方案](../{target}) | 实际仍6/20、14未知；全通过后才11/20，首批耗时非保证 | CPU{summary["CPU_seconds"]:.3f}秒；无GPU/新列/求解/更新/训练/论文修改，质量147/173 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check completed')
    p.require('27 open / 373 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU preparation task delivered, zero broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    old=p.read('logs/e384_remaining_direction_batch_20261018/batch_protocol_v1.json')
    for row in old['sources']+old['protected']:p.verify(row)
    b.no_actual_case()
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E386_CPU_SECOND5_PREPARATION_DELIVERED_NO_GPU_AUTHORITY',
        summary_binding=p.snapshot(p.BATCH_NS+'/execution_summary_20261018_v1.json')['binding'],
        completed_CPU_finalizer_binding=p.snapshot('assets/finalize_e386_second_direction_preparation_v1.py')['binding'],
        operational_completion_binding=p.snapshot(SOURCE)['binding'],original_operational_stop_binding=stop,
        workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        all_original_and_new_frozen_sources_unchanged=True,protected_manuscripts_unchanged=True,
        no_GPU_authorization_or_actual_case_created=True,current_coverage='6/20',training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E386_SECOND5_CPU_PREPARATION_AND_OPERATIONAL_DELIVERY_COMPLETE',binding=receipt,CPU_seconds=summary['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
