# -*- coding: utf-8 -*-
"""Small-file delivery checks after the one owned GPU/CPU case has ended."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e370_all_jerk_v1 as p

def main():
    p.common.framework_free();summary=p.load('execution_result_20261018_v1.json');protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));print(json.dumps(commands[-1],ensure_ascii=False),flush=True);p.require(result.returncode==0,'Workbench command completes')
    p.require('27 open / 355 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One actual case task recorded and no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for x in protocol['sources']+protocol['protected']+list(plan['inputs'].values()):p.verify(dict(binding=x['binding'],identity=x['identity']))
    for x in plan['big_files']+plan['existing_current19_files']:p.require(p.common.identity(p.common.plain(ROOT/x['binding']['path']))==x['identity'],'All67 preexisting full map identities unchanged')
    receipts=['execution_result_20261018_v1.json','execution_result_delivery_v1.json','root_coordinator_outcome_v1.json','coordinator_result_v1.json'];maps=[]
    passed=summary['status']=='PASS_E370_ONE_REAL_ALL_JERK_VJP_AND_FULL_CPU_REVIEW'
    if passed:
        receipts+=['author_review_v1.json','actual_outcome_v1.json','fixed48_current20_and_recovered28_information_v1.json','next_CPU_all_jerk_interaction_requirements_v1.json']
        w=p.load('worker_result_v1.json')
        for m in w['gradient_maps']:
            stat=p.common.plain(ROOT/m['binding']['path']);p.require(stat.st_size==m['binding']['bytes'],'Full reviewed new map remains an ordinary file of the recorded size');receipt=p.load(m['label']+'_map_receipt_v1.json');p.require(receipt['gradient_map']==m,'Durable export receipt unchanged')
            maps.append(dict(binding=m['binding'],identity_observed_after_full_CPU_review=p.common.identity(stat),receipt_binding=p.snapshot(p.NS+'/'+m['label']+'_map_receipt_v1.json')['binding']))
        p.require(summary['current_metric_derivative_coverage_after']==28 and summary['new_parameter_points']==summary['new_correction_solves']==summary['new_updates']==0 and summary['original_resources_closed'],'Exactly one gradient and no new support recovery; no new point or solve')
        p.require(summary['all26_current_failed_metrics_have_derivatives'] and not summary['all173_quality_metrics_passed'] and summary['current_failed_with_derivatives']==26 and summary['current_passing_with_derivatives']==2 and summary['current_unmeasured_failed_derivatives']==0 and summary['current_unmeasured_passing_derivatives']==145,'Failed-derivative completeness is separate from actual quality acceptance')
    b=p.save('execution_result_post_delivery_checks_v1.json',dict(status='PASS_E370_ACTUAL_RESULT_POST_DELIVERY_CHECKS',actual_case_passed=passed,workbench_commands=commands,actual_receipt_bindings=[p.snapshot(p.NS+'/'+name)['binding'] for name in receipts],operational_bindings=[p.snapshot(x)['binding'] for x in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md')],all_frozen_sources_and_protected_files_unchanged=True,all67_preexisting_full_map_identities_unchanged=True,new_map_metadata=maps,full68_file_SHA_review_completed_inside_original_budget=passed,no_large_file_SHA_reread_after_owned_case=True,original_resources_closed=summary['original_resources_closed'],new_parameter_points=0,new_correction_solves=0,new_updates=0,automatic_later_batches=False,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E370_POST_DELIVERY',binding=b)),flush=True)

if __name__=='__main__':main()
