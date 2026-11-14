"""JSON-only independent pooling/cost readback after the real owner has exited."""
import argparse
import json
import math
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def read(path):return json.loads(Path(path).read_text('utf8'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-root',type=Path,required=True);a=parser.parse_args()
    run=a.run_root.resolve(strict=True);root=run/'actual_run'
    p=read(run/'enabled_protocol_v1.json');token=read(root/'owner_token_v1.json')
    complete=read(root/'completion_v1.json');life=read(root/'lifecycle_v1.json');q=read(root/'quality_result_v1.json')
    require(complete['actual_fields']==38400 and complete['labels']==16 and complete['updates']==complete['AD']==0,
            'Complete actual three-track run')
    require(life['failure'] is None and life['resources_closed'] and not life['remaining_job_PIDs'],'Full runtime closure')
    gone=dict(owner=not Identity(**token['owner']).alive())
    for name in ('worker','scorer'):
        receipt=read(root/(name+'_owner_receipt_v1.json'))
        require(receipt['return_code']==0 and receipt['failure'] is None and not receipt['kernel_job_remaining'],'Successful closed stage')
        gone[name]=not Identity(**receipt['child']).alive()
    require(all(gone.values()) and read(root/'watchdog_receipt_v1.json')['reason'] is None,'All exact identities gone')
    for b in complete['bindings']:require(file_binding(b['path'])==b,'Completion-bound evidence preserved')
    rows=[]
    for i,b in enumerate(q['metric_files']):
        require(file_binding(b['path'])==b,'Bound per-case metrics');r=read(b['path'])
        require(r['identity']==p['cases'][i]['identity'],'All fixed case identities')
        label=read(root/f'label_read_{i:02d}.json')
        require(label['identity']==r['identity'] and label['ordinal']==i+1,'Exactly ordered16 label receipts')
        rows.append(r)
    require(len(rows)==16 and len({r['identity']['clip'] for r in rows})==8,'Original eight sources/two seeds')
    checks=0;maxerr=0.
    def same(actual,saved):
        nonlocal checks,maxerr
        err=abs(actual-saved);maxerr=max(maxerr,err)
        require(err<=1e-12+1e-12*max(abs(actual),abs(saved)),'Independent numeric pooling agreement')
        checks+=1
    def pool(track,getter,rms):
        # Explicit equal source weights, with each source's two draws averaged
        # first. No producer _core/_costs code is imported.
        values=[]
        for source in p['data']['development']:
            rs=[r for r in rows if r['identity']['clip']==source['clip']]
            require({r['identity']['seed'] for r in rs}==set(source['noise_seeds']),'Full source seed support')
            values.append(math.fsum(getter(r['tracks'][track]) for r in rs)/len(rs))
        value=math.fsum(values)/len(values)
        return math.sqrt(value) if rms else value
    summary={}
    for name,from_,to in [('native_vs_E9','reference','native'),('composite_vs_E9','reference','composite'),('composite_vs_native','native','composite')]:
        item=q['comparisons'][name];b=item['complete_detail_binding'];require(file_binding(b['path'])==b,'Full untruncated cost detail')
        detail=read(b['path']);core=[]
        for arm in ('left_arm','right_arm'):
            field='gesture_jerk/interior/'+arm
            core.append((field,lambda m,f=field:m['self_motion'][f]['prediction_energy'],True))
            field='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+arm
            core.append((field,lambda m,f=field:m['native173'][f],False))
        core.append(('combined_arm_pose_RMS',lambda m:math.fsum(m['native173']['component_mse/gesture_pose/full/'+arm]
                     for arm in ('left_arm','right_arm'))/2,True))
        for (metric,getter,rms),saved in zip(core,item['core']):
            require(metric==saved['metric'],'Original core ordering')
            x,y=pool(from_,getter,rms),pool(to,getter,rms);same(x,saved['baseline']);same(y,saved['candidate'])
            require((x>0 and y<=.95*x)==saved['passed'],'Unchanged core gate')
        expected=[];regressions=[]
        for r in rows:
            for profile in ('native173','segment_errors','world_hand_errors'):
                for metric,x in r['tracks'][from_][profile].items():
                    y=r['tracks'][to][profile][metric]
                    d=dict(clip=r['identity']['clip'],seed=r['identity']['seed'],metric=profile+'/'+metric,
                           baseline=x,candidate=y,delta=y-x)
                    expected.append(d)
                    if y>x:regressions.append(d)
        require(expected==detail['all_cost_differences'] and regressions==detail['regressions'],'Every original cost difference and regression retained')
        require(len(expected)==item['cost_coordinates'] and len(regressions)==item['regression_count'],'Complete cost counts')
        gate='DEVELOPMENT_SCREEN_PASS_ONLY' if not regressions and all(v['passed'] for v in item['core']) else 'JOINT_QUALITY_STOP'
        require(gate==item['gate']==detail['gate'],'Full joint decision reproduced')
        checks+=len(expected)+len(regressions)+1
        summary[name]=dict(core=item['core'],regressions=len(regressions),cost_coordinates=len(expected),gate=gate)
    original=p.get('absolute_budget_origin')
    require(original is not None and token['worker_deadline']==original['worker_deadline']
        and token['watchdog_deadline']==original['watchdog_deadline'] and token['owner_deadline']==original['owner_deadline'],
        'Technical restart did not reset original absolute clocks')
    result=dict(status='INDEPENDENT_JSON_POOLING_AND_COMPLETE_COST_READBACK_PASS',checks=checks,max_scalar_abs_error=maxerr,
        summary=summary,original_clocks_preserved=True,all_exact_compute_identities_gone=gone,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        actual_full_run_fields=38400,actual_full_run_labels=16,original_zero_model_failure_preserved=True,
        physical_math_not_recomputed=True,default_inference_changed=False,training_authorized=False,
        original_E140_quality_STOP_unchanged=True,independent_confirmation=False,queued_actions=[],
        verified_UTC=datetime.now(timezone.utc).isoformat(),bindings=[file_binding(Path(__file__)),file_binding(root/'completion_v1.json'),file_binding(root/'quality_result_v1.json')])
    bounded_json(run/'independent_readback_v1.json',result)
    print(json.dumps(dict(status=result['status'],checks=checks,summary=summary),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
