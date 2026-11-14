"""Independent saved-value audit; no model imports, fields, sampling or AD."""
from pathlib import Path
import hashlib
import itertools
import json
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_condition_proxy_negative_controls_20261025'
BASE=ROOT/'logs/c010_frozen_condition_residual_probe_20261025/zero_call_repair_v2'
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)

def main():
    protocol=read(OUT/'frozen_protocol_v1.json')
    prepared=read(OUT/'prepared_binding_v1.json')
    baseline=read(BASE/'score_result_v1.json')
    fields=read(OUT/'field_scores_v1.json')
    result=read(OUT/'negative_control_result_v1.json')
    worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_receipt_v1.json')
    for row in protocol['input_bindings']+list(protocol['banks'].values())+[prepared['candidate_binding'],prepared['physical_check_binding']]:
        require(sha(row['path'])==row['sha256'] and Path(row['path']).stat().st_size==row['bytes'],'Changed evidence '+row['path'])
    require(sha(OUT/'frozen_protocol_v1.json')==prepared['protocol_sha256'],'Protocol preserved')
    require(fields['actual_field_calls']==worker['actual_field_calls']==owner['actual_field_calls']==512,'Actual call count')
    require(worker['model_state_unchanged'] and worker['failure'] is None and owner['resources_closed'] and owner['exit_code']==0,'Successful frozen worker and closure')
    pairs={a:b for a,b in protocol['same_speaker_pairs'] for a,b in ((a,b),(b,a))}
    regions=('gesture141','expression51','arms24');variants=('interleaved','static_midpoint')
    expected={(v,i,j,s,t) for v,i,s,t in itertools.product(variants,range(8),protocol['seeds'],protocol['flow_times']) for j in (i,pairs[i])}
    actual=[(r['variant'],r['candidate'],r['condition'],r['seed'],r['tau']) for r in fields['raw512']]
    require(len(actual)==len(set(actual))==512 and set(actual)==expected,'Exact grid and no duplicate scores')
    require(all(r['matched']==(r['condition']==r['candidate']) for r in fields['raw512']),'Condition labels')
    with np.load(protocol['banks']['scoring_bank']['path'],allow_pickle=False) as bank,np.load(OUT/'fixed_controls_v1.npz',allow_pickle=False) as z:
        x=bank['gt_normalized'][:,:34]
        require(np.array_equal(z['original'],x),'Original array identity')
        fixed=np.array([j for k in range(15) for j in (k,k+15)]+[30,31,32,33])
        require(np.array_equal(z['interleaved'],x[:,fixed]),'Fixed interleave identity')
        require(np.array_equal(z['static_midpoint'],np.broadcast_to(x[:,15:16],x.shape)),'Fixed original midpoint identity')
    maxdiff=0.
    def same(a,b):
        nonlocal maxdiff
        maxdiff=max(maxdiff,abs(a-b));require(abs(a-b)<1e-12,'Saved aggregate mismatch')
    old={}
    for i,r in itertools.product(range(8),regions):
        scores={}
        for matched,key in ((True,'matched'),(False,'swapped')):
            vals=[x['losses'][r] for x in baseline['raw256'] if x['candidate']==i and x['matched']==matched]
            require(len(vals)==16,'Baseline grid');scores[key]=math.fsum(vals)/len(vals)
            same(scores[key],baseline['source_rows'][i]['scores'][r][key])
        old[i,r]=scores
    audit_rows=[]
    for row in result['source_rows']:
        v=row['variant'];i=row['candidate']
        for r in regions:
            s=row['scores'][r]
            vals={m:[x['losses'][r] for x in fields['raw512'] if x['variant']==v and x['candidate']==i and x['matched']==m] for m in (True,False)}
            require(all(len(a)==16 for a in vals.values()),'Control grid')
            correct,wrong=(math.fsum(vals[m])/16 for m in (True,False))
            oc=old[i,r]['matched'];ow=old[i,r]['swapped']
            margin=1e-6+2e-5*max(abs(correct),abs(oc));wm=1e-6+2e-5*max(abs(wrong),abs(ow))
            delta=correct-oc;contrast=(ow-oc)-(wrong-correct)
            for a,b in ((correct,s['control_correct']),(wrong,s['control_wrong']),(delta,s['raw_control_minus_original']),(contrast,s['contrast_original_minus_control']),(margin,s['raw_margin']),(margin+wm,s['contrast_margin'])):same(a,b)
            for key,flag in [('raw_control_preferred',delta < -margin),('raw_original_preferred',delta>margin),('contrast_original_preferred',contrast>margin+wm),('contrast_control_preferred',contrast < -margin-wm)]:require(s[key]==flag,'Decision sign mismatch')
            audit_rows.append(dict(variant=v,candidate=i,region=r,**s))
    false=0
    for v,r in itertools.product(variants,regions):
        rows=[x for x in audit_rows if x['variant']==v and x['region']==r];s=result['summary'][v][r]
        for key in ('physically_degraded','raw_original_preferred','raw_control_preferred','contrast_original_preferred','contrast_control_preferred'):require(s[key]==sum(x[key] for x in rows),'Summary count')
        count=sum(x['physically_degraded'] and x['raw_control_preferred'] for x in rows)
        require(s['raw_false_preferences']==count,'False preference count')
        if r!='arms24':false+=count
        same(math.fsum(x['control_correct'] for x in rows)/8,s['raw_mean_control']);same(math.fsum(x['original_correct'] for x in rows)/8,s['raw_mean_original'])
    require(false==result['primary_false_preferences']==13 and result['status']=='REJECT_RAW_RESIDUAL_AS_STANDALONE_QUALITY_JUDGE','Frozen decision')
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    require(all(sha(ROOT/p)==h for p,h in protected.items()),'Original articles/gate unchanged')
    audit=dict(status='SAVED_VALUES_AND_FROZEN_DECISION_AUDIT_PASS',raw_control_rows_verified=512,baseline_rows_reused=256,aggregate_max_abs_difference=maxdiff,
        fixed_input_controls_verified=True,primary_false_preferences=false,bound_inputs_unchanged=True,original_articles_and_gate_unchanged=True,
        worker_seconds=worker['worker_seconds'],owner_seconds=owner['owner_seconds'],resources_closed=owner['resources_closed'],
        new_model_calls=0,model_VJPs=0,optimizer_updates=0,new_model_generated_motion=0,training_admission=False,queued_actions=[])
    with (OUT/'completion_audit_v1.json').open('x',encoding='utf8') as f:json.dump(audit,f,indent=2,allow_nan=False)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
