"""New 32-to64 fixed-monitor and saved-energy analysis; no model or labels.

This is a posthoc descriptive analysis of four fixed training monitor sources,
eight fixed development clips, and previously computed jerk energies. It is
not another objective candidate, convergence test, or independent evaluation.
"""
from decimal import Decimal,localcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require

RUN=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
C64=ROOT/'logs/c010_CE64_authorized_single_20261026T113809Z'
E32=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
C32=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z'
OUT=ROOT/'logs/c010_CE64_matched_monitor_alignment_CPU_r2_20261027'


def read(path):
    path=Path(path);require(path.stat().st_size<8<<20,'Small saved JSON only')
    return json.loads(path.read_text('utf8'))


def main():
    start=time.monotonic();require(not OUT.exists(),'Exclusive new scalar analysis')
    import psutil
    def check():require(time.monotonic()-start<15 and psutil.Process().memory_info().rss<128<<20,'CPU15s/128MiB bound')
    pE32=read(E32/'enabled_learning_protocol_v2.json');pC64=read(C64/'enabled_protocol_v2.json')
    pE64=read(RUN/'enabled_protocol_v1.json')
    require(pE32['data']==pC64['data']==pE64['data'],'Same registered sources and roles')
    specs=[]
    def task_spec(state,root,t):
        suffix='ES_readout' if t['kind']=='endpoint_monitor' else 'graph_readout'
        specs.append(dict(state=state,path=root/('task_'+str(t['index'])+'_'+suffix+'_v1.json')))
    for i in range(77,81):specs.append(dict(state='C32',path=C32/'actual_run'/('task_'+str(i)+'_graph_readout_v1.json')))
    for t in pC64['tasks']:
        if t['family']=='C' and t['kind'] in ('original_monitor','endpoint_monitor'):
            task_spec('C'+str(t['step']),C64/'actual_run/C',t)
    for t in pE32['tasks']:
        if t['kind'] in ('original_monitor','endpoint_monitor'):task_spec('E32',E32/'learning_actual',t)
    for t in pE64['tasks']:
        if t['kind'] in ('original_monitor','endpoint_monitor'):task_spec('E64',RUN/'actual_run/E',t)
    require(len(specs)==32,'Eight fixed monitor records at each of four states')
    quality_path=RUN/'saved_metrics_quality_recovery_v1/summary_v1.json'
    old_strength_path=E32/'quality_actual/strength_v1.json'
    new_strength_path=RUN/'actual_run/strength_and_ES_v1.json'
    dev_old_path=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026/result_v1.json'
    paths=[s['path'] for s in specs]+[quality_path,old_strength_path,new_strength_path,dev_old_path,
        E32/'enabled_learning_protocol_v2.json',C64/'enabled_protocol_v2.json',RUN/'enabled_protocol_v1.json',Path(__file__)]
    bindings=[file_binding(p) for p in paths]
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json',dict(status='POSTHOC_NEW64_FIXED_MONITORS_AND_DERIVED_ALIGNMENT_ONLY',
        bindings=bindings,training_sources=4,development_clips=8,CPU_seconds=15,RSS_bytes=128<<20,
        new_model_calls=0,new_fields=0,new_AD=0,new_updates=0,new_label_payload_reads=0,
        no_new_quality_gate=True,prior_E32_alignment_used_only_as_existing_baseline=True))
    records={};contract={};raw_rows=[]
    for spec in specs:
        check();row=read(spec['path']);t=row['task'];state=spec['state'];kind=t['kind'];i=t['source_index']
        require(t['step']==int(state[1:]) and kind in ('original_monitor','endpoint_monitor') and i in range(4),
            'Exact registered monitor task')
        key=(state,kind,i);require(key not in records,'No duplicate fixed monitor')
        signature={k:t[k] for k in ('source_index','kind','seeds','field_cap')}
        counterpart=(kind,i)
        if counterpart in contract:require(signature==contract[counterpart],'Same seeds and input index across branch and budget')
        else:contract[counterpart]=signature
        values=row['values'];require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()),'Finite saved monitor scalars')
        require(row['optimizer_completion_claimed'] is False,'Monitor does not claim an update')
        if kind=='endpoint_monitor':
            expected={k:pE64['data']['train'][i][k] for k in ('clip','source_speaker_id','window_indices')}
            receipt=row['pair_receipt']
            require(receipt['source_identity']==expected and receipt['pair_seed']==t['seeds'][0]
                and receipt['cold_start_each'] and receipt['own_observed_histories_checked']
                and receipt['head_shared_and_unchanged'] and receipt['labels_read_after_both_returns']
                and receipt['optimizer_updates']==0,'Native matched own-history pair receipt')
            require(math.isclose(values['full_ES'],values['attraction']-values['repulsion'],abs_tol=5e-8,rel_tol=0),'Original ES decomposition with FP32 rounding')
        records[key]=values;raw_rows.append(dict(state=state,task=signature,values=values,binding=file_binding(spec['path'])))
    for state in ('C32','C64','E32','E64'):
        require(sum(k[0]==state for k in records)==8,'All four original and four ES monitors')
    train_keys={(r['clip'],tuple(r['window_indices'])) for r in pE64['data']['train']}
    dev_keys={(r['clip'],tuple(r['window_indices'])) for r in pE64['data']['development']}
    require(len(train_keys)==4 and len(dev_keys)==8 and not train_keys&dev_keys,'Training and development monitor identities distinct')
    def comparison(before,after,term):
        a=math.fsum(before)/len(before);b=math.fsum(after)/len(after)
        return dict(term=term,before=a,after=b,delta=b-a,relative_change=None if a==0 else b/a-1,
            decrease_sources=sum(y<x for x,y in zip(before,after)),increase_sources=sum(y>x for x,y in zip(before,after)),
            source_deltas=[y-x for x,y in zip(before,after)])
    monitors={}
    for family in ('C','E'):
        parts={}
        for kind in ('original_monitor','endpoint_monitor'):
            terms=list(records[(family+'32',kind,0)])
            for term in terms:
                a=[records[(family+'32',kind,i)][term] for i in range(4)]
                b=[records[(family+'64',kind,i)][term] for i in range(4)]
                parts[kind+'/'+term]=comparison(a,b,term)
        d=parts['endpoint_monitor/full_ES']['delta']
        attraction=parts['endpoint_monitor/attraction']['delta'];repulsion=parts['endpoint_monitor/repulsion']['delta']
        require(abs(d-(attraction-repulsion))<5e-8,'Aggregate fixed ES component identity')
        parts['ES_component_accounting']=dict(attraction_change=attraction,repulsion_change=repulsion,
            score_change=d,rounding_residual=d-(attraction-repulsion))
        monitors[family]=parts
    quality=read(quality_path);old_strength=read(old_strength_path);new_strength=read(new_strength_path);devold=read(dev_old_path)
    require(quality['status']=='SAVED_METRICS_FIXED_QUALITY_RECOVERED_ORIGINAL_RUN_STOP_RETAINED','Accepted recovered64 quality source')
    development={}
    for family in ('C','E'):
        old={r['identity']['clip']:r['values'][family+'32']['FP64'] for r in devold['rows']}
        new={r['clip']:r['values'] for r in new_strength['development_pair_ES'] if r['family']==family}
        names=[r['clip'] for r in pE64['data']['development']];require(set(old)==set(new)==set(names),'All fixed eight paired development scores')
        development[family]={term:comparison([old[c][term] for c in names],[new[c][term] for c in names],term)
            for term in ('score','attraction','repulsion')}
    alignment={};precision_checks=[]
    for side in ('left_arm','right_arm'):
        prior=old_strength['summary']['arms'][side];ref=prior['E9_energy']
        newref=math.fsum(r['arms'][side]['reference_energy'] for r in new_strength['strength']['E'])/16
        require(newref==ref,'Exact common reference energy')
        core=next(r for r in quality['recipes']['E']['vs_E9']['core'] if r['metric']=='gesture_jerk/interior/'+side)
        require(math.isclose(core['baseline']**2,ref,rel_tol=1e-12),'Same saved pooled geometry')
        candidate32=prior['E32_energy'];candidate64=core['candidate']**2
        correction64=math.fsum(r['arms'][side]['correction_energy'] for r in new_strength['strength']['E'])/16
        by_step={}
        for step,candidate,correction in [(32,candidate32,prior['correction_energy']),(64,candidate64,correction64)]:
            rho=math.sqrt(correction/ref);cross=(candidate-ref-correction)/2
            cosine=cross/math.sqrt(ref*correction)
            bound=16*(math.ulp(ref)+math.ulp(candidate)+math.ulp(correction))/(2*math.sqrt(ref*correction))
            with localcontext() as ctx:
                ctx.prec=70;r,c,d=map(Decimal.from_float,(ref,candidate,correction))
                exact=float((c-r-d)/(Decimal(2)*(r*d).sqrt()))
            require(-1<=cosine<=1 and abs(cosine-exact)<=bound and bound<1e-8,'Derived cosine stable under scalar roundoff')
            relative_RMS=math.sqrt(candidate/ref)-1
            identity_RMS=math.sqrt(1+2*rho*cosine+rho*rho)-1
            require(math.isclose(relative_RMS,identity_RMS,abs_tol=2e-15,rel_tol=0),'Saved jerk energy identity')
            by_step[str(step)]=dict(reference_energy=ref,candidate_energy=candidate,correction_energy=correction,
                rho=rho,derived_pooled_cosine=cosine,cosine_roundoff_guard=bound,
                normalized_parallel_component=rho*cosine,perpendicular_correction_energy_fraction=1-cosine*cosine,
                actual_RMS_relative_change=relative_RMS,
                same_norm_ideal_RMS_reduction_bound=rho,not_a_gain_or_projection_proposal=True)
            precision_checks.append(dict(side=side,step=step,float_cosine=cosine,Decimal70_cosine=exact,absolute_error=abs(cosine-exact),bound=bound))
        alignment[side]=by_step
    for b in bindings:require(file_binding(b['path'])==b,'Saved inputs and code preserved')
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers') for n in sys.modules),'Standard-library scalar analysis only')
    check()
    result=dict(status='NEW64_MATCHED_FIXED_MONITOR_AND_DERIVED_JERK_ALIGNMENT_COMPLETE',
        matched_training=monitors,development=development,E_jerk_alignment=alignment,precision_checks=precision_checks,
        training_sources=4,development_clips=8,development_draws=16,training_and_development_identities_distinct=True,
        quality_gate_unchanged=True,training_sufficiency_established=False,objective_mismatch_uniquely_identified=False,
        FM_intrinsic_jitter_established=False,independent_confirmation=False,
        no_monotonic_learning_curve_or_generalization_test=True,original_quality_STOP_preserved=True,
        new_model_calls=0,new_fields=0,new_AD=0,new_optimizer_updates=0,new_label_payload_reads=0,
        automatic_extension=False,queued_actions=[],CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,bindings=[file_binding(OUT/'plan_v1.json')])
    bounded_json(OUT/'matched_records_v1.json',raw_rows);bounded_json(OUT/'result_v1.json',result)
    print(json.dumps(dict(status=result['status'],train_ES_relative={f:monitors[f]['endpoint_monitor/full_ES']['relative_change'] for f in ('C','E')},
        dev_ES_relative={f:development[f]['score']['relative_change'] for f in ('C','E')},
        E64_cosines={s:alignment[s]['64']['derived_pooled_cosine'] for s in alignment},
        new_models=0,new_updates=0,new_labels=0),ensure_ascii=False))


if __name__=='__main__':main()
