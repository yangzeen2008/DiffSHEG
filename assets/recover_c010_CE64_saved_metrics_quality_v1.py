"""Recover the failed bounded publication from saved metrics, never rescore labels.

Original worker/scorer failure receipts remain unchanged. Native decision code
executes on already saved scalar metrics. Large detail lists are split into
bounded files and reconstructed exactly before acceptance.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import textwrap
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_es_owned_process import Identity,bounded_json,file_binding,require


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    folder=parser.parse_args().run_root.resolve(strict=True);root=folder/'actual_run';out=folder/'saved_metrics_quality_recovery_v1'
    require(not out.exists(),'One separate saved-metrics recovery only')
    start=time.monotonic()
    import psutil
    def check():require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<1<<30,'CPU60s/1GiB bound')
    p=R.load(folder/'enabled_protocol_v1.json');R.sources(p)
    token=R.read(root/'owner_token_v1.json');life=R.read(root/'lifecycle_v1.json')
    wr=R.read(root/'worker_owner_receipt_v1.json');sr=R.read(root/'scorer_owner_receipt_v1.json')
    final=R.read(folder/'automatic_finalizer_started_v1.json')
    for identity in (token['owner'],wr['child'],sr['child'],final['identity']):
        require(not Identity(**identity).alive(),'All original exact processes gone')
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and not wr['kernel_job_remaining']
        and not sr['kernel_job_remaining'] and wr['return_code']==0 and wr['failure'] is None
        and sr['return_code']==1,'Original native worker succeeded, scorer publication failed and closed')
    stderr=(root/'scorer_stderr.txt').read_text('utf8')
    require("bounded_json(root/'quality_result_v1.json',result)" in stderr and 'ValueError: Bounded JSON output' in stderr
        and not (root/'quality_result_v1.json').exists() and not (root/'completion_v1.json').exists(),
        'Only known final bounded-publication failure; preserve absent native completion')
    w=R.read(root/'generation_result_v1.json');cpu=R.read(root/'CPU_readback_v1.json')
    require(w['failure'] is None and (w['fields'],w['AD_completed'],w['updates'])==(62432,5,5)
        and w['absolute_steps']==dict(C=64,E=64) and w['pending_AD'] is w['pending_update'] is None,
        'Exact complete native compute')
    require(cpu['worker_binding']==file_binding(root/'generation_result_v1.json') and cpu['development_label_reads']==32
        and all(x['protocol_sha256']==R.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,cpu,life)),
        'Native pre-existing saved metric readback identity')
    require(cpu['audits']['C']['block_steps']==128 and cpu['audits']['E']['block_steps']==20
        and cpu['prior_E_audit_binding']==p['carried_E']['audit_binding'],'Full lineage consists of accepted prefix and new suffix')
    barrier=R.read(root/'all32_prelabel_barrier_v1.json')
    require(barrier['status']=='ALL32_RAW_AND_ADAM_PRELABEL_PASS' and barrier['development_label_reads']==0
        and len(barrier['arrays'])==32 and barrier['audits']==cpu['audits'],'Existing original all32 barrier')
    fixed=[root/n for n in ('generation_result_v1.json','CPU_readback_v1.json','metrics_v1.json','strength_and_ES_v1.json',
        'all32_prelabel_barrier_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','scorer_stderr.txt')]
    labels=[]
    for family,base in [('C',0),('E',16)]:
        require(len(w['branches'][family]['quality_cases'])==16,'All original final captures saved')
        for i,case in enumerate(p['cases']):
            path=root/('label_'+family+'_'+str(i)+'.json');row=R.read(path)
            require(row==dict(identity=case['identity'],ordinal=base+i+1,role='post_worker_development_quality'),
                'Existing native final label ordinal and identity')
            labels.append(path)
            for key in ('arrays_binding','component_manifest_binding'):
                b=w['branches'][family]['quality_cases'][i][key]
                require(file_binding(b['path'])==b,'Existing native capture bytes preserved')
    for b in barrier['arrays']:require(file_binding(b['path'])==b,'All previously checked arrays preserved')
    old_ES_path=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026/result_v1.json'
    bindings=[file_binding(x) for x in fixed+labels+[old_ES_path,Path(__file__),Path(p['protocol_file'])]]
    bindings += [p['old_metrics'][family] for family in ('C','E')]
    source_path=ROOT/'utils/c010_ce64_e59_score_v1.py';bindings.append(file_binding(source_path))
    out.mkdir(exist_ok=False)
    bounded_json(out/'plan_v1.json',dict(status='SAVED_SCALAR_DECISIONS_ONLY_NO_LABEL_REPLAY',bindings=bindings,
        CPU_seconds=60,RSS_bytes=1<<30,output_bytes=32<<20,new_fields=0,new_AD=0,new_updates=0,new_label_parses=0))
    metrics=R.read(root/'metrics_v1.json')['recipes'];strength=R.read(root/'strength_and_ES_v1.json')
    strength_rows={f:strength['strength'][f] for f in ('C','E')}
    old_metrics={f:R.read(p['old_metrics'][f]['path'])['cases'] for f in ('C','E')}
    for family in ('C','E'):
        require(len(metrics[family])==16 and len(strength_rows[family])==16,'Complete saved scalar support')
        for i,row in enumerate(metrics[family]):
            require({k:row[k] for k in p['cases'][i]['identity']}==p['cases'][i]['identity']
                and row['endpoint_update']==64 and row['protected_values_equal'] is True
                and row['baseline']==old_metrics[family][i]['baseline'],'Original support, protection and full E9 parity')
    from utils.c010_es_control_evaluation import _core,_costs
    source=source_path.read_text('utf8');module=ast.parse(source)
    function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='score')
    body=ast.get_source_segment(source,function)
    native=textwrap.dedent(body[body.index("    clips=[r['clip']"):body.index("    bounded_json(root/'metrics_v1.json'")])
    namespace=dict(p=p,metrics=metrics,strength_rows=strength_rows,old_metrics=old_metrics,math=math,_core=_core,_costs=_costs)
    exec(compile(native,'<unchanged_native_saved_scalar_decisions>','exec'),namespace)
    result=namespace['result'];raw=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
    require(len(raw)>8<<20,'Reproduce original exact oversized result, not a new scoring failure')
    # The decision math above is unmodified. Only its storage representation changes.
    def pack(value,path=()):
        check()
        if isinstance(value,dict):
            packed={}
            for key,item in value.items():
                if key in ('regressions','all_cost_differences'):
                    require(isinstance(item,list),'Only original detail lists are sharded')
                    parts=[]
                    for i in range(0,len(item),256):
                        dest=out/('_'.join(path+(key,))+('_part_'+str(i//256).zfill(3)+'.json'))
                        bounded_json(dest,item[i:i+256]);parts.append(file_binding(dest))
                    packed[key]=dict(storage='bounded_json_shards_v1',length=len(item),sha256=canonical(item),parts=parts)
                else:packed[key]=pack(item,path+(key,))
            return packed
        if isinstance(value,list):return [pack(v,path) for v in value]
        return value
    packed=pack(result);bounded_json(out/'quality_result_index_v1.json',packed)
    def unpack(value):
        if isinstance(value,dict) and value.get('storage')=='bounded_json_shards_v1':
            restored=[]
            for b in value['parts']:
                require(Path(b['path']).resolve().is_relative_to(out) and file_binding(b['path'])==b,'Bounded local shard binding')
                restored.extend(R.read(b['path']))
            require(len(restored)==value['length'] and canonical(restored)==value['sha256'],'All detail rows exactly retained')
            return restored
        if isinstance(value,dict):return {k:unpack(v) for k,v in value.items()}
        if isinstance(value,list):return [unpack(v) for v in value]
        return value
    require(unpack(R.read(out/'quality_result_index_v1.json'))==result,'Lossless full original decision reconstruction')
    old_ES=R.read(old_ES_path);ES={}
    for family in ('C','E'):
        rows=[x for x in strength['development_pair_ES'] if x['family']==family]
        require(len(rows)==8 and len({x['clip'] for x in rows})==8,'Exactly original eight saved development pairs')
        before=math.fsum(row['values'][family+'32']['FP64']['score'] for row in old_ES['rows'])/8
        after=math.fsum(row['values']['score'] for row in rows)/8
        ES[family]=dict(saved32_mean=before,current64_mean=after,relative_delta=None if before==0 else after/before-1)
    summary=dict(status='SAVED_METRICS_FIXED_QUALITY_RECOVERED_ORIGINAL_RUN_STOP_RETAINED',
        recipes={f:dict(gate=result['recipes'][f]['gate'],interpretation=result['recipes'][f]['interpretation'],
            vs_E9=dict(core=result['recipes'][f]['core'],regression_count=len(result['recipes'][f]['regressions'])),
            vs_own32=dict(core=result['recipes'][f]['versus_own32']['core'],regression_count=len(result['recipes'][f]['versus_own32']['regressions'])),
            physical_jerk_correction=result['recipes'][f]['strength'],development_pair_ES=ES[f]) for f in ('C','E')},
        E64_vs_C64=dict(core=result['E64_vs_C64']['core'],regression_count=len(result['E64_vs_C64']['regressions'])),
        finite_E_incremental_support=result['finite_E_incremental_support'],owner_seconds=life['owner_seconds'],resources_closed=True,
        original_native_completion=False,original_failure=life['failure'],oversized_native_result_bytes=len(raw),
        original_file_limit_bytes=8<<20,lossless_full_decision_sha256=canonical(result),
        restored_all_records=True,formulas_and_tolerances_unchanged=True,new_model_calls=0,new_fields=0,new_AD=0,
        new_optimizer_updates=0,new_development_label_parses=0,original_development_label_parses=32,
        absolute_steps=dict(C=64,E=64),new_attempt_fields=62432,new_attempt_updates=5,
        prior_E_confirmed_fields=129600,prior_E_updates=27,prior_C_fields=51488,prior_C_updates=32,
        actual_total_fields='UNKNOWN_INTERRUPTED_PREFIX',combined_confirmed_fields_lower_bound=243520,
        combined_updates=64,separate_attempts=3,training_sufficiency_established=False,independent_confirmation=False,
        automatic_retry=False,automatic_extension=False,queued_actions=[],
        bindings=[file_binding(out/'plan_v1.json'),file_binding(out/'quality_result_index_v1.json')])
    bounded_json(out/'summary_v1.json',summary)
    for b in bindings:require(file_binding(b['path'])==b,'All original and saved metrics unchanged')
    require(not (root/'quality_result_v1.json').exists() and not (root/'completion_v1.json').exists(),
        'Original failed publication preserved')
    require(sum(q.stat().st_size for q in out.iterdir() if q.is_file())<32<<20,'Separate recovery output cap')
    check()
    bounded_json(out/'acceptance_v1.json',dict(status='CPU_SAVED_METRIC_RECOVERY_AND_LOSSLESS_SHARDS_PASS',
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        new_model_calls=0,new_fields=0,new_AD=0,new_updates=0,new_label_parses=0,
        full_original_result_bytes=len(raw),all_rows_preserved=True,original_sources_preserved=True,
        original_run_failure_preserved=True,summary_binding=file_binding(out/'summary_v1.json')))
    print(json.dumps(dict(status=summary['status'],oversized_bytes=len(raw),gates={f:summary['recipes'][f]['gate'] for f in ('C','E')},
        new_updates=0,new_label_parses=0,finite_E_incremental_support=summary['finite_E_incremental_support']),ensure_ascii=False))


if __name__=='__main__':main()
