# -*- coding: utf-8 -*-
"""Bounded CPU attribution of already saved real outputs; no new parameter point."""
from pathlib import Path
from decimal import Decimal, localcontext
import ast
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/compile_e378_proposal_protection_v2.py'
NS = 'logs/e378_proposal_protection_20261018_v2'
OUT = ROOT / NS


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load(name):
    return read(NS + '/' + name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 8 << 20, 'Bounded small attribution metadata')
    with (OUT / name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def prepare():
    c.framework_free();c.require(not OUT.exists(),'New CPU-only proposal protection contract')
    prior='logs/e377_saved_point_attribution_20261018/'
    receipt=read(prior+'post_delivery_checks_v1.json');requirements=read(prior+'next_CPU_proposal_protection_requirements_v1.json')
    c.require(receipt['status']=='PASS_E377_CPU_ATTRIBUTION_REPORT_AND_VISUAL_DELIVERED' and requirements['no_automatic_all145_parameter_VJPs'],'Accepted CPU protection/cost scope, no derivative acquisition')
    previous='logs/e376_saved_anchor_fixed_point_20261018/';protocol=read(previous+'protocol_v1.json');mats={x['role']:x for x in protocol['materials']}
    paths=dict(prior_CPU_compilation_stop='logs/e378_proposal_protection_20261018/CPU_outcome_v1.json',requirements=prior+'next_CPU_proposal_protection_requirements_v1.json',attribution=prior+'execution_summary_20261018_v1.json',
        protocol=previous+'protocol_v1.json',gate=previous+'native_metrics_and_full_gate_review_v1.json',
        candidate=previous+'finite_point_outputs_v1.npz',anchor=mats['anchor_raw']['binding']['path'],bank=mats['bank']['binding']['path'],
        quality=mats['quality_requirements']['binding']['path'],full_floors=mats['full_floors']['binding']['path'],
        finite_contract=mats['finite_contract']['binding']['path'],coverage=mats['quality_coverage']['binding']['path'],
        manifest='logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json',
        original_export_plan='logs/e374_current28_candidate_20261018/materialization_plan_v1.json')
    for label in ('e366_left_acceleration','e368_right_velocity','e370_all_jerk'):
        paths[label]='logs/'+label+'_preparation_20261018/execution_result_20261018_v1.json'
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,'assets/proposal_protection_e378_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py',
        'assets/probe_e376_saved_anchor_fixed_point_v1.py','assets/experimental_rollout_pair_quality_v1.py']+list(c.HELPERS))]
    sources += [x for x in protocol['sources'] if x['binding']['path'] in ('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py')]
    for row in sources+protocol['protected']:c.verify(row)
    OUT.mkdir();b=save('CPU_attribution_plan_v1.json',dict(status='FROZEN_CPU_COMPLETE_PROPOSAL_OUTPUT_PROTECTION_AND_COST_ONLY',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protocol['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=16<<20,
        direct_human_reply='好按方案进行',new_GPU_calls=0,new_parameter_VJPs=0,new_solves=0,new_parameter_points=0,new_updates=0,
        technical_repair='Preserve v1 stopped CPU compilation: historical E368 contains two VJPs, so no mixed-case costs are labelled one-VJP marginal timings. This is a new bounded CPU code repair within the accepted protection/cost task, not a GPU/model/solve retry.',scope='Compile original complete output-space protection, exact algebraic primitive bookkeeping and separately labelled unmeasured cost options; replay existing E346/E376 outputs only. No route selection, coefficients, safe radius, GPU or new model point.',training_authorized=False))
    print(json.dumps(dict(status='PASS_E378_CPU_PREPARED',binding=b)),flush=True)


def worker():
    c.framework_free();began=time.monotonic();plan,consumed=load('CPU_attribution_plan_v1.json'),load('CPU_consumed_v1.json')
    c.require(os.getppid()==consumed['parent_pid'] and os.environ.get('E378_NONCE')==consumed['nonce'],'Original owned CPU compiler')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(x.split('.')[0] in ('models','trainers') for x in sys.modules),'No model/trainer/CUDA')
        c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<16<<20,'Compiled output16MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path']);protocol=get('protocol')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.proposal_protection_e378_v1 import compile_contract
    def archive(key):
        with np.load(ROOT/plan['inputs'][key]['binding']['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    bank=archive('bank');points=dict(anchor_E346=archive('anchor')['fixed_candidate_committed'],fixed_candidate=archive('candidate')['fixed_candidate_committed'])
    contract,cost,replay=compile_contract(np,torch,bank,points,get('gate'),get('quality'),get('finite_contract'),get('coverage'),get('manifest'),get('full_floors'),budget,c.require)
    history=[]
    for label in ('e366_left_acceleration','e368_right_velocity','e370_all_jerk'):
        old=get(label)
        c.require(old['actual_parameter_VJPs'] in (1,2) and old['original_resources_closed'],'Historical actual VJP count and closed original resources; mixed batches are not one-VJP timings')
        history.append(dict(case=label,binding=plan['inputs'][label]['binding'],actual_parameter_VJPs=old['actual_parameter_VJPs'],GPU_parent_seconds=old['GPU_parent_seconds'],CPU_review_seconds=old['CPU_review_seconds'],whole_case_seconds=old['total_GPU_and_CPU_seconds']))
    cost['historical_actual_VJP_complete_case_records']=history
    cost['historical_cost_warning']='These mixed one/two-VJP cases contain setup, multiple ordinary rollouts, actual backward passes, large-map review and cleanup; not per-VJP marginal time, not forward-AD/JVP benchmarks. Multiplication by a request count is not a valid execution budget.'
    # This CPU task never rereads complete parameter gradients.
    export_plan=get('original_export_plan');big=export_plan['big_files'][:20]
    for row in big:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Full-SHA-reviewed existing20 map identities unchanged; no new large read')
    c.require([x['binding'] for x in big]==[x['binding'] for x in get('manifest')['current20_maps']],'Original20 directions preserve named map order')
    contract['existing20_parameter_direction_bindings']=[dict(binding=r['binding'],identity=r['identity']) for r in big]
    contract['parameter_information_manifest_binding']=plan['inputs']['manifest']['binding']
    bs=[]
    for name,value in [('prospective_output_protection_contract_v1.json',contract),('response_acquisition_cost_options_v1.json',cost),('two_saved_case_expression_review_v1.json',replay)]:budget();bs.append(save(name,value))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();review=dict(status='PASS_E378_COMPLETE_OUTPUT_PROTECTION_CONTRACT_AND_COST_CPU',report_bindings=bs,
        original_native_guard_count=len(contract['native_guard_rows']),canonical42_retained=len(contract['canonical42_direct_native_predicates']),
        peak_transition_count=len(contract['conjunctive_peak_transition_rows']),raw_face_coordinate_count=len(contract['conjunctive_raw_face_coordinate_rows']),
        raw_face_inequality_count=contract['raw_face_lower_and_upper_inequality_count'],original1440_retained=len(contract['original1440_other_face_floor_records']),
        existential_obligation_count=len(contract['existential_range_obligations']),existing_parameter_maps_not_reread=True,
        two_real_saved_native_profiles_reproduced=True,scalar_or_JVP_costs_not_a_runtime_guarantee=True,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_solves=0,new_parameter_points=0,new_updates=0,
        no_new_response_coefficients_or_margin_or_loss_weights=True,training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=review['status'],binding=save('CPU_attribution_review_v1.json',review),CPU_seconds=review['CPU_seconds'])),flush=True)


def run():
    c.framework_free(); plan=load('CPU_attribution_plan_v1.json'); c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU attribution, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,direct_human_reply='好按方案进行',automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Independent CPU parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Owned CPU child count/RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E378_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_attribution_review_v1.json')['status']=='PASS_E378_COMPLETE_OUTPUT_PROTECTION_CONTRACT_AND_COST_CPU','Actual saved-output CPU attribution completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU Job and process handle must close'))
    report=dict(status='PASS_E378_CPU_ATTRIBUTION_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E378_CPU_ATTRIBUTION_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_outcome_v1.json',report),errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
