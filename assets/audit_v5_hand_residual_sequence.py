"""E146: diagnose archived E145 labels; no candidate tuning or model calls."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import time
import numpy as np
import v5_committed_sequence_audit as s
import analyze_v5_hand_history_groups as a

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
DATA=BASE/'hand_history_distribution_v1'
LABELS=BASE/'hand_residual_target_v1'
OUT=BASE/'hand_residual_sequence_v1'
MODELS=('e9','gesture_only')
GROUPS=a.GROUPS


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def freeze():
    assert not OUT.exists()
    assert read(LABELS/'summary.json')['status']=='TARGET_FAIL_STOP'
    assert read(LABELS/'verification.json')['summary_sha256']==sha(LABELS/'summary.json')
    assert read(DATA/'verification.json')['summary_sha256']==sha(DATA/'summary.json')
    files=[DATA/n for n in ('data.npz','e9.npy','gesture_only.npy','protocol.json','summary.json','verification.json')]
    files += [LABELS/n for n in ('protocol.json','summary.json','verification.json','next_step.json','e9_oracle.npy','gesture_only_oracle.npy','e9_bounded_correction.npy','gesture_only_bounded_correction.npy')]
    sources=['assets/v5_committed_sequence_audit.py','assets/audit_v5_hand_residual_sequence.py',
             'assets/verify_v5_hand_residual_sequence.py','tests/regression/committed_sequence_audit_checks.py',
             'assets/analyze_v5_hand_history_groups.py','assets/run_v5_memorization_benchmark.py',
             'utils/window_stitching.py','datasets/beat_bvh_layout.py']
    protocol={'experiment':'E-146','status':'FROZEN_BEFORE_DERIVED_SEQUENCE_METRICS',
              'utc':datetime.now(timezone.utc).isoformat(),
              'scope':'Archived E145 failure analysis plus reusable CPU gate. Not a new target, fit, output repair or closed-loop simulation.',
              'hypotheses':['An unmodified next prefix need not match the previous corrected committed frames.',
                            'Local boundary metrics equal physical emitted metrics only with the relevant history identity.',
                            'A time-varying pose correction can add movement; preserve exact vector energy and cross terms.'],
              'contract':{'shape':[4,16,34,192],'known_prefix':20,'stride':10,'lookahead':4,
                          'sequence':'Concatenate each window [20:30], giving 160 frames per clip; initial20 and all lookahead excluded.',
                          'self_history':'next[0:20] must equal previous[10:30] exactly; contract mismatch fails any own-history rollout claim.',
                          'boundary_support':'At emitted boundary b=10,20,...150, use frames b-3:b+3; compare current-window frames17:23.',
                          'jerk_partition':'All 157 four-frame stencils =112 within-window +45 crossing a boundary.',
                          'groups':{k:list(v) for k,v in GROUPS.items()}},
              'statistics':['SO3 history mismatch; raw normalized exactness; pooled and each source clip.',
                            'Actual emitted boundary vs local: entry angle, jerk and matched jerk error.',
                            'Full emitted pose, speed, jerk; RMS energy partition.',
                            'Within-commit velocity/excursion energy delta=2<v,d>+<d,d>, per hand and clip.',
                            'At each physical join, added correction rotation equals the negative prior bounded static correction in magnitude.'],
              'controls':['GT windows and both actual E144 rollouts must pass history identity and local/physical equality.',
                          'All nonfinger channels remain exactly equal in emitted sequences.',
                          'Independent matrix reconstruction and all regression tests must pass.'],
              'resources':{'device':'cpu','max_seconds':120,'new_model_windows':0,'optimizer_updates':0},
              'reserved_sources_read':False,'sealed_outputs_read':False,
              'input_hashes':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files},
              'source_hashes':{p:sha(ROOT/p) for p in sources},
              'stop_rule':'E145 remains rejected regardless of descriptive results. No parameter sweep, label replacement or reserved-source read.'}
    OUT.mkdir();write(OUT/'protocol.json',protocol)
    print(json.dumps({'status':protocol['status'],'protocol_sha256':sha(OUT/'protocol.json')},indent=2))


def one_panel(values,target,bank):
    local,actual=s.boundary_supports(values)
    _,truth=s.boundary_supports(target)
    before=values[:,:-1,10:30];after=values[:,1:,:20]
    error=s.relative(s.rotations(before,bank),s.rotations(after,bank))
    return {'history':s.history_contract(values),
            'groups':{name:{'history_mismatch_rms_deg':s.rms(error[...,ids,:],True),
                            'local_boundary':s.boundary_metrics(local,truth,bank,ids),
                            'emitted_boundary':s.boundary_metrics(actual,truth,bank,ids),
                            'emitted_sequence':s.sequence_metrics(values,target,bank,ids)} for name,ids in GROUPS.items()}}


def run():
    start=time.perf_counter();protocol=read(OUT/'protocol.json')
    assert not (OUT/'run_started.json').exists()
    for path,expected in {**protocol['input_hashes'],**protocol['source_hashes']}.items():assert sha(ROOT/path)==expected,path
    write(OUT/'run_started.json',{'utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(OUT/'protocol.json')})
    bank=dict(np.load(DATA/'data.npz',allow_pickle=False));target=bank['target']
    assert list(target.shape)==protocol['contract']['shape']
    s.require_self_history(target)
    local,emitted=s.boundary_supports(target);np.testing.assert_array_equal(local,emitted)
    gt=one_panel(target,target,bank);models={}
    nonfinger=sorted(set(range(192))-{3*j+k for j in GROUPS['finger'] for k in range(3)})
    prior=read(LABELS/'summary.json')
    for model in MODELS:
        base=np.load(DATA/(model+'.npy'),allow_pickle=False)
        oracle=np.load(LABELS/(model+'_oracle.npy'),allow_pickle=False)
        s.require_self_history(base)
        local,emitted=s.boundary_supports(base);np.testing.assert_array_equal(local,emitted)
        np.testing.assert_array_equal(s.committed_sequence(base)[...,nonfinger],s.committed_sequence(oracle)[...,nonfinger])
        branches={}
        for name,values in (('proposal',base),('offline_target',oracle)):
            branches[name]={'pooled':one_panel(values,target,bank),
                            'clips':[one_panel(values[i:i+1],target[i:i+1],bank) for i in range(4)]}
        energy={'pooled':{g:s.activity_energy(base[:,1:],oracle[:,1:],bank,ids) for g,ids in GROUPS.items()},
                'clips':[{g:s.activity_energy(base[i:i+1,1:],oracle[i:i+1,1:],bank,ids) for g,ids in GROUPS.items()} for i in range(4)]}
        failures=[]
        for gate in prior['models'][model]['failed_gates']:
            clip,phase,group,test=gate['name'].split('.')
            assert phase=='following'
            metric=test.replace('_log_distance_increase','')
            failures.append({'name':gate['name'],'gate':gate,'energy':energy['clips'][int(clip[4:])][group][metric]})
        models[model]={'branches':branches,'activity_energy':energy,'prior_failed_activity_gates':failures}
        assert time.perf_counter()-start<protocol['resources']['max_seconds']
    result={'experiment':'E-146','status':'ARCHIVED_TARGET_SEQUENCE_AUDIT_COMPLETE',
            'gt_control':gt,'models':models,'protocol_sha256':sha(OUT/'protocol.json'),
            'elapsed_seconds':time.perf_counter()-start,'new_model_windows':0,'optimizer_updates':0,
            'reserved_sources_read':False,'sealed_outputs_read':False,'actual_candidate_rollout':False,
            'interpretation':'Concatenation diagnoses archived labels only. It is neither a model response to corrected history nor a deployable correction. E145 remains stopped.'}
    write(OUT/'summary.json',result)
    write(OUT/'status.json',{'stage':result['status'],'active_model_work':False,'independent_verification':'PENDING'})
    print(json.dumps({'status':result['status'],'elapsed_seconds':result['elapsed_seconds'],
                      'models':{m:{'history':v['branches']['offline_target']['pooled']['history'],
                                   'finger':{name:branch['pooled']['groups']['finger'] for name,branch in v['branches'].items()}}
                                for m,v in models.items()}},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('freeze','run'))
    args=parser.parse_args();freeze() if args.mode=='freeze' else run()
