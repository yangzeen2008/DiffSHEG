"""One affected fake-data/API control; never reads real arrays or a model."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assets import c010_matched_exposure_training_v1 as M
from assets.c010_antithetic_learning_backend_v1 import Counters


def main():
    import numpy as np
    import psutil
    began = time.monotonic()
    out = ROOT/'logs/c010_matched_exposure_implementation_CPU_20261108_v1'
    out.mkdir(exist_ok=False)
    me = psutil.Process()
    result = dict(status='PENDING', synthetic_only=True, real_payload_reads=0, neural_calls=0,
                  actual_research_updates=0, identity=dict(pid=me.pid, create_time=me.create_time()), checks=[])
    def yes(name, condition):
        assert condition, name
        result['checks'].append(name)
    def reject(name, action):
        try:
            action()
        except (M.T.require.__globals__['LearningStop'], ValueError, PermissionError):
            result['checks'].append(name)
            return
        raise AssertionError('Accepted ' + name)
    try:
        class Original:
            lmdb_env = SimpleNamespace(close=lambda: None)
            def __init__(self): self.seen = []
            def __len__(self): return 38468
            def __getitem__(self, i):
                self.seen.append(i)
                return dict(original_background_index=i)
        bank = dict(motion=np.zeros((4, 34, 192), np.float32), aud_feat=np.zeros((4, 34, 128), np.float32),
                    pretrain_aud_feat=np.zeros((4, 34, 1024), np.float32), id=np.zeros((4, 1), np.int32), sem=np.zeros((4, 34), np.float32))
        for i in range(4): bank['motion'][i] = i + 1
        original = Original(); background = list(range(10000, 16720))
        provider = M.MixedDataset(original, bank, background, SimpleNamespace(from_numpy=lambda a: a))
        for p in range(7680):
            row = provider[p]; _, slot = divmod(p, 128)
            if slot < 16:
                assert set(row) == {'pose_axis_angle','facial','aud_feat','pretrain_aud_feat','id','sem'}
                assert row['pose_axis_angle'].shape == (34,141) and row['facial'].shape == (34,51)
                assert row['pose_axis_angle'][0,0] == slot % 4 + 1 and row['pose_axis_angle'].dtype == np.float32
                assert not np.shares_memory(row['pose_axis_angle'], bank['motion'])
        dose = provider.verify_complete()
        yes('full-dose-240-each-plus-6720-background-exact-order', original.seen == background and dose['exposure_per_window'] == [240]*4)
        yes('original-mapping-environment-owned-through-wrapper', provider.lmdb_env is original.lmdb_env)
        reject('out-of-plan-row-rejected', lambda: provider[7680])
        reject('background-refresh-or-duplication-rejected', lambda: M.MixedDataset(Original(),bank,[0]*6720,SimpleNamespace()))
        a, b = M.schedule_for_both_slots('I', M.short_plan()), M.schedule_for_both_slots('AT', M.short_plan())
        da, db = a.next(10,0), b.next(10,0)
        yes('two-scientific-slots-same-fresh-independent-I-streams', da.receipt == db.receipt and np.array_equal(da.first,db.first)
            and np.array_equal(da.second,db.second) and not np.array_equal(da.second,-da.first) and da.receipt['arm']=='I')
        yes('original-PCG64-code-and-old-seeds-unchanged', M.IndependentSchedule.next is M.S.PairSchedule.next
            and M.IndependentSchedule.__init__.__code__ is M.S.PairSchedule.__init__.__code__
            and M.S.SEEDS['first_endpoint']==2026110711 and M.SEEDS['first_endpoint']==2026110811)
        yes('cold-factory-source-masked-AST-proof', bool(M.cold_factory_type()))

        class Optimizer:
            def __init__(self): pass
            def step(self): pass
        class Adam(Optimizer):
            def step(self): pass
        class Tensor:
            def backward(self): pass
        fake = SimpleNamespace(Tensor=Tensor, autograd=SimpleNamespace(grad=lambda *a,**k: None,backward=lambda:None),
            optim=SimpleNamespace(Optimizer=Optimizer,Adam=Adam),save=lambda *a,**k:None)
        api = M.short_API_type()(fake,fixture_only=True).install()
        try:
            optimizer=Adam();counter=Counters(M.short_plan(),synthetic=True)
            encoder=object();runtime=SimpleNamespace(counter=counter,trainer=SimpleNamespace(opt_encoder=optimizer,encoder=encoder),original_clip=lambda n:None)
            api.bind_runtime(runtime)
            for micro in range(60):
                counter.begin_pair(10,micro)
                with api.pair((10,micro)):
                    for branch in range(2):
                        counter.begin_branch(branch);counter.root();counter.vjp_start()
                        fake.autograd.grad(None);counter.vjp_end();counter.end_branch()
                    counter.commit_pair()
                if micro % 2:
                    with api.update():
                        counter.clip_start();runtime.original_clip([encoder]);counter.step_start();optimizer.step();counter.step_end()
            with api.checkpoint(10): fake.save(None,None)
            footprint=api.verify_complete()
            yes('actual-guard-cadence-120-fake-VJP-30-fake-Adam-one-save', footprint['grad_completed']==120
                and footprint['step_completed']==30 and footprint['save_completed']==1 and counter.receipt()['actual_research_updates']==0)
            reject('extra-save-after-fixed-dose-denied', lambda: fake.save(None,None))
        finally:
            api.close()

        now=20.;owner=dict(pid=1,create_time=1.);worker=dict(pid=2,create_time=2.)
        contract=dict(schema='c010_matched_exposure_training_contract_v1',nonce='fake',stage='TRAIN_I',scientific_arm='Expose88',
            formal_start_authorized=True,training_authorized=True,generation_authorized=False,scoring_authorized=False,
            limits=M.SHORT_LIMITS,per_arm=M.PER_ARM,epochs=[10],estimator='independent_double_noise_I',stream_seeds=M.SEEDS,
            root=str(out/'fake_worker'),owner=owner,owner_started=0.,stage_started=10.,deadline=910.)
        def lease_for(c):
            grant=dict(schema='c010_matched_exposure_training_grant_v1',contract_sha256=M.canonical_sha(c),nonce=c['nonce'],
                stage=c['stage'],scope='ONE_FIXED_MATCHED_EXPOSURE_30_UPDATE_ARM',root=c['root'],owner=owner,worker=worker)
            return M.MatchedTrainingLease(grant,c,identity=lambda:dict(current=worker,ancestors=[owner]),clock=lambda:now)
        lease=lease_for(contract);lease.check('PUBLISH');result['checks'].append('fresh-short-role-contract-accepted')
        for name,change in [('wrong-bank-role',dict(scientific_arm='Expose99')),('antithetic-estimator',dict(estimator='AT')),
                            ('extended-deadline',dict(deadline=911.)),('old-full-update-count',dict(per_arm=dict(M.PER_ARM,updates=755)))]:
            changed=copy.deepcopy(contract);changed.update(change)
            reject(name+'-rejected', lambda c=changed: lease_for(c).check('PUBLISH'))
        own=out/'fake_material/Expose88.npz';other=out/'fake_material/Expose99.npz';train=out/'fake_train'
        io=M.MatchedTrainingIO(lease,read_files=[own],cache_read_roots=[train],code_roots=[],fixture_only=True)
        io.authorize_open(own);io.authorize_open(train/'data.mdb');result['checks'].append('own-bank-original-train-only-readable')
        reject('other-bank-read-denied',lambda:io.authorize_open(other))
        reject('whole-dev-label-package-denied',lambda:io.authorize_open(out/'labels.npz'))
        target=Path(contract['root'])/'evidence/learning/I/update0030.tar'
        io.authorize_open(target,'xb',os.O_WRONLY|os.O_CREAT|os.O_EXCL)
        io.authorize_open(Path(str(target)+'.partial'),'xb',os.O_WRONLY|os.O_CREAT|os.O_EXCL)
        result['checks'].append('fixed-endpoint-and-partial-only-writable')
        reject('old-epoch-or-intermediate-checkpoint-denied',lambda:io.authorize_open(target.with_name('e014.tar'),'xb',os.O_WRONLY|os.O_CREAT|os.O_EXCL))
        yes('no-Torch-or-model-import', 'torch' not in sys.modules and not any(n in sys.modules for n in ('models','trainers')))
        result.update(status='PASS_AFFECTED_SYNTHETIC_PROVIDER_ROLE_CADENCE_NOT_RESEARCH',dose=dose,fake_API_footprint=footprint,
                      neural_math_reused=True,full_evaluation_bridge_ready=False,research_admitted=False)
    except BaseException as exc:
        result.update(status='STOP_CONTROL_ONLY',error=repr(exc));raise
    finally:
        result['elapsed_seconds']=time.monotonic()-began
        with (out/'control_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        print(json.dumps(dict(status=result['status'],checks=len(result['checks']),identity=result['identity'])),flush=True)


if __name__=='__main__':
    main()
