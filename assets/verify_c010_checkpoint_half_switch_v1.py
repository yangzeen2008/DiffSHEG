"""Only affected scalar/fake-file controls; never imports neural/array libraries."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import types
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_math_v1 as M
from assets import c010_checkpoint_half_switch_once_lan_v1 as R
from utils import c010_auxiliary_bundle_prepare_v1 as C


def rejected(fn):
    try:fn()
    except (ValueError,RuntimeError,PermissionError,FileExistsError):return True
    return False


def receipt(case,track,file=None):
    result=dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',frames=60,split='val',cache_id=C.VAL_CACHE_ID,
        mode='cold_self_history',label_payload_reads=0,conditions_sha256=C.digest(case['source_key']),
        noise_sha256=C.digest(case['id']),committed_sha256=C.digest((case['id'],track)))
    if file:result['file']=file
    return result


def io_actor(resume=False,decision=False):
    import psutil
    root=ROOT/'logs/c010_checkpoint_half_switch_IO_control_CPU_20261108_v1'
    if not resume:root.mkdir()
    me=R.identity();print(json.dumps(dict(event='IDENTITY',identity=me)),flush=True);nonce='FAKE_CONTROL_ONLY';os.environ['C010_TRAINING_NONCE']=nonce
    m=dict(execution_enabled=True,training_authorized=False,output_root=str(root),writer_pid=me['pid'],archived_source_names=[],
        read_only_files=[dict(R.binding(__file__),readers=['worker'])],read_only_trees=[],generation_gated_files=[],protocol_sha256=C.digest('fake'))
    actual_role='decision_consumer' if decision else 'worker'
    io=R.IO(root,m,role=actual_role)
    extra=dict(generation_manifest_binding=R.binding(root/'generation_complete.json')) if decision else {}
    io.install(R.attest(me,me,actual_role,nonce,C.digest('fake'),'attach',existing_inventory_verified_by_owner=True,**extra))
    if decision:
        R.save(root/'fixed_risk/summary.json',dict(fake_only=True),io)
        print(json.dumps(dict(status='PASS_DECISION_IO_FAKE_ONLY',identity=me,checks=1)),flush=True)
        return
    assertions=[]
    assertions.append(rejected(lambda:R.save(root/'fixed_risk/summary.json',{},io)))
    assertions.append(rejected(lambda:R.save(root/'unknown.json',{},io)))
    assertions.append(rejected(lambda:(root/'new.tar').open('xb')))
    assertions.append(rejected(lambda:Path(__file__).open('wb')))
    rows=[]
    for case in C.cases():
        for track in M.TRACKS:
            path=root/'captures'/(case['id']+'_'+track+'.npz')
            path.parent.mkdir(exist_ok=True)
            if not resume:
                with io.open_bounded(path,'xb') as f:f.write(b'FAKE_OPAQUE_BYTES_NOT_AN_ARRAY')
            else:assert path.read_bytes()==b'FAKE_OPAQUE_BYTES_NOT_AN_ARRAY'
            rows.append(receipt(case,track,R.binding(path)))
    assertions.append(rejected(lambda:io.unlock_generation_inputs(rows[:-1])))
    io.unlock_generation_inputs(rows)
    path=root/'captures'/(C.cases()[0]['id']+'_EE.npz')
    assertions.append(rejected(lambda:path.open('wb')))
    assertions.append(rejected(lambda:R.save(root/'fixed_risk/summary.json',dict(fake_only=True),io)))
    R.save(root/'scoring_inputs'/(C.cases()[0]['id']+'_AE.json'),dict(fake_only=True),io)
    R.save(root/'generation_complete.json',dict(receipts=rows),io)
    assertions.append(io.generation_unlocked)
    assert all(assertions)
    print(json.dumps(dict(status='PASS_REAL_IO_ACTOR_FAKE_BYTES_ONLY',identity=me,checks=len(assertions),snapshot=io.snapshot())),flush=True)


def main():
    import psutil
    started=time.monotonic();prep=R.PREP;plan=json.loads((prep/'plan.json').read_text('utf-8'))
    checks=[]
    def check(label,value):
        assert value,label;checks.append(label)
        assert time.monotonic()-started<60,'Bounded affected CPU controls'
    if sys.argv[1:] not in (['--remaining'],['--io-remaining']):
        # Compiler guards cover the explicit carry/hook/sample/count seams, not an
        # execution or model smoke. No existing full fixture suite is repeated.
        M.generation_method();M.bundle_method();M.quality_validator()
        check('generation-bundle-validation-complete-AST-masks',True)
        rows=[receipt(case,track) for case in C.cases() for track in M.TRACKS]
        M.facade().check_generation_barrier(rows)
        check('four-policy40-complete-shared-condition-noise-barrier',True)
        check('incomplete40-rejected',rejected(lambda:M.facade().check_generation_barrier(rows[:-1])))
        bad=copy.deepcopy(rows);bad[0]['noise_sha256']=C.digest('different')
        check('mismatched-noise-rejected',rejected(lambda:M.facade().check_generation_barrier(bad)))
        # Execute exactly the original scalar RK4/inpaint method with a minimal
        # deterministic fake torch, not an implementation-mirroring hand solver.
        with zipfile.ZipFile(plan['spec']['source_archive']['path']) as archive:source=archive.read('models/flow_matching.py').decode('utf-8')
        tree=ast.parse(source);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
        sample=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint'));sample.decorator_list=[]
        f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
        class Scalar(float):
            def item(self):return float(self)
        class Vector(list):
            def __mul__(self,v):return Vector(f32(x*v) for x in self)
            def detach(self):return self
            def cpu(self):return self
            def tolist(self):return list(self)
        fake=types.SimpleNamespace(randn=lambda *a,**k:.25,randn_like=lambda x:0.,
            linspace=lambda a,b,n,**k:[Scalar(f32(a+(b-a)*i/(n-1))) for i in range(n)],
            full=lambda shape,v,**k:Vector([f32(v)]))
        ns=dict(torch=fake,normalize_prefix_condition=lambda img,y:y)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[sample],type_ignores=[])),'<original-scalar-RK4-control>','exec'),ns)
        sampler=types.SimpleNamespace(sample_steps=50,use_rk4=True,prefix_condition=True,_infer_device=lambda *a:'cpu',
            _blend_inpaint_release=lambda x,*a:x,_repair_axis_angle_output=lambda x,*a:x)
        fn=types.MethodType(ns['sample_with_inpaint'],sampler)
        times=fake.linspace(1.,0.,51);stages=[]
        for i in range(50):
            a,z=times[i].item(),times[i+1].item();h=z-a
            stages.extend(f32(f32(v)*1000.) for v in (a,a+.5*h,a+.5*h,z))
        field=lambda x,**kw:.3*x+.0001*kw['timesteps'][0]
        original=fn(field,(1,),{},dict(gt=None),False,'cpu')
        visits=[];selector=M.OuterStepSelector(field,field,stages,lambda i,s:visits.append((i,s)))
        same=fn(selector,(1,),{},dict(gt=None),False,'cpu');selector.complete()
        check('same-field-dispatch-bit-identical-original-scalar-RK4',same==original)
        check('all-four-stages-one-model-25-25-midpoint-context',len(visits)==200 and visits[99][1]==0 and visits[100][1]==1 and stages[99]==stages[100])
        second=lambda x,**kw:.7*x+.0001*kw['timesteps'][0]
        observed=[];cross=M.OuterStepSelector(field,second,stages,lambda i,s:observed.append(s))
        fn(cross,(1,),{},dict(gt=None),False,'cpu');cross.complete()
        check('only-two-fixed-100-call-halves',observed==[0]*100+[1]*100)
        check('extra-call-rejected',rejected(lambda:cross(.1,timesteps=Vector([0.]))))
        wrong=M.OuterStepSelector(field,second,stages,lambda *a:None)
        check('wrong-time-rejected',rejected(lambda:wrong(.1,timesteps=Vector([1.]))))
        check('incomplete-window-rejected',rejected(wrong.complete))
    if sys.argv[1:]!=['--io-remaining']:
        # New fixed-row selection/aggregation on invented scalar records only.
        from assets import c010_auxiliary_bundle_fixed_risk_v1 as Risk
        grid=json.loads(Path(plan['spec']['fixed_risk_definition']['path']).read_text('utf-8'))['grid']
        risk=[]
        for split,indices,width in [('train',grid['train_indices'],4),('development',grid['development_indices'],20)]:
            for axis,index in enumerate(indices):
                for stratum in grid['prefix_strata']:
                    for seed in grid['seeds']:
                        for tau in grid['flow_times']:
                            for track,value in [('E9',0.),('A_nine',1.)]:
                                risk.append(dict(track=track,split=split,cache_index=index,source_axis=axis//width,
                                    stratum=stratum,seed=seed,flow_time=tau,losses={key:value for key in Risk.FIELDS}))
        selected,counts=M.selected_risk(risk);summary=M.risk_summary(selected,grid)
        check('derived-risk-counts-7424-measured-plus7424-derived-zero-new-roots',counts['new_risk_root_calls']==0 and len(selected)==14848)
        check('original-source-prefix-risk-means-exact-half-selection',all(summary['risk'][track][split]['mean_weighted_risk']['original_nine_total']==expected
            for track,expected in [('EE',0.),('AA',1.),('AE',.5),('EA',.5)] for split in ('train','development')))
        check('missing-risk-cell-rejected',rejected(lambda:M.selected_risk(risk[:-1])))
        # Extract only the old invented JSON data constructors, never their main,
        # old tests, history IO or any real metric packet.
        from utils import c010_auxiliary_bundle_quality_v1 as Q
        from utils import c010_arm_screen_gate as G
        old=ast.parse((ROOT/'assets/verify_c010_auxiliary_bundle_quality_semantics_v1.py').read_text('utf-8'))
        main_node=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        defs=[copy.deepcopy(n) for n in main_node.body if isinstance(n,ast.FunctionDef) and n.name in ('definition','fixture')]
        ns=dict(C=C,G=G,Q=Q,copy=copy,sources={case['source_key']:dict(synthetic_source_only=True,key=case['source_key']) for case in C.cases()})
        exec(compile(ast.fix_missing_locations(ast.Module(body=defs,type_ignores=[])),'<invented-JSON-constructors-only>','exec'),ns)
        payload=ns['fixture']();records=[];receipts=[]
        for target,origin in [('EE','E9'),('AA','A_nine'),('AE','B_four'),('EA','A_nine')]:
            for row in payload['records']:
                if row['track']==origin:
                    row=copy.deepcopy(row);row['track']=target;records.append(row)
            for row in payload['generation_receipts']:
                if row['track']==origin:
                    row=copy.deepcopy(row);row['track']=target;receipts.append(row)
        payload.update(records=records,generation_receipts=receipts)
        comparisons=M.compare_all(payload)
        check('five-original-pair-loops-all14450-costs25-core-retained',sum(len(v['all_cost_differences']) for v in comparisons.values())==14450 and sum(len(v['benefit_checks']) for v in comparisons.values())==25)
    # Actual isolated stdlib IO actor, fake NPZ bytes, no models or arrays.
    actor=subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__)),'--io-resume' if sys.argv[1:]==['--io-remaining'] else '--io-actor'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    with (prep/('io_actor_resume.stdout.txt' if sys.argv[1:]==['--io-remaining'] else 'io_actor.stdout.txt')).open('x',encoding='utf-8') as f:f.write(actor.stdout)
    with (prep/('io_actor_resume.stderr.txt' if sys.argv[1:]==['--io-remaining'] else 'io_actor.stderr.txt')).open('x',encoding='utf-8') as f:f.write(actor.stderr)
    assert actor.returncode==0,actor.stderr
    actor_result=json.loads(actor.stdout.strip().splitlines()[-1]);actor_id=actor_result['identity']
    try:alive=psutil.Process(actor_id['pid']).create_time()==actor_id['create_time']
    except psutil.NoSuchProcess:alive=False
    check('real-IO40-actor-earlyGT-unknown-checkpoint-source-overwrite-rejections-and-exit',not alive and actor_result['checks']==8)
    result=dict(status='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',checks=checks,seconds=time.monotonic()-started,
        carried_selector_barrier_checks=14 if sys.argv[1:]==['--io-remaining'] else 10 if sys.argv[1:]==['--remaining'] else 0,carried_evidence='control_STOP_grid_shape.json; control-flow derivation, not raw full PASS',synthetic_only=True,real_array_or_model_reads=0,real_quality_decisions=0,new_model_calls=0,
        actor_identity=actor_id,actor_native_exit=actor.returncode,actor_creation_identity_exited=not alive,
        plan_binding=R.binding(prep/'plan.json'),source_bindings=plan['source_bindings'])
    R.save(prep/'control_result.json',result)
    print(json.dumps(dict(status=result['status'],checks=len(checks),seconds=result['seconds'])))


if __name__=='__main__':
    if sys.argv[1:]==['--io-actor']:io_actor()
    elif sys.argv[1:]==['--io-resume']:io_actor(resume=True)
    elif sys.argv[1:]==['--decision-io']:io_actor(resume=True,decision=True)
    else:main()
