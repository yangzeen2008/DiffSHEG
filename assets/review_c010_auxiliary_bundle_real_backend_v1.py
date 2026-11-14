"""Metadata/source-only review; never import or execute the new backend."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_auxiliary_bundle_real_backend_CPU_20261102'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bind(path):
    path=Path(path).resolve(); raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(), 'Exclusive code-review output only'
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            name=str(args[0]).lower()
            if name.endswith(('.npy','.npz','.tar','.pth','.pt','.ckpt','.bvh','.mdb','.rng')) or 'sealed' in name:
                raise RuntimeError('Code/metadata review forbids '+name)
    sys.addaudithook(audit)
    base=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
    protocol=read(base/'protocol.json')
    recovery=read(ROOT/'logs/c010_e095_input_recovery_20261024/current_handoff_and_result_v1.json')
    risk=read(ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4/protocol_v1.json')
    prior=read(ROOT/'logs/c010_auxiliary_bundle_adapter_CPU_20261102/final_handoff_v1.json')
    for item in prior['protected_unchanged']: assert bind(item['path'])==item
    code=ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'
    tree=ast.parse(code.read_text(encoding='utf-8'));compile(tree,str(code),'exec')
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RealBackend')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    assert ast.unparse(methods['run'].body[0])=='self._admission(permit)'
    # Comments do not occupy AST statement positions.
    assert ast.unparse(methods['_admission'].body[0]).startswith('require(LIVE_BACKEND_ENABLED,')
    assert any(isinstance(n,ast.Assign) and ast.unparse(n)=='LIVE_BACKEND_ENABLED = False' for n in tree.body)
    assert not any(isinstance(n,ast.If) for n in tree.body)
    assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name.split('.')[0] in
                   ('torch','numpy','models','trainers','datasets') for a in n.names) for n in tree.body)
    assert not any(isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) for n in tree.body)
    archive=next(x for x in recovery['input_bindings'] if Path(x['path']).name=='source_snapshot.zip')
    archive=dict(archive,path=str(ROOT/archive['path']))
    assert bind(archive['path'])==archive
    with zipfile.ZipFile(archive['path']) as z:
        trainer=z.read('trainers/ddpm_beat_trainer.py'); fm=z.read('models/flow_matching.py')
        assert hashlib.sha256(trainer).hexdigest()==protocol['source_hashes']['trainers/ddpm_beat_trainer.py']
        assert hashlib.sha256(fm).hexdigest()==protocol['source_hashes']['models/flow_matching.py']
        tc=next(n for n in ast.parse(trainer.decode('utf-8')).body if isinstance(n,ast.ClassDef) and n.name=='DDPMTrainer_beat')
        tm={n.name:n for n in tc.body if isinstance(n,ast.FunctionDef)}
        assert [x.arg for x in tm['update'].args.args]==['self','loss_divisor','step_optimizer']
        assert 'loss_terms' in ast.unparse(tm['backward_G'])
        fc=next(n for n in ast.parse(fm.decode('utf-8')).body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
        fmeth={n.name:n for n in fc.body if isinstance(n,ast.FunctionDef)}
        assert [x.arg for x in fmeth['sample_with_inpaint'].args.args]==['self','model','shape','model_kwargs','inpaint_dict','progress','device']
        method_sources={k:hashlib.sha256(ast.unparse(tm[k]).encode()).hexdigest() for k in ('forward','backward_G','update','clip_norm','save')}
        method_sources['sample_with_inpaint']=hashlib.sha256(ast.unparse(fmeth['sample_with_inpaint']).encode()).hexdigest()
    parent=next(m for m in risk['models'] if m['name']=='e9')
    assert parent['path']==protocol['parent'] and parent['sha256']==protocol['parent_sha256']
    parent={k:parent[k] for k in ('path','bytes','sha256')}
    features=dict(recovery['recovered_generation_binding']);features.pop('arrays');features['path']=str(ROOT/features['path'])
    labels=dict(recovery['recovered_loss_labels_binding']);labels.pop('arrays');labels['path']=str(ROOT/labels['path'])
    fk=ROOT/'logs/c010_val_fk_source_metadata_CPU_20261102'
    rb=next(x for x in read(fk/'final_handoff_v1.json')['artifacts'] if Path(x['path']).name=='source_registry_v1.json')
    assert bind(rb['path'])==rb
    cache=ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
    manifests=[]
    for split,count,cacheid in [('train',38468,C_TRAIN),('val',4609,C_VAL)]:
        mp=cache/split/'bvh_rot_cache_len34_stride10/motion_manifest.json'
        hp=cache/split/'aud_feat_cache/hubert_large_ls960_ft/manifest.json'
        m,h=read(mp),read(hp)
        assert m['sample_count']==h['sample_count']==count and m['cache_id']==h['source_motion_cache_id']==cacheid
        manifests += [bind(mp),bind(hp)]
    scorer=bind(ROOT/'utils/c010_arm_screen_metrics.py')
    bindings=[bind(code),bind(Path(__file__)),bind(base/'protocol.json'),bind(base/'config.json')]
    for old in read(ROOT/'logs/c010_auxiliary_bundle_adapter_CPU_20261102/CPU_result_v1.json')['code_bindings']:
        assert bind(old['path'])==old
        bindings.append(old)
    bindings += [archive,rb,scorer,bind(ROOT/'utils/c010_auxiliary_bundle_prepare_v1.py')]+manifests
    OUT.mkdir()
    spec=dict(schema='c010_auxiliary_bundle_real_backend_preparation_v1',training_authorized=False,execution_enabled=False,
              execution_ready=False,owner_budget=None,output=None,workspace=str(ROOT),cache_root=str(cache),
              original_protocol=bind(base/'protocol.json'),original_config=bind(base/'config.json'),source_archive=archive,
              parent=parent,generation_features=features,loss_labels=labels,source_registry=rb,metric_producer=scorer,
              cache_manifests=manifests,automatic_retry=False,queue=[],no_execution_command_created=True,
              fixed_scope=dict(arms=['A_nine','B_four'],train_windows=38468,epochs_per_arm=5,updates_per_arm=755,
                               common_LR=2e-5,train_model_calls_per_arm=1505,generation_model_calls=24000,scoring_records=30),
              recovery_policy='Clean per-arm epoch checkpoints plus RNG sidecars; no automatic resume or partial-step reuse.',
              metric_policy='Separate CPU producer only; full-network joint quality decision remains NOT_EVALUATED.')
    save('disabled_wiring_spec_v1.json',spec)
    save('source_bindings_v1.json',dict(bindings=bindings,protected_unchanged=prior['protected_unchanged']))
    save('static_review_v1.json',dict(status='STATIC_COMPILE_AND_SOURCE_REVIEW_ONLY_NOT_RUNTIME_VERIFICATION',compile_passed=True,
        backend_module_imported=False,backend_instantiated=False,backend_run_called=False,methods=len(methods),default_literal_enabled=False,
        public_run_first_statement='self._admission(permit)',no_top_level_numerical_or_neural_import=True,
        original_method_normalized_AST_sha256=method_sources,no_main_or_CLI=True,old_synthetic_tests_rerun=False,new_synthetic_tests=0,
        real_payload_metadata_copied_without_open=[parent,features,labels],
        actual=dict(model_calls=0,VJPs=0,training_updates=0,sampler_calls=0,metric_producer_calls=0,quality_scores=0,real_payload_reads=0),
        numerical_modules_imported=[x for x in ('torch','numpy','models','trainers','datasets') if x in sys.modules],
        earlier_review_helper_stop='Inline AST assertion used body[1] instead of body[0]; stopped before output creation or backend execution. Corrected reviewer only.',
        remaining=['All backend stage bodies unexecuted','No numerical owner or execution admission','No resume issuer or automatic retry',
                   'Metric producer wired; full-network joint quality decision not implemented']))
    print('STATIC_ONLY_PASS: backend compiled, original sources bound; not imported, instantiated or run; no payload opens')


C_TRAIN='aca2e0b895c84e839f2f08754ceaf7d2'
C_VAL='95337d7cf22c4b16b4a7c3906ad40658'

if __name__=='__main__':
    main()
