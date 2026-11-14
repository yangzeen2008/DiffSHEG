"""Source-only C7 wiring review; no backend instance or numeric method call.

Compiles only three derived function declarations, compares every unchanged
AST node, and reads old restoration JSON declarations. No tensor import,
model/data loading, recovery smoke, training, or synthetic graph rerun.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_backend_source_CPU_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    path=ROOT/'assets/c010_c7_training_backend_v1.py'
    tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    save('plan_v1.json',dict(status='SOURCE_ONLY_NO_BACKEND_METHOD_EXECUTION',
        candidate=bind(path),scope=['Compile source and derived function declarations only.',
            'Inspect three single-slot adaptations and inherited numerical method ownership.',
            'Compare reference constants to the two saved restoration JSONs.',
            'Inspect permanent run/evaluation closure; do not call a backend method.'],
        no_old_test_suite_no_scalar_VJP_rerun=True))
    try:
        compile(tree,str(path),'exec')
        from assets import c010_c7_training_backend_v1 as candidate
        from assets import c010_owned_backend_v5 as V5
        from assets import c010_owned_backend_v6 as V6
        from utils import c010_auxiliary_bundle_real_backend_v1 as B
        from utils import c010_auxiliary_bundle_prepare_v1 as C
        inputs=[bind(ROOT/name) for name in candidate.SOURCE_PINS]
        methods,audit=candidate.derived_methods()
        assert set(methods)=={'options','restore','mapping'}
        assert len(audit)==3 and all(r['changed_slots']==1 and r['all_other_nodes_identical'] for r in audit)
        cls=candidate.C7TrainingBackend
        # Method identities are inspected; none of these bodies is executed.
        inherited={name:getattr(cls,name).__module__+'.'+getattr(cls,name).__qualname__ for name in
                   ('_install_archive','_new_trainer','_check','_clean_checkpoint','_save_json','_release_trainer')}
        assert cls._install_archive is V5.OwnedBackend._install_archive
        assert cls._clean_checkpoint is V5.OwnedBackend._clean_checkpoint
        assert cls._save_json is V6.OwnedBackend._save_json
        assert cls._new_trainer is B.RealBackend._new_trainer
        assert cls.run is cls.run_owned is cls._admission is cls._closed
        assert cls._generate is cls._scoring_bundles is cls._score_cpu is cls._evaluation_closed
        class_node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='C7TrainingBackend')
        definitions={n.name:n for n in class_node.body if isinstance(n,ast.FunctionDef)}
        for name in ('_closed','_evaluation_closed'):
            assert len(definitions[name].body)==1 and isinstance(definitions[name].body[0],ast.Raise)
        for name in ('_restore_parent','_train_arm'):
            body=definitions[name].body
            assert ast.unparse(body[1])=='self._admission(None)'
        assignments_to_original_modules=[ast.unparse(n) for n in ast.walk(tree)
            if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Store)
            and isinstance(n.value,ast.Name) and n.value.id in ('B','C','C7','M')]
        assert assignments_to_original_modules==[]
        assert C.ARMS==('A_nine','B_four') and C.TRACKS==('E9','A_nine','B_four')
        assert B.LIVE_BACKEND_ENABLED is False
        anchors=[]
        for arm in ('A_nine','B_four'):
            p=ROOT/'logs/c010_auxiliary_pair_real_20261106_single_v4'/arm/'parent_restoration.json'
            receipt=json.loads(p.read_text(encoding='utf-8'));inputs.append(bind(p))
            assert receipt['arm']==arm
            assert all(receipt[k]==v for k,v in candidate.REFERENCE_RESTORE_ANCHOR.items())
            anchors.append(dict(arm=arm,metadata_matches_reference=True,binding=bind(p)))
        assert not any(n in sys.modules for n in ('torch','numpy','models','trainers'))
        assert all(bind(Path(r['path']))==r for r in inputs)
        save('source_review_v1.json',dict(status='STATIC_WIRING_REVIEW_PASS_NOT_REAL_STATE_VALIDATION',
            adaptations=list(audit),inherited_methods=inherited,reference_receipts=anchors,
            original_module_or_registry_mutations=False,permanent_training_entry_closed=True,
            legacy_evaluation_entry_explicitly_closed=True,compiled_declarations=len(methods),
            backend_instances=0,backend_numerical_method_calls=0,
            synthetic_VJP_calls=0,real_model_calls=0,updates=0,new_generation=0,
            new_motion_measurements=0,new_quality_scores=0,arrays_or_weights_loaded=0,
            actual_C7_restoration_or_loss_graph_verified=False,single_C7_owner_implemented=False,
            C7_evaluation_wiring_implemented=False,queue=[]))
        save('completion_v1.json',dict(status='COMPLETE_C7_TRAINING_SOURCE_WIRING_ONLY',
            input_bindings=inputs,inputs_unchanged=True,implementation=bind(path),reviewer=bind(Path(__file__)),
            output_bindings=[bind(OUT/'plan_v1.json'),bind(OUT/'source_review_v1.json')],
            training_authorized=False,queue=[]))
        print(json.dumps(dict(status='STATIC_WIRING_REVIEW_PASS_NOT_REAL_STATE_VALIDATION',
            adaptations=3,inherited_methods=len(inherited),reference_receipts=2,
            backend_instances=0,model_calls=0,updates=0,torch_imported=False,evaluation_ready=False)))
    except Exception as exc:
        save('failure_v1.json',dict(status='SOURCE_REVIEW_STOP_NO_AUTOMATIC_RETRY',
            error_type=type(exc).__name__,error=str(exc)))
        raise


if __name__=='__main__':
    main()
