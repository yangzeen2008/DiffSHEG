"""Source/metadata-only fixed-risk wiring preparation, never adapter execution."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102'
sys.path.insert(0,str(ROOT))
from utils import c010_auxiliary_bundle_prepare_v1 as C


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def binding(path):
    path=Path(path).resolve()
    if path.suffix.lower() in ('.npz','.npy','.tar','.pt','.pth','.bvh','.mdb','.rng','.zip'):
        raise RuntimeError('Metadata preparation must not hash research payloads/archive')
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(row):
    assert binding(row['path'])=={k:row[k] for k in ('path','bytes','sha256')},row['path']
    return row


def save(path,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
    assert len(raw)<=1<<20
    with Path(path).open('xb') as stream:
        stream.write(raw)


def functions(tree,name):
    return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)


def dump(node):
    return ast.dump(node,include_attributes=False)


def main():
    assert not OUT.exists(),'Exclusive fixed-risk preparation'
    prior_root=ROOT/'logs/c010_auxiliary_bundle_runtime_protocol_CPU_20261102'
    prior=read(prior_root/'final_handoff_v1.json')
    protocol=read(prior_root/'disabled_single_attempt_protocol_v1.json')
    assert prior['status']=='DISABLED_SINGLE_ATTEMPT_PROTOCOL_CONSOLIDATED_NOT_EXECUTION_READY'
    frozen=prior['immutable_bindings_verified']+prior['artifacts']+[prior['entry_source'],prior['record'],binding(prior_root/'final_handoff_v1.json')]
    frozen=list({b['path']:b for b in frozen}.values())
    for row in frozen:
        checked(row)
    base_path=ROOT/'logs/c010_auxiliary_bundle_quality_CPU_20261102/disabled_quality_wiring_spec_v1.json'
    base=read(base_path)
    original_risk=ROOT/'assets/measure_c010_e095_fixed_risk_v1.py'
    original_risk_protocol=read(protocol['risk']['grid_metadata_binding']['path'])
    old_tree=ast.parse(original_risk.read_text('utf-8'))
    archive=ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/bound_sources'
    trainer=archive/'trainers/ddpm_beat_trainer.py'
    model_protocol=read(base['original_protocol']['path'])
    assert binding(trainer)['sha256']==model_protocol['source_hashes']['trainers/ddpm_beat_trainer.py']
    assert binding(archive/'models/flow_matching.py')['sha256']==model_protocol['source_hashes']['models/flow_matching.py']
    cls=next(n for n in ast.parse(trainer.read_text('utf-8')).body if isinstance(n,ast.ClassDef) and n.name=='DDPMTrainer_beat')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    selected={'backward_G'}
    while True:
        more={n.func.attr for name in selected for n in ast.walk(methods[name]) if isinstance(n,ast.Call)
              and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
              and n.func.value.id=='self' and n.func.attr in methods}
        if more<=selected:
            break
        selected|=more
    assert len(selected)==9
    assert not selected & {'__init__','forward','update','train','load','save','step','zero_grad','clip_norm'}
    for name in selected:
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step')
                       for n in ast.walk(methods[name]))
    sources=[ROOT/p for p in ('assets/c010_auxiliary_bundle_fixed_risk_v1.py',
        'assets/c010_auxiliary_bundle_risk_quality_backend_v1.py','assets/prepare_c010_auxiliary_bundle_fixed_risk_v1.py')]
    for path in sources:
        compile(ast.parse(path.read_text('utf-8')),str(path),'exec')
    new_tree=ast.parse(sources[0].read_text('utf-8'))
    old_worker=functions(old_tree,'worker')
    new_run=next(n for n in ast.walk(new_tree) if isinstance(n,ast.ClassDef) and n.name=='FixedRiskAdapter')
    new_run=next(n for n in new_run.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    def assignment(tree,name):
        return next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    for name in ('features','condition','g'):
        assert dump(assignment(old_worker,name))==dump(assignment(new_run,name)),name
    old_losses,new_losses=functions(old_worker,'losses'),functions(new_run,'losses')
    old_obj=[n for n in old_losses.body if isinstance(n,ast.Assign)]
    new_obj=[n for n in new_losses.body if isinstance(n,ast.Assign)]
    assert [dump(n) for n in old_obj]==[dump(n) for n in new_obj]
    assert 'B.LIVE_BACKEND_ENABLED' in ast.unparse(new_run.body[0])
    assert ast.literal_eval(next(n.value for n in ast.parse((ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py').read_text('utf-8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LIVE_BACKEND_ENABLED' for t in n.targets))) is False
    for path in sources:
        for n in ast.parse(path.read_text('utf-8')).body:
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                imports=[v.name for v in n.names] if isinstance(n,ast.Import) else [n.module]
                assert not any(v.split('.')[0] in ('torch','numpy','models','trainers','datasets') for v in imports)
    training_bank=next(row for row in original_risk_protocol['input_bindings'] if Path(row['path']).name=='training_bank_v1.npz')
    definition=dict(schema='c010_auxiliary_bundle_fixed_risk_definition_v1',
        status='STATIC_IMPLEMENTATION_ONLY_NOT_MEASURED',execution_enabled=False,
        full_training_authorization_conveyed=False,grid=protocol['risk']['grid'],
        original_risk_source=binding(original_risk),loss_closure_methods=sorted(selected),
        original_factories=['loss_class','fixed_fm_function'],original_factory_AST_unmodified=True,
        current_archive_path_aliases_only=True,
        input_bindings=dict(training_bank=training_bank,development_features=base['generation_features'],development_labels=base['loss_labels']),
        payload_bindings_declarations_not_rehashed_this_preparation=True,
        track_order=['E9','A_nine','B_four'],endpoint_policy='This run parent E9 plus new arm/model/e014.tar bound by clean endpoint manifest',
        original_loss_epoch=9,original_FP32_sum_order=list(C.ORIGINAL_TERMS),selected_FP32_sum_order=list(C.SELECTED_TERMS),
        scalar_keys=list(C.ORIGINAL_TERMS)+['original_nine_total','selected_four_total'],
        maximum_root_calls=768,calls_per_endpoint=256,expected_rows=11136,global_root_calls_before=27010,
        global_root_calls_after=27778,aggregate_scalar_count=66,
        generation_all30_barrier_before_development_labels=True,
        seconds=600,JSON_file_bytes=1<<20,output_bytes=32<<20,rows_per_shard=256,
        exact_disk_index_and_row_roundtrip_required=True,
        optimizer_constructions=0,optimizer_updates=0,backward_or_VJP=0,sampling_calls=0,
        sufficient_training_or_quality_or_objective_bias_claim=False)
    OUT.mkdir()
    save(OUT/'disabled_fixed_risk_definition_v1.json',definition)
    spec=copy.deepcopy(base)
    spec.update(schema='c010_auxiliary_bundle_risk_quality_wiring_v1',
        runtime_backend=dict(source=binding(sources[1]),class_name='RiskQualityBackend',execution_enabled=False),
        fixed_risk_adapter=binding(sources[0]),fixed_risk_definition=binding(OUT/'disabled_fixed_risk_definition_v1.json'),
        fixed_risk_required=True,required_terminal_result='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION',
        owner_budget=None,output=None,training_authorized=False,execution_enabled=False,execution_ready=False,
        remaining_implementation_launch_blockers=['OWNED_RUNTIME','TRAINING_IO','COUNTS_PHASES_FILES'],
        fixed_risk_runtime_verified=False,automatic_retry=False)
    save(OUT/'disabled_risk_quality_wiring_spec_v1.json',spec)
    review=dict(status='FIXED_RISK_ADAPTER_IMPLEMENTED_STATIC_ONLY_NOT_EXECUTED',
        compiled_sources=3,pure_loss_closure_methods=sorted(selected),original_pure_factories_extracted_not_executed=True,
        original_feature_and_prefix_normalization_AST_identical=True,
        original_noise_seed_expression_AST_identical=True,original_loss_object_assignments_AST_identical=True,
        original_summary_formula_source_bound=binding(ROOT/'assets/summarize_c010_e095_fixed_risk_v1.py'),
        source_equal_window_equal_prefix_weights_preserved=True,
        new_endpoints_only_and_all30_label_barrier_source_reviewed=True,
        model_optimizer_backward_sampler_called=False,
        adapter_runtime_or_numerical_parity_verified=False,
        scalar_aggregation_and_failure_cleanup_runtime_verified=False,
        actual=dict(model_calls=0,backward_or_VJP=0,optimizer_updates=0,new_scores=0,
                    research_payload_reads=0,adapter_calls=0,new_synthetic_tests=0,old_tests_repeated=0),
        training_authorized=False,queue_created=False,
        sources=[binding(p) for p in sources],original_helper_source=binding(original_risk),
        original_archived_source_reference=[binding(trainer),binding(archive/'models/flow_matching.py')],
        definition_binding=binding(OUT/'disabled_fixed_risk_definition_v1.json'),
        spec_binding=binding(OUT/'disabled_risk_quality_wiring_spec_v1.json'),immutable_bindings_verified=frozen)
    save(OUT/'static_readback_v1.json',review)
    for row in frozen:
        checked(row)
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    print('FIXED_RISK_ADAPTER_STATIC_ONLY: new E9/A/B binding; no payload/model/score execution')


if __name__=='__main__':
    main()
