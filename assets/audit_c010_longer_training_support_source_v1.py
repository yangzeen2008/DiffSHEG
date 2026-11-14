"""Frozen source/config and integer support only; never import archived modules."""
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_longer_training_support_source_JSON_20261109_v1'

def sha(b):return hashlib.sha256(b).hexdigest()
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=sha(b))

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    def save(n,v):
        with (OUT/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
    save('scope.json',dict(question='Can60-frame joint targets preserve original neural parameter layout, and can a length-only comparison identify joint-support effects?',
        permitted='Frozen source/config/protocol and prior research text only; integer support derivation',
        forbidden='Production source execution/import,arrays,GT,weights,models,gradients,physical,Q,remote,new budgets',
        default_or_runtime_source_changes=False))
    parent=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1/plan.json'
    p=json.loads(parent.read_text('utf-8'));spec=p['spec'];inputs=[bind(parent)]
    formal=ROOT/'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
    f=json.loads(formal.read_text('utf-8'));inputs.append(bind(formal))
    for k in ['source_archive','original_config','original_protocol']:
        assert spec[k]==f['training_definition']['backend_spec'][k]
        assert bind(Path(spec[k]['path']))==spec[k];inputs.append(spec[k])
    cfg=json.loads(Path(spec['original_config']['path']).read_text('utf-8'))
    proto=json.loads(Path(spec['original_protocol']['path']).read_text('utf-8'))
    assert cfg['PE']=='pe_sinu' and cfg['n_poses']==34 and cfg['latent_dim']==512
    assert cfg['model_base']=='transformer_encoder' and not cfg['no_eff'] and cfg['addHubert'] and cfg['encode_hubert']
    assert cfg['multi_length_training']==[1.0] and cfg['fm_prefix_frames']==20 and cfg['fm_prefix_unconditional_prob']==.2
    names=['models/transformer.py','datasets/beat.py','trainers/ddpm_beat_trainer.py','utils/temporal_training.py','utils/prefix_conditioning.py']
    excerpts=[];sources={};member_bindings=[]
    with zipfile.ZipFile(spec['source_archive']['path'])as z:
        for n in names:
            b=z.read(n);assert sha(b)==proto['source_hashes'][n]
            dest=OUT/'archived_source_text'/(n+'.txt');dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb')as h:h.write(b)
            src=b.decode('utf-8');sources[n]=src;tree=ast.parse(src)
            member_bindings.append(dict(member=n,bytes=len(b),sha256=sha(b)))
            if n=='models/transformer.py':
                wanted=['PeriodicPositionalEncoding','LinearTemporalSelfAttention','LinearTemporalCrossAttention','MotionTransformer','UniDiffuser']
                nodes=[x for x in tree.body if isinstance(x,ast.ClassDef)and x.name in wanted]
                assert len(nodes)==5
            else:nodes=[x for x in ast.walk(tree)if isinstance(x,ast.FunctionDef)and x.name in ['temporal_frame_weights','make_training_prefix_condition','forward','_reduce_temporal_loss','__getitem__']]
            for x in nodes:
                excerpts.append(dict(member=n,name=x.name,start=x.lineno,stop=x.end_lineno,source=ast.get_source_segment(src,x),AST_sha256=sha(ast.dump(x,include_attributes=False).encode())))
    tr=sources['models/transformer.py']
    for text in ["elif pe_type == 'pe_sinu':",'self.PE = PeriodicPositionalEncoding(latent_dim, period = 600)',"self.register_buffer('pe', pe)",'h = self.PE(h)','B, T, D = x.shape','key = F.softmax(key.view(B, T, H, -1), dim=1)']:
        assert text in tr
    adapter_names=['utils/c010_auxiliary_bundle_real_backend_v1.py','assets/c010_antithetic_pair_cold_v1.py','assets/c010_antithetic_learning_backend_v1.py']
    for n in adapter_names:
        q=ROOT/n;b=bind(q);assert b['sha256']==p['source_bindings'][n];inputs.append(b)
    assert 'pe_type=o.PE' in (ROOT/adapter_names[0]).read_text('utf-8')
    assert '(len(positions), 34, 192)'in(ROOT/adapter_names[2]).read_text('utf-8')
    prior_names=['2026-10-24-c010-arm-opened-data-adapter.md','2026-11-02-c010-auxiliary-bundle-cpu-components.md',
        '2026-11-08-c010-matched-exposure-causal-design-review.md','2026-11-09-c010-results-discussion-draft-v19.md','2026-11-09-c010-results-discussion-draft-v20.md']
    prior=[bind(ROOT/'paper-workbench/records'/n)for n in prior_names]
    rows=[]
    for N in [34,60]:
        for prefix in [0,20]:
            for order in [1,2,3]:
                endpoints=range(max(order,prefix),N);weights=[]
                for e in endpoints:
                    # Re-express archived temporal_frame_weights in physical destination coordinates.
                    w=1
                    if prefix:
                        if e>=N-14:w*=2
                        if 18<=e<=22:w*=4
                    weights.append(dict(destination=e,weight=w))
                den=sum(x['weight']for x in weights)
                rows.append(dict(frame_count=N,prefix_frames=prefix,derivative_order=order,
                    destination_count=len(weights),raw_weight_sum=den,weights=weights,
                    top10percent_arm_entries=(len(weights)*8+9)//10,
                    original_cold_uses_ones=prefix==0))
    for x in rows:
        if x['prefix_frames']==20:assert x['raw_weight_sum']==(46 if x['frame_count']==34 else 63)
    expected=[]
    for N in [34,60]:
        early=Fraction(1,5)/N;late=early+Fraction(4,5)/(N-20)
        expected.append(dict(N=N,free=N-20,prefix_primary_expected_coefficient=str(early),free_primary_expected_coefficient=str(late),ratio=str(late/early),configured_expectation_not_observed_frequency=True))
    assert expected[0]['ratio']=='75/7'and expected[1]['ratio']=='7'
    save('derived_temporal_supports.json',dict(rows=rows,configured_primary_position_coefficients=expected))
    save('source_and_metadata_bindings.json',dict(inputs=inputs,archived_members=member_bindings,prior_records=prior,source=bind(Path(__file__))))
    save('source_excerpts.json',excerpts)
    save('result.json',dict(status='COMPLETE_LONGER_SUPPORT_SOURCE_FEASIBILITY_NOT_EXECUTION_OR_QUALITY',
        H_NEW_LEARNABLE_POSITION_PARAMETERS_REQUIRED_FOR60=False,
        actual_PE='pe_sinu; registered600-period sinusoidal buffer; not learned34-position table',
        source_level_sequence_shape_feasibility='POSITIVE_FOR_POSITION_AND_LINEAR_ATTENTION_ONLY_NOT_RUNTIME_PASS',
        H_NPOSES_ONLY_IS_ISOLATED_JOINT_SUPPORT_INTERVENTION=False,
        H_CURRENT_SINGLE_CACHED_SAMPLE_HAS60_TARGET_FRAMES=False,
        runtime_guards='Original fixed34/batch128/accum2 and prepare_batch34x192 remain unchanged',
        confounds=['14to40free frames','attention normalization and context','local position index distribution',
            'primary mean normalization and fixed-tail/boundary supports','topk count','time-normalization exposure in HuBERT BatchNorm',
            'new audio/GT/sem data construction and cache identity','compute per update and exposure accounting'],
        audio_contract='Original window-local Mel and per-index HuBERT interpolation; no native continuous60 condition certified by stitching',
        minimal_control='Both arms same60 timelines,parameter/buffer layout,positions,conditions,GT,noise/tau/prefix/loss weights and exposure;only jointly reachable temporal information differs,with all audio/E/G paths specified',
        minimal_control_is_frozen_execution_protocol=False,new_runner_or_queue=False,
        historical_quality_and_UNKNOWNs='PRESERVED',new_arrays_models_gradients_physical_Q_remote=0,
        analysis_seconds=time.monotonic()-start))
    assert time.monotonic()-start<10
    save('analysis_manifest.json',dict(files=[bind(q)for q in sorted(OUT.rglob('*'))if q.is_file()]))
    print('COMPLETE_LONGER_SUPPORT_SOURCE_FEASIBILITY: fixed PE supports length; naive length-only causal comparison rejected; no model or data run')

if __name__=='__main__':main()
