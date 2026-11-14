"""Source-backed causal design and finite Boolean dependency proof only."""
import ast
import hashlib
import json
from pathlib import Path
import time

R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_information_aperture_design_JSON_20261109_v1'
PRIOR=R/'logs/c010_longer_training_support_source_JSON_20261109_v1'

def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def main():
    start=time.monotonic();P.mkdir(exist_ok=False)
    def save(n,v):
        with (P/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
    save('scope.json',dict(question='Does a same60 length/exposure and attention-mask proposal isolate all temporal information, or permit relay paths and other functional changes?',
        operation='Source-text classification and finite Boolean dependency algebra; not neural measurements',
        prohibited='Production imports/execution,arrays/GT/weights,model/gradients/physical/Q/remote/new budget/runner',
        candidate_execution_admitted=False))
    m=json.loads((PRIOR/'analysis_manifest.json').read_text('utf-8'));known={x['path']:x for x in m['files']}
    source=PRIOR/'archived_source_text/models/transformer.py.txt'
    assert bind(source)==known[str(source)]
    s=source.read_text('utf-8');tree=ast.parse(s)
    names={'LinearTemporalSelfAttention','LinearTemporalDiffusionTransformerLayer','MotionTransformer','UniDiffuser'}
    excerpts=[]
    for node in tree.body:
        if isinstance(node,ast.ClassDef)and node.name in names:
            excerpts.append(dict(name=node.name,start=node.lineno,stop=node.end_lineno,source=ast.get_source_segment(s,node)))
    assert len(excerpts)==4
    bindings=json.loads((PRIOR/'source_and_metadata_bindings.json').read_text('utf-8'))
    inputs={x['path']:x for x in bindings['inputs']}
    backend=R/'utils/c010_auxiliary_bundle_real_backend_v1.py';assert bind(backend)==inputs[str(backend)]
    ctor=next(x for x in ast.walk(ast.parse(backend.read_text('utf-8')))if isinstance(x,ast.FunctionDef)and x.name=='_new_trainer')
    call=next(x for x in ast.walk(ctor)if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr=='Model')
    assert 'num_heads'not in {k.arg for k in call.keywords}
    uni=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='UniDiffuser')
    init=next(x for x in uni.body if isinstance(x,ast.FunctionDef)and x.name=='__init__')
    defaults=dict(zip([x.arg for x in init.args.args][-len(init.args.defaults):],init.args.defaults))
    assert ast.literal_eval(defaults['num_heads'])==8
    config_binding=next(x for x in bindings['inputs']if x['path'].endswith('config.json'))
    config_path=Path(config_binding['path']);assert bind(config_path)==config_binding
    config=json.loads(config_path.read_text('utf-8'));assert config['latent_dim']==512 and config['audio_dim']==128
    for literal in ["key = F.softmax(key.view(B, T, H, -1), dim=1)","attention = torch.einsum('bnhd,bnhl->bhdl', key, value)",
        "y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)",'y = x + self.proj_out(y, emb)',
        'exp_noise_t = self.encoder_exp(expression','audio_emb = torch.cat((audio_emb, expr_cond), dim=-1)',
        'audio_feat = self.encoder_aud(audio_emb','nn.BatchNorm1d(128)']:
        assert literal in s
    save('source_excerpts.json',excerpts)
    # Direct read sets for a hypothetical query-specific mask. Original code
    # only has length validity, and does NOT implement either of these masks.
    N=60;prefix=20
    def reads(strict):
        return [set(range(prefix))if strict and i<prefix else set(range(N))if i<prefix else
                set(range(prefix))|set(range(prefix+((i-prefix)//10)*10,prefix+((i-prefix)//10+1)*10)) for i in range(N)]
    def cross_count(deps):
        return sum(j in deps[i] for i in range(prefix,N)for j in range(prefix,N)if(i-prefix)//10!=(j-prefix)//10)
    records=[]
    for strict in [False,True]:
        edges=reads(strict);deps=[{i}for i in range(N)]
        for depth in range(1,9):
            deps=[set().union(*(deps[k]for k in edges[i]))for i in range(N)]
            if depth in [1,2,8]:
                records.append(dict(mask='prefix_queries_known_only'if strict else'prefix_queries_left_global',layers=depth,
                    cross_free_block_reachable_ordered_pairs=cross_count(deps),all_cross_free_pairs=1200,
                    structural_reachability_not_actual_nonzero_neural_jacobian=True))
    assert [x['cross_free_block_reachable_ordered_pairs']for x in records]==[0,1200,1200,0,0,0]
    save('prefix_relay_dependency_proof.json',dict(N=60,prefix=20,free_blocks=4,block_length=10,records=records,
        masks_are_hypothetical_not_original_implementation=True,original_valid_length_mask_is_not_pairwise_aperture=True))
    rank=[]
    for branch,width in [('shared_audio',128),('expression',512),('gesture',512)]:
        d=width//8
        rank.append(dict(branch=branch,head_channels=d,heads=8,full60_per_head_mixing_rank_upper=min(60,d),
            six_disjoint10block_per_head_rank_upper=6*min(10,d),
            not_a_rank_bound_for_residual_or_whole_network=True,not_actual_rank_measurement=True))
    assert rank[0]['full60_per_head_mixing_rank_upper']==16 and rank[0]['six_disjoint10block_per_head_rank_upper']==60
    save('attention_factorization_rank_limits.json',dict(formula='For frozen Q,K at one input and one head, mixing W=Q K^T; rank(W)<=head_channels. Masked block diagonal ranks add.',
        rows=rank,grouped_mask_not_guaranteed_equal_function_class_or_rank_despite_same_parameter_count=True,
        motion_head_dimension64_at_T34or60_does_not_force_rank_loss=True,
        residual_and_input_dependent_QK_prevent_whole_network_compression_claim=True))
    paths=[
        dict(path='shared_audio encoder self attention',input='Mel and time; no current motion x input',type='external_C_temporal_information'),
        dict(path='HuBERT Conv1d and train BatchNorm1d',input='external pretrain_aud_feat',type='external_C_temporal_and_batch_statistics_not_current_free_motion_relay'),
        dict(path='expression self attention and prefix hidden tokens',input='current expression state plus prefix and C',type='free_motion_temporal_relay'),
        dict(path='clean expression to gesture condition',input='expression-t*v_E, detached',type='forward_E_state_relay_detach_does_not_remove_forward_dependency'),
        dict(path='gesture self attention and prefix hidden tokens',input='current gesture plus clean expression/prefix/C',type='free_motion_temporal_relay'),
        dict(path='joint/prefix/condition projection,per-token LayerNorm,FFN,residual,position/time/person',input='per-token states or common exogenous values',type='no_independent_new_temporal_edge_in_these_operations')]
    save('all_temporal_path_classification.json',dict(paths=paths,
        all_temporal_information_and_current_free_latent_information_are_different_estimands=True,
        known_input_clamp_does_not_freeze_hidden_prefix_tokens=True,
        external_audio_future_context_is_not_future_motion_GT=True))
    save('source_bindings.json',dict(source=bind(Path(__file__)),original_model_text=bind(source),
        original_constructor=bind(backend),original_config=config_binding,
        prior_result=bind(PRIOR/'result.json'),prior_bindings=bind(PRIOR/'source_and_metadata_bindings.json')))
    save('result.json',dict(status='REJECT_CURRENT_FULL60_ALL_INFORMATION_APERTURE_PROPOSAL_NO_RUNNER_OR_MODEL_QUEUE',
        H_ATTENTION_LENGTH_MASK_IS_COMPLETE_TEMPORAL_ISOLATION=False,
        H_EQUAL_PARAMETER_COUNT_IMPLIES_EQUAL_MIXING_CAPACITY=False,
        H_HUBERT_BN_TRANSMITS_CURRENT_FREE_MOTION_X_IN_THIS_FORWARD=False,
        new_specific_findings=['Known-prefix hidden-token two-layer relay leaks all1200cross-free-block pairs in the naive mask graph',
            'Fixed-input per-head attention rank limits can change under block partition despite equal parameter counts',
            'External audio context mixing must not be conflated with free latent motion relay'],
        narrow_alternative='A precise E/G latent-message-mask intervention could be defined, but estimates that operator package only; no inherent amplitude-correction sign or main-cause certificate',
        rejection_reasons=['No original query-specific mask path','60data and condition contract not certified','No matched functional-capacity guarantee for a pure aperture estimand','No new physical corrective sign or nonduplicate full bounded protocol'],
        not_claims=['All context interventions are impossible','Attention causes the observed jitter','Rank16 is a whole-model bottleneck','Block masks must improve or harm quality'],
        transfer_to_independent_question='Original cached training-window selection/filter mechanism and provenance; source/metadata only first',
        historical_quality_and_UNKNOWNs='PRESERVED',new_arrays_models_gradients_physical_Q_remote=0,
        analysis_seconds=time.monotonic()-start))
    assert time.monotonic()-start<10
    save('analysis_manifest.json',dict(files=[bind(q)for q in sorted(P.rglob('*'))if q.is_file()]))
    print('COMPLETE_DESIGN_VERDICT: full60 all-information proposal rejected; prefix relay and rank ambiguity identified; no model or implementation queue')

if __name__=='__main__':main()
