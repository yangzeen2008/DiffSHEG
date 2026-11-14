"""One current cross-recording 8/8/0 replication; no automatic later batch."""
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_cross_batch_v3 as V


def main():
    ns=V.namespace();B=V.B;p=V.PATHS
    contract,refs=ns['prepared'](p)
    B.O.require(not p.activation.exists() and not p.output.exists(),'One new cross-recording attempt only')
    p.activation.mkdir(exist_ok=False)
    context=dict(scoped_action='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE',
        user_instruction_verbatim='\u7ee7\u7eed\u63a8\u8fdb',
        scope_explanation='Current continuation authorizes one cross-recording replication, bank positions16:32, '
            'indices1605..1620, recording1_wayne_0_11_11. Same E9/Adam1510, nine weighted terms, full scope, '
            'common noise/t/other seeds and equal-cost controls. Exactly8 forwards/8 VJPs/0 updates,1200s, '
            'unchanged caps. No training, generation, scoring, sealed sources or automatic next group.',
        context_evidence='Current user instruction in this chat; no invented message ID.',
        expected_counts=dict(model_calls=8,VJPs=8,updates=0),training_authorized=False,
        train_indices=list(V.INDICES),selection_binding=B.binding(p.prep/'selection_v1.json'))
    now=time.time()
    activation=dict(activation_enabled=True,scope=context['scoped_action'],run_id=p.run_id,
        training_authorized=False,contract_binding=B.binding(p.prep/'execution_contract_v1.json'),
        provenance_sha256=contract['provenance_sha256'],output_root=contract['output_root'],
        single_attempt=True,automatic_retry=False,issued_at_unix=now,expires_at_unix=now+1800,context=context)
    B.S.save(p.activation/'contextual_zero_update_scope_v1.json',dict(context=context,
        issuer_source=B.binding(Path(__file__)),prior_accepted_observation=B.binding(V.BASELINE_EVIDENCE),
        training_authorized=False,independent_population_claim=False))
    B.S.save(p.activation/'activation_v1.json',activation)
    ns['load_activation'](p,starting=True)
    started=time.monotonic();result=failure=None
    try:
        result=ns['owner_main']()
        return 0 if result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' else 1
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        unchanged=all(B.binding(r['path'])==r for r in contract['runtime_source_bindings'])
        B.S.save(p.activation/'attempt_terminal_v1.json',dict(
            status='PASS' if result is not None and result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' and unchanged else 'STOP',
            owner_result=result,failure=failure,seconds=time.monotonic()-started,runtime_sources_unchanged=unchanged,
            updates=0,training_authorized=False,actual_counts_require_worker_evidence=True,automatic_retry=False,queue=[]))
        print(B.json.dumps(dict(status=None if result is None else result['status'],failure=failure,
            runtime_sources_unchanged=unchanged,updates=0,automatic_retry=False),ensure_ascii=False),flush=True)


if __name__=='__main__':raise SystemExit(main())
