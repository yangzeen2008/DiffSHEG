"""This chat's independent v2 phase-fix observation; one attempt, no training."""
from pathlib import Path
import hashlib
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v2 as V


def main():
    ns=V.namespace();B=V.B;paths=V.PATHS
    contract,_=ns['prepared'](paths)
    B.O.require(not paths.activation.exists() and not paths.output.exists(),'Only the new independent v2 attempt')
    paths.activation.mkdir(exist_ok=False)
    context=dict(scoped_action='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE',
        user_instruction_verbatim='\u7ee7\u7eed\u63a8\u8fdb',
        scope_explanation='Current direct continuation of the concrete independent v2 phase-fix proposal: '
            'E9/Adam1510, original nine terms and full network, fixed bank16, 8 forwards/8 VJPs/0 updates, '
            '1200 seconds and unchanged admission floors/runtime caps. The consumed v1 STOP is preserved. '
            'No automatic retry, training, generation, scoring or sealed-output access.',
        context_evidence='Current user reply in this chat; no invented message identifier.',
        expected_counts=dict(model_calls=8,VJPs=8,updates=0),training_authorized=False)
    now=time.time()
    activation=dict(activation_enabled=True,scope=context['scoped_action'],run_id=paths.run_id,
        training_authorized=False,contract_binding=B.binding(paths.prep/'execution_contract_v1.json'),
        provenance_sha256=contract['provenance_sha256'],output_root=contract['output_root'],
        single_attempt=True,automatic_retry=False,issued_at_unix=now,expires_at_unix=now+1800,context=context)
    proposal=ROOT/'paper-workbench/records/2026-11-07-c010-antithetic-first-real-stop-and-phase-fix.md'
    raw=proposal.read_bytes()
    B.S.save(paths.activation/'contextual_zero_update_scope_v1.json',dict(context=context,
        issuer_source=B.binding(Path(__file__)),prior_proposal=dict(path=str(proposal),bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest()),prior_consumed_output=str(B.PATHS.output),training_authorized=False))
    B.S.save(paths.activation/'activation_v1.json',activation)
    ns['load_activation'](paths,starting=True)
    result=failure=None;started=time.monotonic()
    try:
        result=ns['owner_main']()
        return 0 if result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' else 1
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        unchanged=all(B.binding(row['path'])==row for row in contract['runtime_source_bindings'])
        B.S.save(paths.activation/'attempt_terminal_v1.json',dict(
            status='PASS' if result is not None and result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' and unchanged else 'STOP',
            owner_result=result,failure=failure,seconds=time.monotonic()-started,
            runtime_sources_unchanged=unchanged,updates=0,training_authorized=False,
            actual_counts_require_worker_evidence=True,automatic_retry=False,queue=[]))
        print(B.json.dumps(dict(status=None if result is None else result['status'],failure=failure,
            runtime_sources_unchanged=unchanged,updates=0,automatic_retry=False),ensure_ascii=False),flush=True)


if __name__=='__main__':raise SystemExit(main())
