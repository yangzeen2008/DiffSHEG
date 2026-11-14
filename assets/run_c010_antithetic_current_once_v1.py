"""This chat's bounded 8-forward/8-VJP/zero-update attempt; never retries."""
from pathlib import Path
import hashlib
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v1 as B


def main():
    contract,_=B.prepared(B.PATHS)
    B.O.require(not B.PATHS.output.exists(), 'Never reuse a prior or failed run')
    if B.PATHS.activation.exists():
        B.O.require(B.PATHS.activation.is_dir() and not any(B.PATHS.activation.iterdir()),
                    'Only resume this observed empty pre-issuance directory; never reissue activation or claim')
    else:
        B.PATHS.activation.mkdir(exist_ok=False)
    now=time.time()
    context=dict(scoped_action='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE',
        user_instruction_verbatim='\u7ee7\u7eed\u63a8\u8fdb',
        scope_explanation='Direct continuation of the immediately preceding completed preparation and concrete next action: '
            'one E9/Adam1510, original nine-term, fixed bank16 observation; 8 forwards, 8 VJPs, 0 updates, '
            '1200 seconds total, original resource caps, stop without retry; no training, generation or scoring.',
        context_evidence='Current user reply to this chat; no fabricated message identifier.',
        expected_counts=dict(model_calls=8,VJPs=8,updates=0),training_authorized=False)
    activation=dict(activation_enabled=True,scope=context['scoped_action'],run_id=B.RUN_ID,
        training_authorized=False,contract_binding=B.binding(B.PATHS.prep/'execution_contract_v1.json'),
        provenance_sha256=contract['provenance_sha256'],output_root=contract['output_root'],
        single_attempt=True,automatic_retry=False,issued_at_unix=now,expires_at_unix=now+1800,context=context)
    proposal=ROOT/'paper-workbench/records/2026-11-07-c010-antithetic-one-shot-bridge.md'
    proposal_bytes=proposal.read_bytes()
    B.S.save(B.PATHS.activation/'contextual_zero_update_scope_v1.json',dict(context=context,
        issuer_source=B.binding(Path(__file__)),prior_proposal=dict(path=str(proposal),
            bytes=len(proposal_bytes),sha256=hashlib.sha256(proposal_bytes).hexdigest()),
        training_authorized=False,unverified_first_real_cold_path=True))
    # Publish last; only this new zero-update scope is issued, never a training grant.
    B.S.save(B.PATHS.activation/'activation_v1.json',activation)
    B.load_activation(starting=True)
    result=None;failure=None;started=time.monotonic()
    try:
        result=B.owner_main()
        return 0 if result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' else 1
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        unchanged=all(B.binding(row['path'])==row for row in contract['runtime_source_bindings'])
        B.S.save(B.PATHS.activation/'attempt_terminal_v1.json',dict(
            status='PASS' if result is not None and result['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' and unchanged else 'STOP',
            owner_result=result,failure=failure,seconds=time.monotonic()-started,
            runtime_sources_unchanged=unchanged,training_authorized=False,updates=0,
            actual_counts_require_worker_evidence=True,automatic_retry=False,queue=[]))
        print(B.json.dumps(dict(status=None if result is None else result['status'],failure=failure,
            runtime_sources_unchanged=unchanged,updates=0,automatic_retry=False),ensure_ascii=False),flush=True)


if __name__=='__main__':raise SystemExit(main())
