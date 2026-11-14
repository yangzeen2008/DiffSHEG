"""Recover completed seen evidence after the frozen wall cap interrupts old-holdout tracking.

CPU/read-only model inspection only: no model construction, forward pass or update.
The original STOP and its error remain intact, and the report has a distinct status.
"""
import hashlib
import json
import time
import continue_v5_memorization_benchmark as c


def main():
    out=c.OUT
    assert not (out/'report.json').exists(), 'Never replace a completed report'
    stop=json.loads((out/'stop.json').read_text())
    assert stop['error']=="TimeoutError('Total wall-clock cap reached')", stop
    assert stop['seconds']>=c.MAX_SECONDS
    protocol=json.loads((out/'protocol.json').read_text())
    assert c.sources()==protocol['source_hashes']
    assert c.b.digest(out/'data.npz')==protocol['data_sha256']
    checkpoint=c.torch.load(str(out/'final_benchmark.tar'),map_location='cpu',mmap=True)
    assert checkpoint['scope']=='MEMORIZATION_CONTINUATION_NOT_PRODUCTION'
    assert checkpoint['protocol_sha256']==c.b.digest(out/'protocol.json')
    step=checkpoint['step']
    seen=json.loads((out/f'seen_step{step:04d}_report.json').read_text())
    assert (out/f'seen_step{step:04d}_outputs.npz').exists()
    assert not (out/f'heldout_train_step{step:04d}_report.json').exists()
    assert {int(s['step']) for s in checkpoint['opt_encoder']['state'].values()}=={step}
    rows=[json.loads(line) for line in (out/'training.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(c.START+1,step+1))
    history=[json.loads((c.PARENT/'report.json').read_text())['history'][-1]]
    history.extend(json.loads(p.read_text()) for p in sorted(out.glob('seen_step*_report.json')))
    assert history[-1]==seen and len({r['step'] for r in history})==len(history)
    state=hashlib.sha256()
    for name,value in checkpoint['encoder'].items():
        state.update(name.encode());state.update(value.contiguous().numpy().tobytes())
    resume=json.loads((out/'resume_check.json').read_text())
    report={'status':'BOUNDED_CONTINUATION_TIME_CAP_SEEN_SAVED',
        'updates':step,'additional_updates':step-c.START,'stop_reason':'TIME_CAP_DURING_OLD_HOLDOUT_TRACKING',
        'initial_state_sha256':resume['model_sha256'],'final_state_sha256':state.hexdigest(),
        'final_adam_sha256':c.nested_hash(checkpoint['opt_encoder']),
        'checkpoint_sha256':c.b.digest(out/'final_benchmark.tar'),'history':history,'heldout':None,
        'seconds':stop['seconds'],'source_unchanged':True,'peak_allocated_mib':None,
        'limitations':protocol['limitations']+' The old-holdout tracking assessment did not complete within the wall cap; no incomplete tracking metrics are used.',
        'postprocessing':{'local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
            'cpu_only':True,'training_or_inference_performed':False,
            'original_stop_preserved':True,'checkpoint_state_verified':True,
            'live_state_after_interrupted_tracking_not_verified':True}}
    c.save_json('report.json',report)
    c.save_json('finalization.json',{'status':report['status'],'step':step,'checks_passed':True,
        'source_script_sha256':c.b.digest(__file__)})
    print(json.dumps({'status':report['status'],'step':step,'heldout_completed':False}),flush=True)


if __name__=='__main__':main()
