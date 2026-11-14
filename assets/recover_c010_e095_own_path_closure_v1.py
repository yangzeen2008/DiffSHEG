"""CPU-only closure recovery; preserve the original owner STOP and all outputs."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_own_path_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    b=Path(p).read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def main():
    import psutil
    owner=read(OUT/'owner_result_v1.json');worker=read(OUT/'worker_result_v1.json')
    assert owner['status']=='STOP_NO_AUTO_RETRY' and owner['exit_code']==0 and owner['stop_reason'] is None
    assert worker['model_calls']==4000 and worker['status']=='COMPLETE_TWO_E14_ACTUAL_PATH_AND_STATE_HISTORY_CORNERS'
    identities=[]
    for pid,created in owner['observed_processes'].items():
        try:
            p=psutil.Process(int(pid));alive=p.create_time()==created and p.is_running()
        except psutil.NoSuchProcess:alive=False
        assert not alive,'Original identity is still alive; do not recover closure'
        identities.append(dict(pid=int(pid),original_create_time=created,original_identity_alive=False))
    for cap in worker['captures']:assert binding(cap['output']['path'])==cap['output']
    calls=[json.loads(x) for x in (OUT/'model_calls_v1.jsonl').read_text('utf8').splitlines()]
    assert [r['call'] for r in calls]==list(range(1,4001))
    receipt=dict(status='PASS_CPU_CLOSURE_RECOVERY_NO_MODEL_RETRY',owner_original_success=False,owner_STOP_preserved=True,
        worker_exit_code=0,resources_closed_now=True,identities=identities,
        owner_binding=binding(OUT/'owner_result_v1.json'),worker_binding=binding(OUT/'worker_result_v1.json'),
        script_binding=binding(Path(__file__)),model_calls_already_completed=4000,new_model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[])
    with (OUT/'CPU_closure_recovery_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
