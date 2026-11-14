"""Fresh read-only checks before the human-approved four-update local trial."""
from pathlib import Path
import ctypes,json,shutil,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p

def main():
    p.common.framework_free();p.namespace('trial');protocol=p.load('protocol_v1.json')
    delivery=json.loads((ROOT/'logs/e286_pair_execution_delivery_20261014/delivery_receipt_v1.json').read_bytes())
    p.require(p.snapshot(p.NS+'/protocol_v1.json')['binding']==delivery['prepared_trial_binding'],'Exact reviewed four-update protocol')
    p.require(protocol['mode']=='trial' and protocol['optimizer_updates']==4 and protocol['owner_seconds']==1200 and not (p.OUT/'run_consumed_v1.json').exists(),'Concrete bounded trial not previously consumed')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    p.require(inventory.returncode==0 and gpu[:2]==[p.UUID,p.GPU_NAME] and int(gpu[2])>=8192,'Actual bound GPU8GiB free')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory)
    p.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) and memory.available>=16<<30,'Current free host16GiB')
    disk=shutil.disk_usage(ROOT).free;p.require(disk>=8<<30,'Current free disk8GiB')
    out=ROOT/'logs/e287_local_pair_trial_preflight_20261014';p.require(not out.exists(),'One authorization/preflight receipt');out.mkdir()
    receipt=dict(status='PASS_FRESH_PREFLIGHT_CONCRETE_FOUR_UPDATE_TRIAL',source_binding=p.snapshot('assets/preflight_e287_local_pair_trial_v1.py')['binding'],protocol_binding=delivery['prepared_trial_binding'],validated_execution_binding=delivery['actual_outcome_binding'],authorization=dict(human_reply='继续推进',context='Direct response to the prior explicit question whether to start two arms of two updates, four total, budget20 minutes',interpretation='Start only that concrete bounded local trial',max_updates=4,owner_seconds=1200,allow_pilot_or_long_training=False,allow_default_precision_change=False),current_GPU_inventory=inventory.stdout.decode(),current_free_host_bytes=memory.available,current_free_disk_bytes=disk,optimizer_updates_before_start=0,independent_review=False)
    with (out/'preflight_and_scope_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=receipt['status'],binding=p.snapshot('logs/e287_local_pair_trial_preflight_20261014/preflight_and_scope_v1.json')['binding']),ensure_ascii=False))

if __name__=='__main__':main()
