# -*- coding: utf-8 -*-
"""Fresh checks and finite-scope receipt for the direct human start reply."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p

def main():
    p.common.framework_free();p.namespace('trial');protocol=p.load('protocol_v1.json');p.check(protocol)
    delivery=json.loads((ROOT/'logs/e289_reconstruction_preparation_20261014/delivery_receipt_v1.json').read_bytes())
    p.require(delivery['prepared_protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and delivery['new_actual_updates']==0 and not (p.OUT/'run_consumed_v1.json').exists(),'Exact prepared unconsumed two-update protocol')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(protocol['optimizer_updates']==2 and protocol['owner_seconds']==1200 and protocol['worker_seconds']==1080 and protocol['field_cap']==7002,'Concrete finite authorized scope')
    p.fresh_resource_preflight()
    out=ROOT/'logs/e290_reconstruction_trial_preflight_20261014';p.require(not out.exists(),'One finite authorization/preflight receipt');out.mkdir()
    receipt=dict(status='PASS_FRESH_PREFLIGHT_AUTHORIZED_TWO_UPDATE_RECONSTRUCTION_TRIAL',source_binding=p.snapshot('assets/preflight_e290_reconstruction_trial_v1.py')['binding'],protocol_binding=delivery['prepared_protocol_binding'],preparation_delivery_binding=p.snapshot('logs/e289_reconstruction_preparation_20261014/delivery_receipt_v1.json')['binding'],authorization=dict(human_reply='继续推进',context='Direct response to the prior explicit final question whether to start the prepared reconstruction-only group on this computer, at most2 actual updates and20 minutes',scope='Exactly one new reconstruction arm; archived baseline/full8 not rerun',maximum_new_updates=2,owner_seconds=1200,allow_pilot_or_long_training=False,allow_default_precision_change=False,allow_automatic_retry=False),physical_thresholds_rechecked=dict(bound_GPU_free_bytes=8<<30,host_free_bytes=16<<30,disk_free_bytes=8<<30),all_frozen_sources_materials_and_protected_files_verified=True,model_loaded=False,checkpoint_deserialized=False,optimizer_updates_before_start=0,independent_review=False)
    with (out/'preflight_and_scope_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=receipt['status'],binding=p.snapshot('logs/e290_reconstruction_trial_preflight_20261014/preflight_and_scope_v1.json')['binding'])))

if __name__=='__main__':main()
