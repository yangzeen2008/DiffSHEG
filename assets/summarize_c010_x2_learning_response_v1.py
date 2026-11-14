"""Summarize saved actual x2 U/W bridge responses, never motion quality or a run."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_x2_learning_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main(root):
    started=time.monotonic();root=Path(root).resolve();run=root/'actual_run';p=C.load(root/'enabled_protocol_v1.json');C.sources(p)
    complete=C.read(run/'completion_v1.json');w=C.read(run/'worker_result_v1.json');reader=C.read(run/'CPU_readback_v1.json')
    require(complete['schema']=='c010_x2_learning_completion_v1' and complete['quality_eligible'] and C.classify(p,w)['quality_eligible'],'Actual complete both-gates-pass pair')
    for b in complete['bindings']:require(file_binding(b['path'])==b,'Completed learning artifact bytes')
    require(reader['worker_binding']==file_binding(run/'worker_result_v1.json') and reader['observation_sets']==96,'Existing actual independent artifact readback')
    b=w['observations_binding'];require(file_binding(b['path'])==b,'Actual saved training-bridge observations')
    out=root/'saved_response_summary_v1';out.mkdir(exist_ok=False)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    import numpy as np
    rows=[]
    with np.load(b['path'],allow_pickle=False) as z:
        for scheme in C.SCHEMES:
            for source in range(4):
                dE=[];aE=[];cross=[]
                for draw in range(8):
                    prefix=f'{scheme}_s32_r{source}_d{draw}';mask=z[prefix+'_mask'];n=int(mask[0,:,0].sum())
                    require(n in (0,20),'Actual observed free support')
                    d=z[prefix+'_DC'][:,n:].astype(np.float64);a=z[prefix+'_AC'][:,n:].astype(np.float64)
                    require(d.shape==a.shape==(1,34-n,24) and np.isfinite(d).all() and np.isfinite(a).all(),'Finite actual saved branch responses')
                    dE.append(float(np.mean(d*d)));aE.append(float(np.mean(a*a)));cross.append(float(np.mean(d*a)))
                de=math.fsum(dE)/8;ae=math.fsum(aE)/8;ce=math.fsum(cross)/8
                operation=next(r for r in w['operation_checks'] if r['scheme']==scheme and r['source_index']==source)
                rows.append(dict(scheme=scheme,source_index=source,DC_RMS=math.sqrt(de),AC_RMS=math.sqrt(ae),total_RMS=math.sqrt(de+ae+2*ce),
                    AC_energy_fraction=ae/(de+ae),cross_energy=ce,original_loss_decrease_percent=100*(operation['baseline']-operation['final'])/operation['baseline']))
    require(file_binding(b['path'])==b and time.monotonic()-started<30,'Read-only bounded summary')
    report=dict(schema='c010_saved_x2_learning_response_summary_v1',status='ACTUAL_X2_TRAINING_BRIDGE_RESPONSE_SUMMARY_NOT_QUALITY',rows=rows,
        scope='Four original monitor sources,8 draws each, saved final bridge DC/AC, not own-history motion, normalized FM residual units',
        actual_new_fields=0,actual_new_AD=0,actual_new_optimizer_instances=0,actual_new_updates=0,actual_new_sampling=0,development_label_payload_reads=0,
        quality_evaluated=False,quality_protocol_changed=False,independent_confirmation=False,
        input_bindings=[file_binding(run/'completion_v1.json'),file_binding(run/'worker_result_v1.json'),file_binding(run/'CPU_readback_v1.json'),b],
        script_binding=file_binding(__file__),elapsed_seconds=time.monotonic()-started,queued_actions=[])
    bounded_json(out/'response_summary_v1.json',report)
    print(dict(status=report['status'],rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
