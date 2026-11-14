"""Prepare a disabled replacement lifecycle; never starts GPU work."""
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import measure_c010_decoder_graph_inference_v1 as F
from utils.c010_es_owned_process import bounded_json,file_binding,require

FAILED=ROOT/'logs/c010_decoder_graph_inference_real_20261025T105600Z'
OUT=ROOT/'logs/c010_decoder_graph_exit_boundary_v2_20261025'


def prepare():
    p=F.load(FAILED/'measurement_protocol_v1.json');F.B.sources(p)
    audit=F.Q.read(FAILED/'saved_array_audit_v1.json');life=F.Q.read(FAILED/'actual_run/lifecycle_v1.json')
    require(audit['raw_arrays_bitwise_equal']==34 and life['resources_closed'] and not life['remaining_job_PIDs'],'Preserved failed actual source and saved parity')
    OUT.mkdir(exist_ok=False);new=copy.deepcopy(p)
    new.update(schema='c010_decoder_graph_exit_boundary_v2',protocol_file=str(OUT/'disabled_protocol_v2.json'),execution_enabled=False,execution_ready=False,
        lifecycle_kind='synchronized_owned_process_exit_with_graph_leases',native_library_destructor_fix_claimed=False,failed_attempt_binding=file_binding(FAILED/'actual_run/lifecycle_v1.json'),
        saved_array_audit_binding=file_binding(FAILED/'saved_array_audit_v1.json'),new_GPU_execution_validated=False,queued_actions=[])
    paths=[ROOT/'utils/c010_graph_owned_exit_v2.py',ROOT/'assets/run_c010_graph_exit_boundary_v2.py',Path(__file__),FAILED/'native_exit_event_v1.json',FAILED/'actual_run/lifecycle_v1.json',FAILED/'saved_array_audit_v1.json']
    new['source_bindings']=list({b['path']:b for b in p['source_bindings']+[file_binding(x) for x in paths]}.values())
    bounded_json(OUT/'disabled_protocol_v2.json',new)
    print(dict(status='REPLACEMENT_OWNED_EXIT_IMPLEMENTED_DISABLED',new_fields=0,new_updates=0))


if __name__=='__main__':prepare()
