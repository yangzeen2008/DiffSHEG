"""Archive this completed current JSON only; no Q, metrics or motion decoding."""
import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_cold_state_crossover_math_v1 import rewritten
spec=importlib.util.spec_from_file_location('completed_archive_definition',ROOT/'assets/archive_c010_cold_state_crossover_v2.py')
D=importlib.util.module_from_spec(spec);spec.loader.exec_module(D)
P=ROOT/'logs/c010_clean_E_edge_CPU_20261109_v1'
REMOTE=ROOT/'logs/c010_clean_E_edge_real_LAN_20261109_once_v1'
main=rewritten(D.main,{
    "assert causal['metric_fields']==json.loads((P/'plan.json').read_text('utf-8'))['cold_metric_fields']":
        "assert json.loads((P/'plan.json').read_text('utf-8'))['cold_metric_fields']==['amplitude_absolute_error/block/'+span+'/gesture_pairwise_rms_radians/left_arm' for span in ('0:10','10:20','20:30')]",
    "G=v['G'],E=v['E']":"Q=v['Q'],M=v['M']",
    "['source','C00','C11','C10','C01','G','E','interaction','total']":
        "['source','B00','B11','B10','B01','Q','M','interaction','total']",
    "H_G=causal['H_G'],positive_G_sources=sum(x['G']>0":"H_Q=causal['H_Q'],positive_Q_sources=sum(x['Q']>0",
    "for k in ('G','E','interaction','total')":"for k in ('Q','M','interaction','total')",
    "obs=json.loads((P/'neural_terminal_observation.json').read_text('utf-8'))":
        "obs=dict(neural_completion=json.loads((P/'evidence/neural_completion.json').read_text('utf-8')))",
    "len(owner['role_exits'])==32":"len(owner['role_exits'])==22",
    'dict(E=23000,A=1000)':'dict(E=19000,A=3000)',
    "zero_allocator_at_scope_exit_certified=False,full_runtime_admission='NOT_CERTIFIED'":
        "zero_allocator_at_scope_exit_certified=obs['neural_completion']['scope_allocator_zero_certified'],CUDA_reserved_after_neural_scope=obs['neural_completion']['CUDA_reserved_after_cleanup'],full_runtime_admission='SEE_CURRENT_NATIVE_AND_EXIT_WITNESSES_NOT_HISTORICAL_REPAIR' if obs['neural_completion']['scope_allocator_zero_certified'] else 'NOT_CERTIFIED'",
},P=P,REMOTE=REMOTE)

if __name__=='__main__':main()
