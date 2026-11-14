# -*- coding: utf-8 -*-
"""Final artifact and owned-process readback after workbench publication."""
from pathlib import Path
import ast,hashlib,json,psutil
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Scott101_two_anchor_20261021';OUT=ROOT/NS

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())

def main():
    h=read(NS+'/current_handoff_and_result_v1.json');v=read(NS+'/four_composition_readback_v1.json')
    plan=read(NS+'/encoding_execution_plan_v2.json');bindings=h['verified_input_bindings']+h['protected_bindings']
    bindings += [h[k] for k in ('record_binding','verification_binding','visual_binding','publisher_binding')]
    bindings += [plan[k] for k in ('effective_encoder','frozen_prepared_encoder','verifier')]
    assert h['new_model_calls']==h['new_updates']==h['ratings']==0 and not h['quality_accepted']
    assert (h['cumulative_pairing_sources'],h['cumulative_pairing_trials'])==(2,4)
    for a in ('anchor_E1','anchor_E2'):
        n=NS+'/'+a
        for name in ('render_plan_v1.json','render_receipt_v1.json','CPU_process_exit_v1.json','owned_process_start_v1.json'):
            bindings.append(bind(n+'/'+name))
        e=read(n+'/encoding_and_decode_receipt_v1.json');bindings+=e['source_frame_bindings']
        assert e['source_binding']==plan['effective_encoder'] and len(e['source_frame_bindings'])==240
        m=read(n+'/lossless_encoding_and_decode_receipt_v1.json')
        assert m['master_RGB_all60_bitwise_equal'] and m['master_PCM_bitwise_equal'] and m['source_binding']==plan['effective_encoder']
        assert m['input_RGB24_frame_hashes']==e['input_RGB24_frame_hashes']
        assert len(list((ROOT/n/'frames').glob('*.png')))==240
    unique={b['path']:b for b in bindings}
    for b in unique.values():assert bind(b['path'])==b,b['path']
    for p in h['processes']:
        assert not psutil.pid_exists(p['pid']) or psutil.Process(p['pid']).create_time()!=p['birth']
    for p in ('assets/run_c010_E9_Scott101_two_anchor_v1.py','assets/render_c010_E9_Scott101_pair_v1.py',
              'assets/encode_c010_E9_Scott101_pair_v2.py','assets/verify_c010_E9_Scott101_four_compositions_v1.py',
              'assets/publish_c010_E9_Scott101_two_anchor_v1.py','assets/verify_c010_E9_Scott101_delivery_v1.py'):
        ast.parse((ROOT/p).read_text('utf8'))
    tasks=(ROOT/'paper-workbench/tasks.md').read_text('utf8')
    assert tasks.count('- 当前唯一下一项为按固定源顺序准备Solomon57的两锚点CPU人物诊断')==1
    assert '- 当前唯一下一项为按固定源顺序处理Scott101' not in tasks
    result=dict(status='PASS_SCOTT101_DELIVERY_HASH_AND_OWNED_PROCESS_READBACK',checked_bindings=list(unique.values()),
        handoff_binding=bind(NS+'/current_handoff_and_result_v1.json'),verifier_binding=bind('assets/verify_c010_E9_Scott101_delivery_v1.py'),
        workbench_bindings=[bind(p) for p in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md')],
        owned_processes_gone=True,all480_source_PNG_hashes_unchanged=True,master120_RGB_and_PCM_bitwise_equal=True,
        original_swapped_component_marginals_exact=v['original_and_swapped_component_marginals_exact'],
        manuscript_and_original_protocol_unchanged=True,quality_accepted=False,human_readability_or_coordination_accepted=False,
        ratings=0,new_model_calls=0,new_updates=0,available_RAM_GiB=psutil.virtual_memory().available/2**30)
    with (OUT/'delivery_verification_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],bindings=len(unique),owned_processes_gone=True,available_RAM_GiB=round(result['available_RAM_GiB'],2))))

if __name__=='__main__':main()
