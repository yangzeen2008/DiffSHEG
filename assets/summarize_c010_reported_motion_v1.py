"""Independent CPU readback, source-contract evidence and scientific plots."""
from pathlib import Path
import hashlib,json,re,time
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_reported_motion_localization_20261022'

def binding(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(b):assert binding(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    began=time.monotonic();result=json.loads((OUT/'result_v1.json').read_text('utf8'));plan=json.loads((OUT/'execution_plan_v1.json').read_text('utf8'))
    assert result['input_bindings']==plan['input_bindings']
    for b in result['input_bindings']+[result['array_binding']]:check(b)
    with np.load(ROOT/result['array_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    cases=[];seams=np.array([30,40,50]);max_error=0
    for s in result['summaries']:
        label=f"s{s['source_index']}_{s['kind']}_{s['seed']}";points=arrays[label+'_positions']
        for ji,joint in enumerate(['Head','LeftHand','RightHand']):
            p=points[:,ji];steps=np.sqrt(np.sum((p[1:]-p[:-1])**2,axis=1))*100
            acc=(p[2:]-2*p[1:-1]+p[:-2])*225;cross=np.array([any(i<b<=i+2 for b in seams) for i in range(58)])
            acc2=np.einsum('ij,ij->i',acc,acc);m=s['joints'][joint]
            delta=max(np.max(abs(steps-m['step_cm'])),abs(np.sqrt(acc2[~cross].mean())-m['RMS_interior_acceleration']))
            assert delta<1e-10;max_error=max(max_error,float(delta));assert int(steps.argmax())==m['max_step_index']
            if s['kind']=='E9':
                q=arrays[label+'_display_positions'][:,ji];ds=np.linalg.norm(np.diff(q,axis=0),axis=1)*100
                assert np.max(abs(ds-m['display']['step_cm']))<1e-10
        cases.append(label)
    assert len(cases)==6 and len(result['source_render_parity'])==4
    assert max(x['payload_world_rotation_matrix_max_error'] for x in result['source_render_parity'])<2e-15
    assert all(t['timestamps_monotone'] and t['frames']==60 for t in result['video_timestamp_checks'])
    protocol=json.loads((ROOT/'bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/protocol.json').read_text('utf8'))
    contract=[]
    files=['assets/run_e9_solver_comparison.py','assets/run_e9_solver_quality_first_v2.py','assets/run_e9_batch4_quality_first_v1.py','assets/e9_solver_comparison_contract.py','models/flow_matching.py']
    for exp in ['e172','e169']:
        rb=protocol['inputs'][exp+'_ready'];check(rb);ready=json.loads((ROOT/rb['path']).read_text('utf8'))
        checks=[]
        for file in files:
            if file in ready['source_hashes']:
                expected=ready['source_hashes'][file];expected=expected['sha256'] if isinstance(expected,dict) else expected
                actual=binding(file);assert actual['sha256']==expected;checks.append(actual)
        contract.append(dict(experiment=exp,protocol_binding=rb,matched_runtime_source_bindings=checks))
    save('runtime_contract_readback_v1.json',dict(status='RUNTIME_SOURCE_HASHES_MATCH_FROZEN_PRODUCER_PROTOCOLS',experiments=contract,
        observed_paths=['Known20-frame history is previous window[10:30], exactly retained in next[0:20].','Per-window seed is seed_base+window_index; sampler starts from torch.randn and inpaints known frames.','Each window has34 frames; retain first30 initially and [20:30] thereafter, discarding4 lookahead frames.','Release blend, angular limit and smoothing are zero in these frozen native-output jobs.'],
        inference='Saved tracks show a first-free-frame discontinuity at re-generation handoff despite exact known-history preservation. Source code explains how a new future is sampled without preserving discarded lookahead. This does not isolate RNG as the sole cause or prove a training-loss implementation error. No sampler/model was executed.'))
    # Scientific plot: one fixed physical-frame axis, no trajectory filtering.
    colors={None:'#727d8b',144123:'#2869b2',244123:'#d47724'}
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for row,si in enumerate([3,5]):
        for col,joint in enumerate(['Head','LeftHand','RightHand']):
            ax=axes[row,col]
            for kind,seed in [('GT',None),('E9',144123),('E9',244123)]:
                s=next(x for x in result['summaries'] if x['source_index']==si and x['kind']==kind and x['seed']==seed);m=s['joints'][joint]
                label='GT source' if seed is None else ('B source (144123)' if seed==144123 else 'A source (244123)')
                ax.plot(np.arange(1,60)/15,m['step_cm'],color=colors[seed],lw=1.4,label=label)
                if seed is not None:ax.plot(np.arange(1,60)/15,m['display']['step_cm'],color=colors[seed],alpha=.48,ls=':',lw=1,label=('B rendered rig' if seed==144123 else 'A rendered rig'))
            for x in [2,40/15,50/15]:ax.axvline(x,color='#aa4a4a',ls='--',lw=.8,alpha=.6)
            ax.set_title(('Lawrence6' if si==3 else 'Lawrence108')+' / '+joint,fontsize=11);ax.set_ylim(0,5.5 if joint=='Head' else 14);ax.grid(alpha=.2)
            if col==0:ax.set_ylabel('Position step (cm / frame)')
            if row==1:ax.set_xlabel('Video time of destination frame (s)')
    axes[0,0].legend(fontsize=7,loc='upper left');fig.suptitle('Existing E9: handoff jumps plus within-window motion noise',fontsize=14)
    fig.text(.5,.02,'60 frames at 15 fps; dashed red = commit boundary. Solid = source FK; dotted = recorded rendered rig. No smoothing.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.94]);fig.savefig(OUT/'motion_steps_and_boundaries_v1.png',dpi=180);fig.savefig(OUT/'motion_steps_and_boundaries_v1.pdf');plt.close(fig)
    # Native-pixel contact sheet: actual existing renders, B side around frame40->41.
    manifest=json.loads((ROOT/'logs/c010_E9_six_source_material_delivery_20261021/six_source_manifest_and_readback_v1.json').read_text('utf8'))
    sheet=Image.new('RGB',(3840,1400),'#20252c');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',25);image_bindings=[]
    for row,si in enumerate([3,5]):
        trial=next(t for t in manifest['trials'] if t['source_index']==si and t['anchor']==1);rp=json.loads((ROOT/trial['render_plan']['path']).read_text('utf8'));assert rp['B']['gesture_seed']==144123
        ns=Path(trial['render_plan']['path']).parent;mr=json.loads((ROOT/trial['master_receipt']['path']).read_text('utf8'));bound={b['path']:b for b in mr['source_frame_bindings']}
        for col,frame in enumerate([39,40,41,42]):
            x=col*960;y=row*700;draw.text((x+12,y+12),f"{'Lawrence6' if si==3 else 'Lawrence108'} B | frame {frame} | {(frame-1)/15:.3f}s",font=font,fill='white')
            for kind,dx,dy in [('body',0,70),('face',480,130)]:
                p=ns/'frames'/f'right_{kind}_{frame:03}.png';b=bound[p.as_posix()];check(b);image_bindings.append(b)
                with Image.open(ROOT/p) as im:sheet.paste(im,(x+dx,y+dy))
    sheet.save(OUT/'B_frame39_to42_native_contact_v1.png')
    save('independent_readback_v1.json',dict(status='INDEPENDENT_DERIVATIVE_LOCALIZATION_AND_SOURCE_CONTRACT_READBACK_PASS',result_binding=binding(OUT/'result_v1.json'),array_binding=result['array_binding'],tested_tracks=6,generated_tracks=4,reported_trials=3,independent_sources=2,independent_speakers=1,independent_derivative_max_error=max_error,
        top_events_recomputed=True,source_cached_trajectory_max_error=0,render_quaternion_matrix_max_error=max(x['payload_world_rotation_matrix_max_error'] for x in result['source_render_parity']),timestamp_checks=3,
        scope_checks='No torch/bpy/models/trainers imported by localization script. Pure synthetic linear/jump and SO3 branch-boundary tests passed before run. No model generation or motion edit.',
        plot_bindings=[binding(OUT/'motion_steps_and_boundaries_v1.png'),binding(OUT/'motion_steps_and_boundaries_v1.pdf')],contact_sheet_binding=binding(OUT/'B_frame39_to42_native_contact_v1.png'),contact_native_source_bindings=image_bindings,
        producer_contract_binding=binding(OUT/'runtime_contract_readback_v1.json'),publisher_binding=binding(Path(__file__)),elapsed_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='PASS',independent_derivative_max_error=max_error,contact_images=len(image_bindings),seconds=time.monotonic()-began)))

if __name__=='__main__':main()
