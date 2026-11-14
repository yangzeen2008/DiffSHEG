"""Author CPU audit of signed SSE decompositions and prior full-chain scores."""
from pathlib import Path
import importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def main():
    start=time.monotonic()
    import numpy as np
    p=json.loads((c.OUT/'protocol_v1.json').read_bytes());d=json.loads((c.OUT/'drift_metrics_v1.json').read_bytes());q=json.loads((ROOT/c.OLD/'quality_metrics_v1.json').read_bytes())
    for r in p['inputs']+p['sources']:c.verify(r)
    layout=json.loads((c.OUT/'preview_layout_v2.json').read_bytes());c.verify(layout['source_snapshot'])
    bankrow=next(r for r in p['inputs'] if r['binding']['path'].endswith('/bank/inputs.npz'))
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:
        mean=z['face_mean'].astype(np.float64);std=z['face_std'].astype(np.float64);gt=z['raw_gt_face'].astype(np.float64)
    names=c.literals('utils/deployment_contract.py','FACIAL_CHANNELS');mouth=[i for i,n in enumerate(names) if n.startswith(('mouth','jaw'))]
    old={(r['clip'],r['seed'],r['steps']):r['statistics'] for r in q['case_rows'] if r['scope']=='complete180'}
    rows=[]
    for seed in p['retained_seeds']:
        arrays={s:np.load(ROOT/c.OLD/f'committed_{s}_{seed}.npy',allow_pickle=False).astype(np.float64) for s in (50,25)}
        for ci,clip in enumerate(p['retained_clips']):
            case=next(r for r in d['case_rows'] if r['clip']==clip and r['seed']==seed)
            selected=lambda key:[r for r in d[key] if r['clip']==clip and r['seed']==seed]
            channels=selected('channel_rows');blocks=selected('commit_block_rows');frames=selected('per_frame_rows')
            for s in (50,25):
                c.require(abs(case[f'arm_rmse{s}']-old[(clip,seed,s)]['pose']['arm']['pose_rms_deg'])<1e-9,'Previous arm RMS score replay')
                c.require(abs(case[f'mouth_rmse{s}']-old[(clip,seed,s)]['face']['mouth_jaw']['rmse'])<1e-12,'Previous mouth score replay')
            sums={}
            for s in (50,25):
                delta=arrays[s][ci,:,141:]*std+mean-gt[ci,:180]
                sums[s]=math.fsum(float(delta[t,k])**2 for t in range(180) for k in mouth)
                for k in range(51):
                    manual=math.fsum(float(delta[t,k])**2 for t in range(180));r=next(r for r in channels if r['channel']==names[k])
                    c.require(abs(manual-r[f'SSE{s}'])<1e-10,'Per-channel scalar SSE')
            excess=sums[25]-sums[50]
            for total in (case['mouth_SSE_excess'],math.fsum(r['mouth_SSE_excess'] for r in blocks),math.fsum(r['SSE_excess'] for r in channels if r['is_mouth_jaw']),math.fsum(r['mouth_SSE_excess'] for r in frames)):
                c.require(abs(total-excess)<1e-10,'Signed SSE conservation; negatives retained')
            c.require(len(blocks)==16 and len(frames)==180 and len(channels)==51,'Complete case coverage')
            rows.append(dict(clip=clip,seed=seed,mouth_SSE50=sums[50],mouth_SSE25=sums[25],signed_excess=excess,negative_blocks=sum(r['mouth_SSE_excess']<0 for r in blocks),negative_mouth_channels=sum(r['SSE_excess']<0 for r in channels if r['is_mouth_jaw'])))
    c.require(len(d['joint_rows'])==376 and len(d['history_rows'])==128,'All joints and histories retained')
    plan=json.loads((c.OUT/'next_cross_history_design_v1.json').read_bytes());sel=d['selected_case']
    peak=max((r for r in sel['top_blocks'] if r['window_index']>0),key=lambda r:r['mouth_SSE_excess'])
    c.require(plan['window_index']==peak['window_index']==7 and plan['expected_field_calls']==600 and not plan['authority_issued'] and not plan['execution_ready'],'Proposed cross-history design only')
    for version in (1,2):
        v=json.loads((c.OUT/f'render_receipt_v{version}.json').read_bytes())
        c.require(v['full_video_audio_decode_passed'] and v['video_frame_count']==180 and v['original_GT_BVH_alignment_max_deg']<.001,'Media/source alignment')
        for b in v['artifact_bindings']:c.require(c.snapshot(b['path'])['binding']==b,'Original preview raw binding')
    c.require(time.monotonic()-start<30 and c.rss()<p['host_rss_bytes'],'CPU observed audit budgets')
    report=dict(status='PASS_AUTHOR_SIGNED_SSE_AND_PREVIOUS_SCORE_AUDIT',rows=rows,method='Python math.fsum of scalar coefficient residual squares, channel/block/frame decompositions, previous E251 SO3 scores',
        source_snapshot=c.snapshot('assets/audit_e252_drift_v1.py'),protocol_binding=c.snapshot(c.NS+'/protocol_v1.json')['binding'],drift_binding=c.snapshot(c.NS+'/drift_metrics_v1.json')['binding'],
        author_is_reviewer=True,independent_review=False,scientific_acceptance_margin_set=False,numeric_tolerances=dict(SSE_absolute=1e-10,arm_deg_absolute=1e-9,mouth_rmse_absolute=1e-12),
        visual_QA=dict(peak_and_timeline_inspected=True,layout_v1_footer_collision=True,layout_v2_footer_clear=True,no_claim_of_face_mesh_or_perceptual_quality=True),
        elapsed_seconds=time.monotonic()-start,peak_rss_bytes=c.rss(),OS_hard_timeout=False,model_calls=0,cuda_calls=0,optimizer_updates=0)
    print(json.dumps(dict(status=report['status'],binding=c.save('drift_self_review_v1.json',report),cases=len(rows))))
if __name__=='__main__':main()
