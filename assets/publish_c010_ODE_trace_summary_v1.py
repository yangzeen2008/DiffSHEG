"""Read measured stages into a compact summary and an explanatory scientific figure."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def rms(x):return float(np.sqrt(np.mean(np.square(x))))


def main():
    d=read(OUT/'physical_stage_metrics_v1.json');c=read(OUT/'coordinate_residual_readback_v1.json')
    clamp=read(OUT/'last_clamp_readback_v1.json');receipt=read(OUT/'runtime/supervisor_receipt.json');report=read(OUT/'runtime/worker_report_v1.json')
    rows=[]
    for summary in d['summaries']:
        kind=summary['kind'];late=summary['stages'][37];final=summary['final_pooled']
        midpoint=[r for r in d['midpoints'] if r['kind']==kind]
        midpoint_summary={field:{key:rms([r[key][field] for r in midpoint]) for key in ('linear_path_metrics','actual_path_metrics','final_metrics')}
            for field in ('interior_hand_jerk_RMS','arm_generated_pose_GT_RMS_deg')}
        rows.append(dict(kind=kind,focus=summary['focus_stages'],final=final,
            final_over_tau026_endpoint_estimate={k:final[k]/late['pooled_RMS'][k] for k in final},
            strict_tau05_comparison=midpoint_summary))
    cond=[r for r in clamp['rows'] if r['window_index']]
    pooled_clamp={k:{c:rms([r[c][k] for r in cond]) for c in ('reconstructed_pre_clamp_metrics','final_metrics')}
        for k in ('seam_hand_acceleration_RMS','seam_hand_jerk_RMS')}
    result=dict(status='ACTUAL_RK4_STAGE_TRACE_REVIEWED_NO_TRAINING',strata=rows,
        actual_coordinate_residual_summaries=c['summaries'],last_clamp=pooled_clamp,
        last_clamp_window_ratio_ranges=clamp['conditional_ratio_ranges'],
        measured_scope='Same four trajectories, one speaker;16 windows and800 solver steps are dependent observations.',
        interpretation=['All16 actual free-coordinate residual curves decrease at each numerical step; this metric does not show a late numerical blow-up.',
            'Tangent endpoint estimates already have large physical dynamics well before the last step. Their late increase is not the same as actual noisy-state residual increasing.',
            'Final known-history copy changes seam geometry but leaves free-only interior dynamics identical. Pre-copy history was not a valid committed history, so cancelling that copy is not a repair.',
            'No unique training/solver cause or early termination candidate is accepted.'],
        field_calls=report['field_calls'],elapsed_seconds=receipt['elapsed_seconds'],optimizer_updates=0,
        process_tree_peak_MiB=receipt['process_tree_peak_rss_bytes']/2**20,
        allocator_peak_MiB=receipt['peak_reported_cuda_allocated_bytes']/2**20,
        trace_array_MiB=report['actual_trace_bytes']/2**20,cleanup_verified=receipt['cleanup_verified'])
    with (OUT/'summary_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),constrained_layout=True)
    colors={'conditional':'#2468A2','first_window':'#B36B13'}
    for summary in c['summaries']:
        axes[0].plot(np.r_[np.linspace(1,0,51)],summary['all51_stage_over_final'],label=summary['kind'],color=colors[summary['kind']])
    axes[0].set_title('Actual noisy-state coordinate residual')
    axes[0].set_ylabel('Relative to own final residual')
    axes[0].set_xlabel('Solver tau (1=noise, 0=final)');axes[0].invert_xaxis();axes[0].legend(fontsize=8)
    for summary in d['summaries']:
        axes[1].plot([s['solver_tau'] for s in summary['stages']],
                     [s['pooled_over_final']['interior_hand_jerk_RMS'] for s in summary['stages']],
                     label=summary['kind'],color=colors[summary['kind']])
        axes[1].scatter([0],[1],color=colors[summary['kind']],s=25)
    axes[1].axhline(1,color='black',linestyle='--');axes[1].set_ylim(.65,1.4);axes[1].invert_xaxis()
    axes[1].set_title('Tangent endpoint estimate: hand jerk')
    axes[1].set_ylabel('Endpoint estimate / final jerk');axes[1].set_xlabel('Solver tau; dot=integrated final')
    ratios=[r['final_over_reconstructed_pre_clamp']['seam_hand_jerk_RMS'] for r in cond]
    axes[2].bar(np.arange(12),ratios);axes[2].axhline(1,color='black',linestyle='--');axes[2].set_ylim(.85,1.3)
    axes[2].set_title('Last history copy: seam jerk')
    axes[2].set_ylabel('Final / reconstructed pre-copy');axes[2].set_xlabel('Fixed12 conditional-window order')
    fig.suptitle('Different questions: actual state, endpoint estimate, final history copy')
    for ext in ('png','pdf'):
        p=OUT/f'stage_localization_overview_v1.{ext}';assert not p.exists();fig.savefig(p,dpi=170)
    print(json.dumps(dict(resources={k:result[k] for k in ('elapsed_seconds','field_calls','process_tree_peak_MiB','allocator_peak_MiB','trace_array_MiB')},
        late_ratios=[dict(kind=r['kind'],ratios=r['final_over_tau026_endpoint_estimate'],midpoint=r['strict_tau05_comparison']) for r in rows],clamp=pooled_clamp),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
