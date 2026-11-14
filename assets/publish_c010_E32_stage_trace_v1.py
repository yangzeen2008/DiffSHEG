"""Publish the completed single-case trace; no model, GT or new inference."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'logs/c010_E32_stage_trace_20261026';root=out/'actual_run'
    read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
    p=read(out/'enabled_protocol_v1.json');d=read(root/'stage_analysis_v1.json');v=read(out/'scalar_readback_and_all50_v1.json')
    equal=0
    with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as old,np.load(root/'capture/capture_arrays_v1.npz',allow_pickle=False) as new:
        require(set(old.files)==set(new.files) and len(old.files)==34,'Complete archive support')
        for name in old.files:
            a,b=old[name],new[name]
            require(a.shape==b.shape and a.dtype==b.dtype and a.tobytes(order='C')==b.tobytes(order='C'),'Bytewise array replay: '+name)
            equal+=1
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,constrained_layout=True)
    for ax,w in zip(axes.flat,v['windows']):
        curve=w['all50_cumulative'];x=[1.]+[r['tau'] for r in curve]
        for key,label,color,style in [('direct_AC_RMS','D: direct residual integral','#2878b5','-'),
            ('response_AC_RMS','B: parent-field response','#e69526','--'),('sum_AC_RMS','D+B: on-path sum','#2d945e','-')]:
            ax.plot(x,[0.]+[r[key] for r in curve],label=label,color=color,linestyle=style,linewidth=1.8)
        ax.set_title('Window '+str(w['window'])+(' (cold)' if w['window']==0 else ' (own history)'))
        ax.invert_xaxis();ax.grid(alpha=.2);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        ax.set_xlabel('Solver tau (1 = noise, 0 = final)');ax.set_ylabel('AC RMS, normalized coordinates')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('One fixed E32 case: temporal variation in accumulated RK4 terms',fontsize=12)
    fig.text(.5,-.025,'Four dependent windows of Wayne seed1234. D and B are path terms, not alternative motions or physical jerk.',ha='center',fontsize=9)
    for suffix in ['png','pdf']:
        path=out/('accumulated_AC_v1.'+suffix);require(not path.exists(),'Exclusive figure')
        fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)
    require('torch' not in sys.modules,'No Torch publisher')
    rows=[]
    for a,b in zip(d['windows'],v['windows']):
        rows.append(dict(window=a['window'],instant_constant_fraction=b['weighted_instant_residual_constant_fraction'],
            direct_integral_constant_fraction=a['direct_integral']['constant_fraction'],
            final_constant_fraction=a['actual_final_delta']['constant_fraction'],
            temporal_coherence=b['integrated_direct_AC_over_weighted_instant_AC'],
            final_AC_over_direct=b['final_AC_over_direct_integral_AC'],
            cumulative_AC_opposing_steps=b['cumulative_AC_opposing_steps'],
            history_RMS=b['initial_history_RMS'],initial_base_difference_RMS=b['initial_parent_field_difference_RMS']))
    cpu_history=dict(source='command-observed post-exit CPU reader attempts',
        attempts=[dict(attempt=1,status='KEYERROR_PATH_AT_GENERIC_BINDING_CHECK_BEFORE_ARRAYS'),
                  dict(attempt=2,status='KEYERROR_PATH_AT_GENERIC_CAPTURE_OPEN_BEFORE_ARRAYS'),
                  dict(attempt=3,status=v['status'])],
        correction='Generic capture binding contains bytes and sha256 only; use fixed in-run capture path and verify both fields.',
        GPU_or_inference_retries=0,new_parent_calls=0,new_updates=0)
    bounded_json(out/'CPU_reader_correction_v1.json',cpu_history)
    status=dict(status='ACTUAL_ONE_CASE_E32_STAGE_TRACE_REPLAY_AND_READBACK_COMPLETE',identity=p['case']['identity'],
        actual_parent_fields=1600,reference_fields=800,candidate_fields=800,synthetic_parent_fields_in_new_CPU_check=8,
        AD=0,updates=0,target_payload_reads=0,original_capture_arrays_bytewise_equal=equal,
        RK4_FP32_replay_max_error=d['maximum_FP32_RK4_replay_absolute_error'],scalar_checks=v['checks'],
        scalar_max_error=v['maximum_absolute_difference'],resources_closed=read(root/'lifecycle_v1.json')['resources_closed'],
        windows=rows,scope='One predeclared already exposed case and its four dependent windows, no generalization or quality rescore.',
        interpretation=['Instantaneous residual already favors constant offsets.',
          'Direct RK4 time integration retains96-97percent of the weighted instantaneous AC norm scale.',
          'Along this path the parent state/history response opposes the direct AC integral and strengthens offset dominance from the first step.',
          'At conditional-window first fields, equal current states and different own prefixes already yield different parent fields; later feedback is not history-only.',
          'These normalized-coordinate path terms are endogenous, not counterfactual motions, physical jerk attribution, or a unique training/target/FM cause.'],
        next_step='No automatic model replay, intervention or training queued. Preserve this trace for further bounded saved-data analysis.',
        automatic_retry=False,automatic_extension=False,default_changed=False,queued_actions=[],
        bindings=[file_binding(out/n) for n in ['disabled_protocol_v1.json','CPU_new_observation_v1.json','scalar_readback_and_all50_v1.json','CPU_reader_correction_v1.json','accumulated_AC_v1.png','accumulated_AC_v1.pdf']]
                 +[file_binding(root/n) for n in ['completion_v1.json','generation_result_v1.json','stage_analysis_v1.json','lifecycle_v1.json']]
                 +[file_binding(ROOT/n) for n in ['assets/run_c010_E32_stage_trace_v1.py','utils/c010_E32_stage_observer_v1.py','assets/readback_c010_E32_stage_trace_v1.py','assets/publish_c010_E32_stage_trace_v1.py']])
    bounded_json(out/'final_handoff_v1.json',status)
    print(json.dumps({k:status[k] for k in ['status','original_capture_arrays_bytewise_equal','scalar_checks','resources_closed','windows']},ensure_ascii=False))


if __name__=='__main__':main()
