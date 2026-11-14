"""Readable standalone CPU plot of immutable E377 reports."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e377_saved_point_failures_v1 as a
SOURCE='assets/plot_e377_saved_attribution_v2.py'


def worker():
    start=time.monotonic();plan=a.load('plot_plan_v2.json')
    a.c.require(os.getppid()==plan['owner_pid'],'Original plot owner')
    for row in plan['inputs']+[plan['source']]:a.c.verify(row)
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import psutil
    rows=a.load('fixed28_finite_response_attribution_v1.json')['remaining_six']
    friendly={'component_mse/face_reconstruction/full/mouth_jaw':'Mouth reconstruction: full',
        'component_mse/face_reconstruction/interior/mouth_jaw':'Mouth reconstruction: interior',
        'component_mse/gesture_jerk/interior/left_fingers':'Left finger jerk: interior',
        'component_mse/gesture_pose/full/right_fingers':'Right finger pose: full',
        'component_mse/gesture_pose/interior/left_fingers':'Left finger pose: interior',
        'component_mse/gesture_pose/interior/right_fingers':'Right finger pose: interior'}
    rows=sorted(rows,key=lambda r:r['actual_native_excess']/r['original_native_cap'],reverse=True)
    fig,ax=plt.subplots(1,3,figsize=(16,5.6),layout='constrained',gridspec_kw={'width_ratios':[1.1,1.4,1]})
    ax[0].barh([0,1],[20,0],color='#2f855a',label='Repaired')
    ax[0].barh([0,1],[0,126],color='#64748b',label='Still passed')
    ax[0].barh([0,1],[6,21],left=[20,126],color='#c53030',label='Failed')
    ax[0].set_yticks([0,1],['Previously failed\n(26)','Previously passed\n(147)'],fontsize=9)
    for y,left,n in [(0,0,20),(0,20,6),(1,0,126),(1,126,21)]:ax[0].text(left+n/2,y,str(n),ha='center',va='center',color='white',fontsize=10,fontweight='bold')
    ax[0].set_xlim(0,150);ax[0].set_title('Actual changes\n147 passed → 146 passed',fontsize=11);ax[0].set_xlabel('Metric predicates');ax[0].legend(fontsize=8,loc='lower right')
    values=[100*r['actual_native_excess']/r['original_native_cap'] for r in rows]
    ax[1].barh(range(6),values,color='#c53030');ax[1].set_yticks(range(6),[friendly[r['metric']] for r in rows],fontsize=8);ax[1].invert_yaxis()
    for y,v in enumerate(values):ax[1].text(v+.03,y,f'{v:.3f}%',va='center',fontsize=8)
    ax[1].set_xlim(0,max(values)*1.28);ax[1].set_title('Six old failures improved,\nbut still exceed strict caps',fontsize=11);ax[1].set_xlabel('Actual excess / original cap (%)')
    labels=['Amplitude','Peak aliases\n(one physical event)','Temporal components','Face minimum'];counts=[13,4,3,1]
    ax[2].barh(range(4),counts,color=['#b7791f','#6b46c1','#2b6cb0','#c53030']);ax[2].set_yticks(range(4),labels,fontsize=9);ax[2].invert_yaxis()
    for y,v in enumerate(counts):ax[2].text(v+.15,y,str(v),va='center',fontsize=9)
    ax[2].set_xlim(0,15);ax[2].set_title('21 new failures\nAll outside gradient constraints',fontsize=11);ax[2].set_xlabel('Metric predicates')
    for axis in ax:axis.spines[['right','top']].set_visible(False)
    fig.suptitle('E377 | CPU attribution of saved real outputs | no new model point',fontsize=13)
    fig.savefig(a.OUT/'saved_failure_attribution_v2.png',dpi=160,bbox_inches='tight');plt.close(fig)
    a.c.require(time.monotonic()-start<12 and psutil.Process().memory_info().rss<1<<30
        and not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'CPU plot only12sec/1GiB/no Torch')
    a.save('plot_render_v2.json',dict(status='PASS_E377_READABLE_SAVED_DATA_PLOT_RENDERED',plot_binding=a.c.snapshot(a.NS+'/saved_failure_attribution_v2.png')['binding'],
        source_binding=plan['source']['binding'],inputs=[r['binding'] for r in plan['inputs']],CPU_seconds=time.monotonic()-start,new_GPU_calls=0,new_model_calls=0))


def run():
    a.c.framework_free();a.c.require(not (a.OUT/'plot_plan_v2.json').exists(),'Distinct rendering, no numeric analysis retry')
    a.save('plot_plan_v2.json',dict(owner_pid=os.getpid(),source=a.c.snapshot(SOURCE),inputs=[a.c.snapshot(a.NS+'/'+f) for f in
        ('fixed28_finite_response_attribution_v1.json','new_failure_physical_locations_v1.json','protection_gap_and_actual_outcomes_v1.json')]))
    unused,jobs,closer,support=a.c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def guard():
        a.c.require(time.monotonic()-began<15,'Owned CPU renderer15sec')
        if job is not None:a.c.require(len(job.members())<=1 and sum(r['rss_bytes'] for r in job.members().values())<1<<30,'One CPU renderer/1GiB')
    try:
        try:job=jobs.create_owned_job(check=guard)
        except BaseException as exc:construction=exc;raise
        with (a.OUT/'plot_stdout_v2.txt').open('xb') as out,(a.OUT/'plot_stderr_v2.txt').open('xb') as err:
            proc=subprocess.Popen([a.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,stdout=out,stderr=err,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:guard();time.sleep(.1)
        a.c.require(proc.returncode==0 and a.load('plot_render_v2.json')['status']=='PASS_E377_READABLE_SAVED_DATA_PLOT_RENDERED','Saved report plot render complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
    a.c.require(not errors and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original renderer Job/handle closed: '+str(errors))
    print(json.dumps(dict(status='PASS_E377_CPU_PLOT_AND_RESOURCE_CLOSURE',binding=a.save('plot_outcome_v2.json',dict(status='PASS_E377_CPU_PLOT_AND_RESOURCE_CLOSURE',owned_cleanup=cleanup,errors=errors,parent_seconds=time.monotonic()-began,new_GPU_calls=0)))),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--run']:run()
    elif sys.argv[1:]==['--worker']:worker()
