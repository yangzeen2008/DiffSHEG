"""New endpoint identity + unchanged physical comparison math, not a scorer."""
from utils.c010_es_owned_process import require
from utils.c010_es_control_evaluation import _metric,_costs,_core


def check_identity(row,*,origin):
    require(origin in ('synthetic_fixture','prospective_quality') and row['origin']==origin and row['schema']=='c010_W544_quality_row_v1','Dedicated W544 producer identity')
    require(type(row['endpoint_absolute_step']) is int and row['endpoint_absolute_step']==544
        and type(row['updates_since_resume']) is int and row['updates_since_resume']==512 and type(row['restored_absolute_step']) is int and row['restored_absolute_step']==32
        and 'endpoint_update' not in row and row['protected_values_equal'] is True,'Never label W544 as old32')


def evaluate(rows,development,W32,C32,*,origin):
    clips=[x['clip'] for x in development];seeds={x['clip']:x['noise_seeds'] for x in development}
    ordered=[(clip,seed) for clip in clips for seed in seeds[clip]]
    require(len(rows)==16 and [(x['clip'],x['seed']) for x in rows]==ordered and len(set(ordered))==16,'Exact original16 order and support')
    own={};incremental={};oldbase={}
    for row in rows:
        check_identity(row,origin=origin);key=row['clip'],row['seed'];a,b=W32[key],C32[key]
        for name in ('baseline','candidate'):_metric(row[name],name)
        require(row['baseline']==a['baseline']==b['baseline'],'Same exact E9 reference metrics')
        for k in ('target_sha256','conditions_sha256','noise_sha256'):
            require(row['candidate'][k]==row['baseline'][k]==a['candidate'][k]==b['candidate'][k],'Same paired target/conditions/noise')
        require(all(row['candidate']['self_motion'][k]['target_energy']==a['candidate']['self_motion'][k]['target_energy']==b['candidate']['self_motion'][k]['target_energy'] for k in row['candidate']['self_motion']),'No changed target energies')
        own[key]=row;incremental[key]=dict(baseline=a['candidate'],candidate=row['candidate'],protected_values_equal=True);oldbase[key]=dict(baseline=b['candidate'],candidate=row['candidate'],protected_values_equal=True)
    costs,diff=_costs(own,'baseline','candidate');core=_core(own,clips,seeds)
    numerical='REGRESSION_STOP' if costs else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(x['passed'] for x in core) else 'NO_MEANINGFUL_JOINT_GAIN_STOP'
    ic,idiff=_costs(incremental,'baseline','candidate');ix=_core(incremental,clips,seeds);dominates=not ic and all(x['no_worse'] for x in ix) and any(x['delta']<0 for x in ix)
    cc,cdiff=_costs(oldbase,'baseline','candidate');cx=_core(oldbase,clips,seeds)
    return dict(schema='c010_W544_quality_comparison_v1',origin=origin,status='SYNTHETIC_NO_QUALITY_ADMISSION' if origin=='synthetic_fixture' else 'NUMERICAL_COMPARISON_NOT_OWNED_SCORER_ADMISSION',
        endpoint_absolute_step=544,updates_since_resume=512,numerical_gate=numerical,core=core,regressions=costs,all_cost_differences=diff,
        versus_W32=dict(dominates=dominates,regressions=ic,core=ix,all_cost_differences=idiff),versus_C32_descriptive_only=dict(regressions=cc,core=cx,all_cost_differences=cdiff),
        quality_eligible=False,default_promotion=False,independent_confirmation=False,naturalness='NOT_MEASURED',queued_actions=[])
