"""Apply the existing temporal projection only to new C/E32-to64 increments.

Read saved candidate/reference committed arrays only. No targets, stages,
features, checkpoints, physics recomputation, model or optimizer are loaded.
"""
import ast
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
RUN=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT=ROOT/'logs/c010_CE64_saved_increment_CPU_20261027'


def read(path):return json.loads(Path(path).read_text('utf8'))


def main():
    require(not OUT.exists(),'Exclusive new saved increment analysis');start=time.monotonic()
    p=read(RUN/'enabled_protocol_v1.json');w=read(RUN/'actual_run/generation_result_v1.json')
    require(w['failure'] is None and w['absolute_steps']==dict(C=64,E=64),'Completed native64 captures')
    source=ROOT/'assets/analyze_c010_E32_saved_transfer_v1.py'
    bindings=[file_binding(Path(__file__)),file_binding(source),file_binding(RUN/'enabled_protocol_v1.json'),
        file_binding(RUN/'actual_run/generation_result_v1.json')]
    for family in ('C','E'):
        for cases in (p[family+'32_cases'],w['branches'][family]['quality_cases']):
            require(len(cases)==16,'All fixed16 cases')
            bindings.extend(row['arrays_binding'] for row in cases)
    for b in bindings:require(file_binding(b['path'])==b,'Freeze exact saved source bytes')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'plan_v1.json',dict(status='NEW32_TO64_INCREMENT_ONLY_REUSE_OLD_PROJECTION',bindings=bindings,
        segments=[[0,30],[30,40],[40,50],[50,60]],families=['C','E'],cases_per_family=16,
        CPU_seconds=15,RSS_bytes=128<<20,new_models=0,new_AD=0,new_updates=0,new_labels=0,
        no_FFT=True,no_new_physics=True,no_stage_or_target_reads=True))
    import numpy as np
    import psutil
    node=next(n for n in ast.walk(ast.parse(source.read_text('utf8'))) if isinstance(n,ast.FunctionDef) and n.name=='projection')
    namespace=dict(np=np,require=require)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),namespace)
    projection=namespace['projection'];arm=p['arm_coordinates'];segments=[[0,30],[30,40],[40,50],[50,60]]
    def check():require(time.monotonic()-start<15 and psutil.Process().memory_info().rss<128<<20,'CPU15s/128MiB bound')
    def stats(xs):
        require(all(x is not None for x in xs),'Nonzero observed increment energy')
        return dict(minimum=float(min(xs)),median=float(np.median(xs)),maximum=float(max(xs)),count=len(xs))
    families={}
    for family in ('C','E'):
        cases=[]
        for old,new,declared in zip(p[family+'32_cases'],w['branches'][family]['quality_cases'],p['cases']):
            check();require(old['identity']==new['identity']==declared['identity'],'Matched old/new conditions and noise identity')
            with np.load(old['arrays_binding']['path'],allow_pickle=False) as z:
                before=z['candidate_committed'][0].copy();ref32=z['reference_committed'][0].copy()
            with np.load(new['arrays_binding']['path'],allow_pickle=False) as z:
                after=z['candidate_committed'][0].copy();ref64=z['reference_committed'][0].copy()
            require(before.shape==after.shape==ref32.shape==ref64.shape==(60,192)
                and ref32.dtype==ref64.dtype and ref32.tobytes()==ref64.tobytes(),'Exact common saved E9 reference')
            protected=[i for i in range(192) if i not in arm]
            require(before[:,protected].tobytes()==after[:,protected].tobytes(),'New increment confined to original arm coordinates')
            delta=after[:,arm].astype(np.float64)-before[:,arm].astype(np.float64)
            previous=before[:,arm].astype(np.float64)-ref32[:,arm].astype(np.float64)
            total64=after[:,arm].astype(np.float64)-ref64[:,arm].astype(np.float64)
            norm=float(np.linalg.norm(delta));oldnorm=float(np.linalg.norm(previous))
            cosine=None if norm*oldnorm==0 else float(np.sum(delta*previous))/(norm*oldnorm)
            cases.append(dict(identity=new['identity'],increment_projection=projection(delta),
                segment_increment_projection=[dict(frames=[a,b],**projection(delta[a:b])) for a,b in segments],
                total64_projection=projection(total64),increment_norm_over_previous=None if oldnorm==0 else norm/oldnorm,
                increment_previous_cosine=cosine))
        families[family]=dict(cases=cases,
            increment_full_constant_fraction=stats([r['increment_projection']['constant_fraction'] for r in cases]),
            increment_segment_constant_fraction=stats([s['constant_fraction'] for r in cases for s in r['segment_increment_projection']]),
            total64_full_constant_fraction=stats([r['total64_projection']['constant_fraction'] for r in cases]),
            increment_previous_cosine=stats([r['increment_previous_cosine'] for r in cases]),
            increment_norm_over_previous=stats([r['increment_norm_over_previous'] for r in cases]))
    for b in bindings:require(file_binding(b['path'])==b,'All original saved trajectories preserved')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model, optimizer or checkpoint reader')
    check()
    bounded_json(OUT/'result_v1.json',dict(status='NEW_CE32_TO64_SAVED_INCREMENT_PROJECTION_COMPLETE_NOT_CAUSAL_REPAIR',
        families=families,coordinates='normalized24_arm_axis_angle',old_projection_body_unchanged=True,
        segments_are_correlated_within16_cases=True,no_new_quality_gate=True,no_freeze_DC_or_gain_proposal=True,
        physical_jerk_geometry_not_recomputed=True,stage_hidden_or_instantaneous_residuals_not_inferred=True,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,automatic_extension=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(OUT/'plan_v1.json')]))
    print(json.dumps({f:{k:v for k,v in r.items() if k!='cases'} for f,r in families.items()},ensure_ascii=False))


if __name__=='__main__':main()
