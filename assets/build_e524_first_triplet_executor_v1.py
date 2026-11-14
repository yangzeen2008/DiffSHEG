"""Reuse the verified full actual E521 GPU forward and restoration block."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/execute_e525_first_cross_clip_triplet_v1.py'


def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new,1)


def build():
    old=(ROOT/'assets/execute_e521_fixed_reserve_candidate_v1.py').read_text('utf8')
    node=next(n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name=='gpu_worker')
    s=ast.get_source_segment(old,node)
    s=once(s,"plan=arm('GPU');began=", "phase=role();require(phase in GPU_POINTS,'Original three actual GPU roles');plan=arm(phase);point=GPU_POINTS[phase];began=")
    s=once(s,"    save('GPU_environment_before_framework_v1.json',verify_worker_environment('GPU'))",
        "    save('GPU_environment_before_framework_v1.json',verify_worker_environment('GPU'))\n    if point=='fixed_E521':require_reference_handoff(plan)")
    s=s.replace("verify_worker_environment('GPU')","verify_worker_environment(phase)")
    s=once(s,"    sys.addaudithook(lambda event,args:require(event!='subprocess.Popen','No child processes in original GPU worker'))", """    forbidden={str((ROOT/x).resolve()).casefold() for x in plan['GPU_forbidden_scoring_and_old_outputs']}
    def input_audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No GPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'GPU cannot open new scoring GT or old generated outputs')
    sys.addaudithook(input_audit)""")
    s=s.replace("time.monotonic()-began<1800","time.monotonic()-began<WORK[phase]")
    s=once(s,"        require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Real point output32MiB')",
        "        deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')\n        require(sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<64<<20,'Whole triplet64MiB output cap')")
    s=s.replace("plan['sources']+plan['protected']+plan['small_inputs']","plan['sources']+plan['protected']")
    s=once(s,"    require(not list(OUT.glob('candidate_output_capture_v1.json'))", "    for binding in plan['GPU_input_bindings']:binding_check(binding,budget)\n    require(not list((OUT/phase).glob('candidate_output_capture_v1.json'))")
    s=s.replace("('checkpoint','config','bank','raw_B1','anchor_raw','prior_anchor_parity')","('checkpoint','config','raw_B1')")
    s=once(s,"    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}",
        "    with np.load(ROOT/plan['generation_inputs_binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}\n    require(set(bank)=={'audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std'},'Strict GT-free generation view')")
    s=once(s,"        archived=z['ordinary_B1'].copy();B1=", "        B1=")
    first=s.index("    with np.load(ROOT/material['anchor_raw']")
    last=s.index('    opt=types.SimpleNamespace',first);s=s[:first]+s[last:]
    s=once(s,"features=case_features(bank,protocol['case'],opt,opt.device)","features=case_features(bank,plan['case'],opt,opt.device)")
    first=s.index('    from assets.fixed_parameter_combination_e466_v1 import stream_anchor_state_hash,parameter_named_digest')
    last=s.index("    calls=dict.fromkeys",first)
    s=s[:first]+"""    from assets.fixed_triplet_state_e524_v1 import construct
    state,construction=construct(point=point,np=np,torch=torch,params_cpu=dict(params),B1=B1,catalog=catalog,
        readiness=readiness,root=ROOT,device=opt.device,budget=budget,require=require,plan=plan,read=read)
    construction_binding=save('fixed_parameter_construction_receipt_v1.json',construction)
"""+s[last:]
    s=once(s,"point_hash=digest(model.state_dict());require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual original B1 at forward entry')",
        "point_hash=digest(model.state_dict());require(point_hash==plan['expected_point_state_hashes'][point],'Exact original data-independent full state before new-case inference');require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'Actual original B1 at forward entry')")
    s=s.replace("seed=protocol['seed']","seed=plan['case']['seed']").replace("seed=protocol['case']['seed']","seed=plan['case']['seed']")
    s=once(s,"            require(len(raw)==13 and set(raw)==set(archived_full) and all(v.shape==archived_full[k].shape and v.dtype==archived_full[k].dtype and np.isfinite(v).all() for k,v in raw.items()),'Full original13 actual candidate arrays before output capture')",
        "            require(len(raw)==13 and raw['fixed_candidate_committed'].shape==(1,60,192) and all(np.isfinite(v).all() for v in raw.values()),'Complete fresh13-array capture, no archived prediction reuse')")
    s=s.replace("(OUT/'finite_point_outputs_v1.npz')","(OUT/phase/'finite_point_outputs_v1.npz')")
    s=s.replace("NS+'/finite_point_outputs_v1.npz'","relative('finite_point_outputs_v1.npz')")
    line="    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Every original consumed map identity unchanged')"
    s=once(s,line,"    if point=='fixed_E521':\n"+line[4:])
    # Indent the complete conditional map-identity loop.
    s=once(s,"    if point=='fixed_E521':\nfor row", "    if point=='fixed_E521':\n        for row")
    s=s.replace("candidate_binding=plan['correction_coefficient_binding']","candidate_binding=plan['point_definition_bindings'][point]")
    s=s.replace('original_anchor_hash=anchor_hash,','')
    s=s.replace('new_parameter_points=1,','existing_parameter_state_reconstructions=1,new_unique_parameter_definitions=0,')
    s=s.replace("verified_archived_anchor_reused=True,fresh_anchor_forward=False,prior_anchor_parity_binding=protocol['prior_anchor_parity_binding'],",
        'verified_archived_prediction_reused=False,fresh_case_forward=True,point=point,case_id=plan[\'case\'][\'case_id\'],')
    prelude="""# coding: utf-8
\"\"\"One future fresh three-method cross-clip case, no training or refit.\"\"\"
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.triplet_runtime_e524_v1 import *
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify

"""
    ending="""

if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Explicit prepared first-case entry only')
"""
    value=prelude+s+ending;compile(value,TARGET,'exec');return value


def main():
    value=build()
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(value)
    print('Generated full real first-triplet executor, not executed')


if __name__=='__main__':main()
