"""Additive modality-prefix factorial probe from the exercised real E253 owner."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    text=(ROOT/'assets/probe_e253_cross_history_v1.py').read_text('utf8')
    text=text.replace('assets/probe_e253_cross_history_v1.py','assets/probe_e254_modality_history_v1.py').replace("NS='logs/e253_cross_history_20261013'","NS='logs/e254_modality_history_20261013'")
    text=text.replace("PREVIOUS='logs/e252_solomon_drift_20261013/final_receipt_v1.json'","PREVIOUS='logs/e253_cross_history_20261013/final_receipt_v1.json'").replace("PREVIOUS_SHA='fcd19caae1bb908f2f1cb6858a40be619808b106c7febb882e88a97f53ecc1b2'","PREVIOUS_SHA='3ec25526f80d282bef22f350f8959555bbbdadc1d4a0a784a470d362744b4c5a'")
    text=text.replace('assets/score_e253_cross_history_v1.py','assets/score_e254_modality_history_v1.py')
    text=function(text,'prepare','''def prepare():
    framework_free();require(not OUT.exists(),'Fresh once-only modality-history namespace')
    old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned complete E253 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_CROSS_HISTORY_GENERATION' and final['actual_field_calls']==600,'Original successful local intervention')
    baseline=json.loads((ROOT/'logs/e253_cross_history_20261013/preservation_v1.json').read_bytes())
    rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-local-cross-history.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Original preceding experiment artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/'logs/e253_cross_history_20261013/protocol_v1.json').read_bytes())
    design_path='logs/e253_cross_history_20261013/next_modality_history_design_v1.json';design=json.loads((ROOT/design_path).read_bytes())
    require(design['window_index']==7 and design['seed']==144130 and design['expected_field_calls']==400 and design['solver_steps']==25 and not design['execution_ready'],'Original proposed modality split')
    materials=oldp['materials'];inputs=oldp['history_inputs']
    for row in materials+list(inputs.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    corners={str(s):snapshot(design['corner_reference']['all'+str(s)]) for s in (50,25)}
    sources={r['binding']['path']:r for r in oldp['sources']}
    for path in HELPERS+('assets/prepare_e254_modality_history_v1.py','assets/analyze_e252_solomon_drift_v1.py'):sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20 and all(r['binding']['bytes']<=1<<20 for r in sources),'Original source caps')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    tree=ast.parse((ROOT/'models/transformer.py').read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UniDiffuser');node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_forward_impl')
    calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='encoder_exp']
    require(len(calls)==1 and isinstance(calls[0].args[0],ast.Name) and calls[0].args[0].id=='expression','Actual expression branch input in frozen source')
    cases=[dict(steps=25,seed=144130,pose_history_steps=x,face_history_steps=y) for x,y in ((50,50),(25,25),(50,25),(25,50))]
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    protocol=dict(schema='E254_MODALITY_HISTORY_2X2_LOCAL_PROBE_V1',sources=sources,materials=materials,history_inputs=inputs,corner_inputs=corners,previous=old['binding'],selection_binding=snapshot(design_path)['binding'],cases=cases,
        expected_calls=[100,100,100,100],total_field_calls=400,solver_steps=25,seed=144130,window_index=7,batch_size=4,shape=[4,34,192],history_slice=[0,20],pose_channels=[0,141],face_channels=[141,192],commit_slice=[20,30],physical_GT_slice=[90,100],
        clips=oldp['clips'],selected_clip_index=2,selection_reason=oldp['selection_reason'],reference_rng_sha256=oldp['reference_rng_sha256'],fresh_process_each=True,warmup_calls=0,gt_prefix=False,postprocessing=False,
        corner_bitwise_required=True,mixed_launch_requires_both_corners=True,source_readout=dict(path='models/transformer.py',class_name='UniDiffuser',method='_forward_impl',line_start=node.lineno,line_end=node.end_lineno,expression_branch_receives_expression=True,predicted_expression_conditions_gesture=True),
        expected_face_unknown_output_invariant_to_pose_history=True,face_invariance_scope=[20,34],expectation_role='source consistency check; not a quality or scientific admission margin',
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',owner_seconds=180,worker_seconds=60,watchdog_seconds=75,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,
        CPU_wall_seconds=30,CPU_host_rss_bytes=2<<30,training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,quality='PENDING_LOCAL_MODALITY_HISTORY_SCORE',independent_review=False,full_gradient_scientific_completions='0/2',formal_margin='NOT_SET',training_admission='NO_GO',
        timing_scope=oldp['timing_scope'],interpretation_contract='single selected local window; synthetic mixed histories are response diagnostics, not a deployable inference recipe or whole-chain/generalization result')
    print(json.dumps(dict(status='PREPARED_REAL_MODALITY_HISTORY_2X2',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows),field_call_cap=400)))''')
    text=function(text,'check_sources','''def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    expected=[dict(steps=25,seed=144130,pose_history_steps=x,face_history_steps=y) for x,y in ((50,50),(25,25),(50,25),(25,50))]
    require(protocol['cases']==expected and protocol['expected_calls']==[100]*4 and protocol['total_field_calls']==400 and protocol['window_index']==7 and protocol['pose_channels']==[0,141] and protocol['face_channels']==[141,192],'Exact frozen modality-history factorial')''')
    text=text.replace("steps,seed,history=case['steps'],case['seed'],case['history_steps'];label=str(steps)+'_'+str(history)","steps,seed,pose_history,face_history=case['steps'],case['seed'],case['pose_history_steps'],case['face_history_steps'];label=str(pose_history)+'_'+str(face_history)")
    text=text.replace("if steps!=history:require(len(results)>=2 and all(r['diagonal_bitwise_verified'] for r in results[:2]),'Both original diagonals before any cross-history generation')","if pose_history!=face_history:require(len(results)>=2 and all(r['corner_bitwise_verified'] for r in results[:2]),'Both original full-history corners before mixed generation')")
    text=text.replace("'--worker',str(steps),str(seed),str(history)]","'--worker',str(steps),str(seed),str(pose_history),str(face_history)]")
    text=text.replace('history_steps=history,command=command','pose_history_steps=pose_history,face_history_steps=face_history,command=command')
    text=text.replace("result['history_steps']==history","result['pose_history_steps']==pose_history and result['face_history_steps']==face_history")
    text=text.replace('PASS_CROSS_HISTORY_CELL','PASS_MODALITY_HISTORY_CELL').replace('PASS_CROSS_HISTORY_GENERATION','PASS_MODALITY_HISTORY_GENERATION').replace('FAIL_CROSS_HISTORY_GENERATION','FAIL_MODALITY_HISTORY_GENERATION')
    text=text.replace("summary['field_calls']==600","summary['field_calls']==400")
    text=text.replace('def worker(steps,seed,history):','def worker(steps,seed,pose_history,face_history):')
    text=text.replace("steps in (50,25) and seed==144130 and history in (50,25),'Exact worker case');label=str(steps)+'_'+str(history)","steps==25 and seed==144130 and pose_history in (50,25) and face_history in (50,25),'Exact worker case');label=str(pose_history)+'_'+str(face_history)")
    text=text.replace("    for row in p['history_inputs'].values():verify(row,budget)","    for row in list(p['history_inputs'].values())+list(p['corner_inputs'].values()):verify(row,budget)")
    text=text.replace("wi=p['window_index'];prefix=np.load(ROOT/p['history_inputs'][str(history)]['binding']['path'],allow_pickle=False)[:,wi,:20].copy()","wi=p['window_index'];prefix=np.load(ROOT/p['history_inputs'][str(pose_history)]['binding']['path'],allow_pickle=False)[:,wi,:20].copy()\n    face_source=np.load(ROOT/p['history_inputs'][str(face_history)]['binding']['path'],allow_pickle=False)[:,wi,:20,141:].copy();prefix[:,:,141:]=face_source")
    text=text.replace("reference=np.load(ROOT/p['history_inputs'][str(steps)]['binding']['path'],allow_pickle=False)[:,wi]","reference=np.load(ROOT/p['corner_inputs'][str(pose_history)]['binding']['path'],allow_pickle=False)")
    text=text.replace('history_steps=history,seed=seed','pose_history_steps=pose_history,face_history_steps=face_history,seed=seed')
    text=text.replace('original_diagonal_array_equal=bool(bitwise)','original_corner_array_equal=bool(bitwise) if pose_history==face_history else None')
    text=text.replace("if steps==history:require(bitwise,'Exact saved E251 diagonal replay before scientific interpretation')","if pose_history==face_history:require(bitwise,'Exact saved E253 full-history corner before mixed interpretation')")
    text=text.replace('diagonal_bitwise_verified=bool(bitwise) if steps==history else None','corner_bitwise_verified=bool(bitwise) if pose_history==face_history else None')
    text=text.replace('steps=steps,history_steps=history,field_calls=calls','steps=steps,pose_history_steps=pose_history,face_history_steps=face_history,field_calls=calls')
    text=text.replace("elif len(args)==4 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2]),int(args[3])))","elif len(args)==5 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2]),int(args[3]),int(args[4])))").replace('field_calls=600','field_calls=400')
    text=text.replace("final['runtime_result']=='PASS_MODALITY_HISTORY_GENERATION'","final['runtime_result']=='PASS_CROSS_HISTORY_GENERATION'")
    node=ast.parse(text).body[0];lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['"""Real pose-history x face-history 2x2 probe with fixed RK4/25.\nFour fresh GPU processes; total400 real field calls; zero updates.\nOriginal joint-history corners replay bitwise before mixed histories.\n"""\n'];text=''.join(lines)
    target=ROOT/'assets/probe_e254_modality_history_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created additive modality-history runner; original E253 source preserved')
if __name__=='__main__':main()
