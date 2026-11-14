"""Additive four-cell runner from the previously exercised real E251 owner."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    old=ROOT/'assets/probe_e251_self_history_quality_v1.py';text=old.read_text('utf8')
    text=text.replace('assets/probe_e251_self_history_quality_v1.py','assets/probe_e253_cross_history_v1.py').replace('logs/e251_self_history_quality_20261013','logs/e253_cross_history_20261013')
    text=text.replace("PREVIOUS='logs/e250_cold_sampling_cost_20261013/final_receipt_v1.json'","PREVIOUS='logs/e252_solomon_drift_20261013/final_receipt_v1.json'")
    text=text.replace("PREVIOUS_SHA='6e72c77649733097eef01a2af55537d87d6b68ddc4c9d6237c8bfc5b4345ad07'","PREVIOUS_SHA='fcd19caae1bb908f2f1cb6858a40be619808b106c7febb882e88a97f53ecc1b2'")
    text=text.replace("'assets/score_e251_self_history_v1.py'","'assets/score_e253_cross_history_v1.py'")
    text=function(text,'prepare','''def prepare():
    framework_free();require(not OUT.exists(),'Fresh once-only cross-history namespace')
    old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned CPU localization predecessor')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['status']=='COMPLETE_CPU_DRIFT_AND_ORIGINAL_BVH_PREVIEW_ARCHIVE','Complete E252 evidence')
    baseline=json.loads((ROOT/'logs/e252_solomon_drift_20261013/preservation_v1.json').read_bytes())
    rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-solomon-drift-preview.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        r=snapshot(b['path']);require(r['binding']==b,'Original preceding localization artifact');rows[b['path']]=r
    for r in rows.values():verify(r)
    previous='logs/e251_self_history_quality_20261013'
    oldp=json.loads((ROOT/previous/'protocol_v1.json').read_bytes());olda=json.loads((ROOT/previous/'actual_outcome_v1.json').read_bytes())
    design=json.loads((ROOT/'logs/e252_solomon_drift_20261013/next_cross_history_design_v1.json').read_bytes())
    require(design['window_index']==7 and design['seed']==144130 and design['expected_field_calls']==600 and not design['execution_ready'],'Original exploratory selection')
    materials=oldp['materials']
    for r in materials:verify(dict(binding=r['binding'],identity=r['identity']))
    sources={r['binding']['path']:r for r in oldp['sources']}
    for path in HELPERS+('assets/prepare_e253_cross_history_v1.py',):sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20 and all(r['binding']['bytes']<=1<<20 for r in sources),'Original source caps')
    for r in sources:verify(r);compile((ROOT/r['binding']['path']).read_bytes(),str(ROOT/r['binding']['path']),'exec',dont_inherit=True)
    inputs={str(s):snapshot(previous+f'/generated_{s}_144123.npy') for s in (50,25)}
    rng=[next(i for i in r['window_intervals'] if i['window_index']==7)['input_rng_sha256'] for r in olda['results'] if r['seed']==144123]
    require(len(rng)==2 and rng[0]==rng[1],'Previous matching actual window random stream')
    cases=[dict(steps=50,seed=144130,history_steps=50),dict(steps=25,seed=144130,history_steps=25),dict(steps=25,seed=144130,history_steps=50),dict(steps=50,seed=144130,history_steps=25)]
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    protocol=dict(schema='E253_SAVED_HISTORY_2X2_DEVELOPMENT_PROBE_V1',sources=sources,materials=materials,history_inputs=inputs,previous=old['binding'],selection_binding=snapshot('logs/e252_solomon_drift_20261013/next_cross_history_design_v1.json')['binding'],
        cases=cases,expected_calls=[200,100,100,200],total_field_calls=600,seed=144130,window_index=7,batch_size=4,shape=[4,34,192],history_slice=[0,20],commit_slice=[20,30],physical_GT_slice=[90,100],
        clips=oldp['clips'],selected_clip_index=2,selection_reason='outcome-informed exploratory maximum mouth SSE excess from Solomon seed144123',reference_rng_sha256=rng[0],
        fresh_process_each=True,warmup_calls=0,gt_prefix=False,postprocessing=False,diagonal_bitwise_required=True,offdiagonal_launch_requires_both_diagonals=True,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',
        owner_seconds=180,worker_seconds=60,watchdog_seconds=75,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,
        training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,quality='PENDING_EXPLORATORY_LOCAL_DESCRIPTIVE_SCORE',independent_review=False,full_gradient_scientific_completions='0/2',formal_margin='NOT_SET',training_admission='NO_GO',
        CPU_wall_seconds=30,CPU_host_rss_bytes=2<<30,condition_window_and_seed_fixed=True,timing_scope='one synchronized cold sampler per fresh worker including real observer; not an unbiased efficiency benchmark',
        interpretation_contract='2x2 local intervention at one selected window: compare output under fixed history or fixed solver; interaction retained; no full-chain or population causal claim')
    print(json.dumps(dict(status='PREPARED_BOUNDED_REAL_CROSS_HISTORY',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows),field_call_cap=600)))''')
    text=function(text,'check_sources','''def check_sources(protocol):
    for r in protocol['sources']:verify(r)
    require(protocol['cases']==[dict(steps=50,seed=144130,history_steps=50),dict(steps=25,seed=144130,history_steps=25),dict(steps=25,seed=144130,history_steps=50),dict(steps=50,seed=144130,history_steps=25)] and protocol['expected_calls']==[200,100,100,200] and protocol['total_field_calls']==600 and protocol['window_index']==7,'Exact frozen cross-history specification')''')
    text=text.replace('wall_seconds=900','wall_seconds=180').replace("240*case_start['frequency_hz']","60*case_start['frequency_hz']").replace("270*now['frequency_hz']","75*now['frequency_hz']").replace('<=32<<20','<=8<<20')
    text=text.replace("steps,seed=case['steps'],case['seed'];label=str(steps)+'_'+str(seed)","steps,seed,history=case['steps'],case['seed'],case['history_steps'];label=str(steps)+'_'+str(history)\n            if steps!=history:require(len(results)>=2 and all(r['diagonal_bitwise_verified'] for r in results[:2]),'Both original diagonals before any cross-history generation')")
    text=text.replace("'--worker',str(steps),str(seed)]","'--worker',str(steps),str(seed),str(history)]").replace('nonce=nonce,steps=steps,seed=seed,command=command','nonce=nonce,steps=steps,seed=seed,history_steps=history,command=command')
    text=text.replace("result['status']=='PASS_COMPLETE_SELF_HISTORY_CHAIN' and result['actual_field_calls']==4*steps*16 and result['steps']==steps and result['seed']==seed and result['completed_windows']==16","result['status']=='PASS_CROSS_HISTORY_CELL' and result['actual_field_calls']==4*steps and result['steps']==steps and result['seed']==seed and result['history_steps']==history")
    text=text.replace('PASS_COMPLETE_SELF_HISTORY_GENERATION','PASS_CROSS_HISTORY_GENERATION').replace('FAIL_COMPLETE_SELF_HISTORY_GENERATION','FAIL_CROSS_HISTORY_GENERATION')
    start=text.index("    if status.startswith('PASS'):\n        summary['paired_50_over_25_ratios']")
    end=text.index('    print(json.dumps',start)
    text=text[:start]+"    if status.startswith('PASS'):require(summary['field_calls']==600,'Exact complete four-cell actual NFE')\n"+text[end:]
    oldworker=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    lines=text.splitlines();prefix='\n'.join(lines[oldworker.lineno-1:oldworker.end_lineno]);prefix=prefix[:prefix.index('    calls=0')]
    prefix=prefix.replace('def worker(steps,seed):','def worker(steps,seed,history):').replace("seed in (144123,244123),'Exact worker case');label=str(steps)+'_'+str(seed)","seed==144130 and history in (50,25),'Exact worker case');label=str(steps)+'_'+str(history)")
    prefix=prefix.replace("    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)","    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)\n    for row in p['history_inputs'].values():verify(row,budget)",1)
    body=prefix+'''    wi=p['window_index'];prefix=np.load(ROOT/p['history_inputs'][str(history)]['binding']['path'],allow_pickle=False)[:,wi,:20].copy()
    require(prefix.shape==(4,20,192) and prefix.dtype==np.float32 and np.isfinite(prefix).all(),'Original saved generated history')
    context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
    context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True;condition=dict(gt=context,outpainting_mask=mask)
    mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device)
    speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
    require(torch.equal(speaker,torch.arange(4,device=opt.device)),'Same four bank speakers')
    kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
    calls=0
    def observed(module,args):
        nonlocal calls
        budget();require(calls<4*steps and not module.training and not torch.is_grad_enabled(),'Exact real readonly single-window field cap');calls+=1
    hook=model.register_forward_pre_hook(observed)
    import random
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    rng_sha=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest();require(rng_sha==p['reference_rng_sha256'],'Actual identical previous window RNG')
    torch.cuda.synchronize();start=clock.sample();qpc.require_domain(request['descriptor'],start)
    with torch.no_grad():output=diffusion.sample_with_inpaint(model,(4,34,192),model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=opt.device)
    torch.cuda.synchronize();end=clock.sample();qpc.require_domain(request['descriptor'],end);hook.remove()
    require(calls==4*steps and output.shape==(4,34,192) and output.dtype==torch.float32 and bool(torch.isfinite(output).all()),'Exact single finite window and NFE')
    generated=output.detach().cpu().numpy().copy();require(np.array_equal(generated[:,:20],prefix),'Hard original history retention')
    np.save(OUT/f'generated_{label}.npy',generated,allow_pickle=False)
    reference=np.load(ROOT/p['history_inputs'][str(steps)]['binding']['path'],allow_pickle=False)[:,wi]
    bitwise=np.array_equal(generated,reference)
    observation=dict(steps=steps,history_steps=history,seed=seed,actual_field_calls=calls,input_rng_sha256=rng_sha,original_diagonal_array_equal=bool(bitwise),reference_max_abs_difference=float(np.max(np.abs(generated-reference))),output_binding=snapshot(NS+f'/generated_{label}.npy')['binding'])
    save(f'cell_observation_{label}.json',observation)
    if steps==history:require(bitwise,'Exact saved E251 diagonal replay before scientific interpretation')
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER,'Full unchanged parameter/buffer SHA')
    require(all(not v.requires_grad and v.grad is None for v in model.parameters()),'No gradients or updates')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    for row in p['history_inputs'].values():verify(row,budget)
    require(start['tick']<end['tick']<request['case_deadline_tick'],'Original bounded sampling interval')
    result=dict(status='PASS_CROSS_HISTORY_CELL',steps=steps,history_steps=history,seed=seed,window_index=wi,actual_field_calls=calls,pid=os.getpid(),native_birth_100ns=native_birth()[0],
        start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],input_rng_sha256=rng_sha,history_prefix_sha256=hashlib.sha256(prefix.tobytes()).hexdigest(),diagonal_bitwise_verified=bool(bitwise) if steps==history else None,
        model_hash_before=before,model_hash_after=after,output_binding=observation['output_binding'],output_shape=list(generated.shape),output_dtype=str(generated.dtype),finite_output=True,source_modules_executed=executed,
        whole_worker_cuda_peaks=dict(cuda_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_reserved_bytes=torch.cuda.max_memory_reserved()),field_call_observer='actual real model forward_pre_hook',optimizer_updates=0,parameter_gradients_present=False,training_authorized=False,quality='NOT_EVALUATED',scientific_completion=False,
        physical_gpu_uuid=UUID,physical_gpu_name=GPU_NAME,software=dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version()),timing_scope=p['timing_scope'])
    del output,model,diffusion,mel,hubert,kwargs,condition,arrays,prefix,context,mask;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{label}_result.json',result);print(json.dumps(dict(status=result['status'],steps=steps,history_steps=history,field_calls=calls)));return 0'''
    text=function(text,'worker',body)
    text=text.replace("elif len(args)==3 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2])))","elif len(args)==4 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2]),int(args[3])))").replace('field_calls=9600','field_calls=600')
    head='"""Real four-cell saved-history 2x2 probe, zero updates.\nFresh processes; actual NFE cap 600; owner180/worker60/watchdog75/cleanup2 seconds.\nBoth bitwise diagonal replays precede off-diagonal cells. No training or default change.\n"""'
    node=ast.parse(text).body[0];lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[head+'\n'];text=''.join(lines)
    target=ROOT/'assets/probe_e253_cross_history_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created real four-cell bounded runner; frozen E251 source unchanged')
if __name__=='__main__':main()
