"""Create an additive full-chain runner from the real cold-cost runner."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    source=ROOT/'assets/probe_e250_cold_sampling_cost_v2.py';text=source.read_text('utf8')
    text=text.replace('assets/probe_e250_cold_sampling_cost_v2.py','assets/probe_e251_self_history_quality_v1.py').replace('logs/e250_cold_sampling_cost_20261013','logs/e251_self_history_quality_20261013')
    text=text.replace("PREVIOUS='logs/e248_parent_receipt_native_init_20261013/final_receipt_v1.json'","PREVIOUS='logs/e250_cold_sampling_cost_20261013/final_receipt_v1.json'")
    text=text.replace("PREVIOUS_SHA='50cb92bb5d58e7aab1cd29986df4e891dbaea2a6d2cc36f5d4f5ca248c66c278'","PREVIOUS_SHA='6e72c77649733097eef01a2af55537d87d6b68ddc4c9d6237c8bfc5b4345ad07'")
    text=text.replace(" 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py')", " 'assets/probe_development_sampling_source_cost_v7.py','assets/development_sampling_full_material_v2.py',\n 'assets/score_e251_self_history_v1.py','assets/analyze_official_pair_quality_regions.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py')")
    text=function(text,'prepare', '''def prepare():
    framework_free();require(not OUT.exists(),'Fresh once-only self-history namespace')
    old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned successful cold-cost archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_COLD_SINGLE_WINDOW_COST_PAIR','Actual E9 cold-cost predecessor')
    baseline=json.loads((ROOT/next(b['path'] for b in final['artifact_bindings'] if b['path'].endswith('/preservation_v1.json'))).read_bytes())
    rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-e9-cold-sampling-cost.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        r=snapshot(b['path']);require(r['binding']==b,'Original preceding cold-cost raw');rows[b['path']]=r
    for r in rows.values():verify(r)
    tree=ast.parse((ROOT/'assets/development_sampling_full_material_v2.py').read_bytes())
    fixed_node=next(n.value for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=='_FIXED_ROWS')
    class Constants(ast.NodeTransformer):
        def visit_Name(self,node):
            require(node.id=='EMPTY_SHA256','Only documented empty-file SHA');return ast.copy_location(ast.Constant(value=hashlib.sha256(b'').hexdigest()),node)
    fixed=ast.literal_eval(Constants().visit(fixed_node));materials=[]
    for role,path,size,sha in fixed:
        r=snapshot(path);require(r['binding']['bytes']==size and r['binding']['sha256']==sha,'Same original development material');r['role']=role;materials.append(r)
    sources=[snapshot(path) for path in sorted(set(HELPERS)|{r['binding']['path'] for r in materials if r['binding']['path'].endswith('.py')})]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20 and all(r['binding']['bytes']<=1<<20 for r in sources),'Unchanged source caps')
    for r in sources:compile((ROOT/r['binding']['path']).read_bytes(),str(ROOT/r['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[path] for path in sorted(rows)],previous=old['binding']))
    cases=[dict(steps=50,seed=144123),dict(steps=25,seed=144123),dict(steps=25,seed=244123),dict(steps=50,seed=244123)]
    protocol=dict(schema='E251_SELF_HISTORY_DEVELOPMENT_COMPARISON_V1',sources=sources,materials=materials,previous=old['binding'],cases=cases,
        steps_order=[50,25,25,50],seeds=[144123,244123],expected_calls=[3200,1600,1600,3200],total_field_calls=9600,
        batch_size=4,shape=[4,34,192],windows_per_chain=16,committed_shape=[4,180,192],first_commit=[0,30],later_commit=[20,30],next_history=[10,30],lookahead=[30,34],
        clips=['1_wayne_0_114_114','2_scott_0_104_104','3_solomon_0_81_81','4_lawrence_0_87_87'],
        source_local_window_indices=list(range(10,26)),source_start_frame15=100,seed_rule='seed_base + window_index',
        fresh_process_each=True,warmup_calls=0,gt_prefix=False,own_history=True,postprocessing=False,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',
        owner_seconds=900,worker_seconds=240,watchdog_seconds=270,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=32<<20,reserve_bytes=1<<20,
        training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,quality='PENDING_DEVELOPMENT_DESCRIPTIVE_EVALUATION',
        independent_review=False,full_gradient_scientific_completions='0/2',formal_margin='NOT_SET',training_admission='NO_GO',
        cold_window_replay=dict(seed=144123,reference_paths={str(s):'logs/e250_cold_sampling_cost_20261013/generated_'+str(s)+'.npy' for s in (50,25)},bitwise_required=True),
        quality_contract=dict(scopes=['complete180','cold30','continuation150'],pose=['all','arm','finger','left_finger','right_finger'],face=['all','upper_face','mouth_jaw','jawOpen','brow'],
            methods=['SO3_geodesic_RMS_P95_PCK_lt_0.5rad','raw_face_coefficient_RMSE','pred_GT_step_angle_P95_max','local_increment_speed_and_jerk_proxy_RMS','motion_amplitude_relative_to_GT'],
            gt_pose='raw_gt_axis_angle',gt_face='raw_gt_face',gt_frames=[0,180],gt_used_only_by_posthoc_CPU_score=True,
            acceptance_margin=None,formal_noninferiority=False,overlapping_windows_independent=False,CPU_wall_seconds=30,CPU_host_rss_bytes=2<<30),
        timing_scope='sum of 16 synchronized sampler intervals per chain, including each first sampler cold interval and observer overhead; excludes condition preparation, seeding, D2H, saves and state checks; separate chain wall interval includes preparation and durable per-window observations')
    print(json.dumps(dict(status='PREPARED_SELF_HISTORY_COMPARISON',protocol_binding=save('protocol_v1.json',protocol),protected_files=len(rows),field_call_cap=9600)))''')
    text=function(text,'check_sources', '''def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['cases']==[dict(steps=50,seed=144123),dict(steps=25,seed=144123),dict(steps=25,seed=244123),dict(steps=50,seed=244123)]
        and protocol['expected_calls']==[3200,1600,1600,3200] and protocol['total_field_calls']==9600 and protocol['windows_per_chain']==16,'Exact frozen full-chain specification')''')
    text=text.replace("for steps in p['steps_order']:","for case in p['cases']:\n            steps,seed=case['steps'],case['seed'];label=str(steps)+'_'+str(seed)")
    text=text.replace("'--worker',str(steps)]","'--worker',str(steps),str(seed)]")
    for pattern in ('worker_{steps}_stdout.txt','worker_{steps}_stderr.txt','request_{steps}.json','worker_{steps}_result.json'):
        text=text.replace(pattern,pattern.replace('{steps}','{label}'))
    text=text.replace("nonce=nonce,steps=steps,command=command", "nonce=nonce,steps=steps,seed=seed,command=command")
    text=text.replace("result['status']=='PASS_COLD_SINGLE_WINDOW_COST' and result['actual_field_calls']==4*steps and result['steps']==steps", "result['status']=='PASS_COMPLETE_SELF_HISTORY_CHAIN' and result['actual_field_calls']==4*steps*16 and result['steps']==steps and result['seed']==seed and result['completed_windows']==16")
    text=text.replace("'PASS_COLD_SINGLE_WINDOW_COST_PAIR' if not failures and len(results)==2 else 'FAIL_COLD_SINGLE_WINDOW_COST_PAIR'", "'PASS_COMPLETE_SELF_HISTORY_GENERATION' if not failures and len(results)==4 else 'FAIL_COMPLETE_SELF_HISTORY_GENERATION'")
    text=text.replace("if status.startswith('PASS'):summary['observed_50_over_25_ratio']=results[0]['sampling_seconds']/results[1]['sampling_seconds']", "if status.startswith('PASS'):\n        summary['paired_50_over_25_ratios']={str(seed):next(r['sampling_seconds'] for r in results if r['seed']==seed and r['steps']==50)/next(r['sampling_seconds'] for r in results if r['seed']==seed and r['steps']==25) for seed in p['seeds']}")
    text=text.replace('def worker(steps):','def worker(steps,seed):').replace("require(steps in (50,25),'Exact worker steps');p=", "require(steps in (50,25) and seed in (144123,244123),'Exact worker case');label=str(steps)+'_'+str(seed);p=")
    start=text.index("    mel=torch.from_numpy(arrays['mel'][:,0].copy())")
    end=text.index("    hook.remove();after=",start)
    text=text[:start]+'''    calls=0
    def observed(module,args):
        nonlocal calls
        budget();require(calls<4*steps*16 and not module.training and not torch.is_grad_enabled(),'Authorized real readonly chain forward');calls+=1
    hook=model.register_forward_pre_hook(observed)
    import random
    windows=[];commits=[];intervals=[];prefix=None
    chain_start=clock.sample();qpc.require_domain(request['descriptor'],chain_start)
    for wi in range(16):
        budget();context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
        if wi:
            require(prefix is not None and prefix.shape==(4,20,192),'Own generated history only')
            context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True
        condition=dict(gt=context,outpainting_mask=mask)
        mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device)
        speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
        require(torch.equal(speaker,torch.arange(4,device=opt.device)),'Original same four speakers each window')
        kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
        random.seed(seed+wi);np.random.seed(seed+wi);torch.manual_seed(seed+wi);torch.cuda.manual_seed_all(seed+wi)
        rng_sha=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        torch.cuda.synchronize();start=clock.sample();qpc.require_domain(request['descriptor'],start);before_calls=calls
        with torch.no_grad():output=diffusion.sample_with_inpaint(model,(4,34,192),model_kwargs=kwargs,inpaint_dict=condition,progress=False,device=opt.device)
        torch.cuda.synchronize();end=clock.sample();qpc.require_domain(request['descriptor'],end)
        require(calls-before_calls==4*steps and output.shape==(4,34,192) and output.dtype==torch.float32 and bool(torch.isfinite(output).all()),'Finite full window and actual NFE')
        generated=output.detach().cpu().numpy().copy()
        if wi:require(np.array_equal(generated[:,:20],prefix),'Exact hard own-history retention')
        if wi==0 and seed==144123:
            reference=np.load(ROOT/p['cold_window_replay']['reference_paths'][str(steps)],allow_pickle=False)
            require(np.array_equal(reference,generated),'Bitwise cold replay of completed E250 result')
        windows.append(generated);commits.append(generated[:,:30] if wi==0 else generated[:,20:30]);prefix=generated[:,10:30].copy()
        interval=dict(window_index=wi,seed=seed+wi,start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_field_calls=calls-before_calls,input_rng_sha256=rng_sha,gt_prefix=False,own_history=wi>0)
        intervals.append(interval)
        with (OUT/f'windows_{label}.jsonl').open('ab') as f:f.write((json.dumps(interval,sort_keys=True,separators=(',',':'))+'\\n').encode('utf8'));f.flush();os.fsync(f.fileno())
        print(json.dumps(dict(window=wi+1,of=16,steps=steps,seed=seed,field_calls=calls)),flush=True)
    chain_end=clock.sample();qpc.require_domain(request['descriptor'],chain_end)
    require(calls==4*steps*16,'Complete 16-window chain actual calls')
''' +text[end:]
    text=text.replace("generated=output.detach().cpu().numpy();np.save(OUT/f'generated_{steps}.npy',generated,allow_pickle=False)","generated=np.stack(windows,axis=1);committed=np.concatenate(commits,axis=1);require(committed.shape==(4,180,192),'Exact committed physical chain');np.save(OUT/f'generated_{label}.npy',generated,allow_pickle=False);np.save(OUT/f'committed_{label}.npy',committed,allow_pickle=False)")
    text=text.replace("raw_sample=(end['tick']-start['tick']);require(raw_sample>0 and end['tick']<request['case_deadline_tick']", "raw_sample=sum(row['sampling_ticks'] for row in intervals);require(raw_sample>0 and chain_end['tick']<request['case_deadline_tick']")
    text=text.replace("status='PASS_COLD_SINGLE_WINDOW_COST',steps=steps,actual_field_calls=calls,seed=SEED", "status='PASS_COMPLETE_SELF_HISTORY_CHAIN',steps=steps,actual_field_calls=calls,seed=seed,completed_windows=16")
    text=text.replace("start_sample=start,end_sample=end,sampling_ticks=raw_sample,sampling_seconds=raw_sample/end['frequency_hz'],", "window_intervals=intervals,chain_start_sample=chain_start,chain_end_sample=chain_end,chain_wall_seconds=(chain_end['tick']-chain_start['tick'])/chain_end['frequency_hz'],sampling_ticks=raw_sample,sampling_seconds=raw_sample/chain_end['frequency_hz'],cold_replay_bitwise_verified=True if seed==144123 else None,")
    text=text.replace("NS+f'/generated_{steps}.npy'", "NS+f'/generated_{label}.npy'")
    text=text.replace("output_shape=list(generated.shape),", "committed_binding=snapshot(NS+f'/committed_{label}.npy')['binding'],output_shape=list(generated.shape),committed_shape=list(committed.shape),")
    text=text.replace('del output,model,diffusion,mel,hubert,kwargs,condition,arrays;', 'del output,model,diffusion,mel,hubert,kwargs,condition,arrays,windows,commits,prefix,context,mask;')
    text=text.replace("elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(int(args[1])))", "elif len(args)==3 and args[0]=='--worker':raise SystemExit(worker(int(args[1]),int(args[2])))")
    text=text.replace("field_calls=300", "field_calls=9600")
    text=text.replace('"""Explicit two-process E9 cold RK4 cost experiment; no training or old-token reuse.', '"""Explicit four-process E9 full self-history comparison; no training or old-token reuse.')
    text=text.replace('Each fresh CUDA process samples one open development window, 50 then 25 steps.\nTotal authorized field calls: 300.', 'Each fresh CUDA process generates 16 own-history windows for one seed and solver.\nTotal authorized field calls: 9600.')
    target=ROOT/'assets/probe_e251_self_history_quality_v1.py';require=not target.exists();assert require
    compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created full self-history runner; old cold-cost source unchanged')
if __name__=='__main__':main()
