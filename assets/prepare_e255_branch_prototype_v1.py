"""Additive CPU/GPU replay harness, using the exercised bounded real owner."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name);lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    text=(ROOT/'assets/probe_e254_modality_history_v1.py').read_text('utf8')
    text=text.replace('assets/probe_e254_modality_history_v1.py','assets/probe_e255_branch_prototype_v1.py').replace("NS='logs/e254_modality_history_20261013'","NS='logs/e255_branch_prototype_20261013'")
    text=text.replace("PREVIOUS='logs/e253_cross_history_20261013/final_receipt_v1.json'","PREVIOUS='logs/e254_modality_history_20261013/final_receipt_v1.json'").replace("PREVIOUS_SHA='3ec25526f80d282bef22f350f8959555bbbdadc1d4a0a784a470d362744b4c5a'","PREVIOUS_SHA='7e917af26bfe58eb1ff0580fb20918ae57cfc9f31d02f5fdeb595f351bbdd467'")
    text=text.replace("'assets/score_e254_modality_history_v1.py'","'assets/directed_branch_rk4_prototype_v1.py','assets/prepare_e255_branch_prototype_v1.py','assets/score_e255_branch_prototype_v1.py'")
    text=function(text,'prepare','''def prepare():
    framework_free();require(not OUT.exists(),'Fresh additive branch prototype namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned E254 archive')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['runtime_result']=='PASS_MODALITY_HISTORY_GENERATION','Real directed response predecessor')
    baseline=json.loads((ROOT/'logs/e254_modality_history_20261013/preservation_v1.json').read_bytes());rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-modal-history-direction.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Previous original artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/'logs/e254_modality_history_20261013/protocol_v1.json').read_bytes());materials=oldp['materials'];histories=oldp['history_inputs']
    for row in materials+list(histories.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    sources={r['binding']['path']:r for r in oldp['sources']}
    for path in HELPERS:sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20,'Original source cap')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    p=dict(schema='E255_REAL_SOURCE_BRANCH_RK4_PROTOTYPE_V1',sources=sources,materials=materials,history_inputs=histories,previous=old['binding'],profiles=dict(
        cpu=dict(device='cpu',batch_size=1,clip_indices=[2],grid_steps=50,fine_steps=2,gesture_steps=1,expected_counts=dict(joint=8,audio=17,expression=17,gesture=20),owner_seconds=120,worker_seconds=90,watchdog_seconds=100),
        gpu=dict(device='cuda:0',batch_size=4,clip_indices=[0,1,2,3],grid_steps=50,fine_steps=50,gesture_steps=25,expected_counts=dict(joint=200,audio=401,expression=401,gesture=500),owner_seconds=180,worker_seconds=60,watchdog_seconds=75)),
        window_index=7,seed=144130,shape_tail=[34,192],history_source_steps=50,history_slice=[0,20],commit_slice=[20,30],GT_slice=[90,100],clips=oldp['clips'],selected_clip_index=2,
        cpu_partial_trajectory_only=True,gpu_requires_completed_cpu_bitwise_stage_replay=True,gpu_original_window_bitwise_required=True,gpu_full_equal_grid_bitwise_required=True,candidate_expression_equals_original_50_bitwise_required=True,
        prototype='expression RK4 stage tape + gesture same-grid replay or two-to-one node-driven coarse RK4',coarse_midpoints='snap to intervening float32 fine node; report maximum deviation from arithmetic coarse midpoint',endpoint_extra_expression_evaluations=1,
        standalone_candidate_head_counts=dict(audio=201,expression=201,gesture=100,joint=0),counts_role='actual branch invocations, not joint NFE or measured speedup',shared_tape_in_this_audit=True,no_unbiased_cost_claim=True,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',warmup_calls=0,postprocessing=False,gt_prefix=False,training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,
        host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,cleanup_seconds=2,CPU_score_seconds=30,CPU_score_rss_bytes=2<<30,independent_review=False,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    print(json.dumps(dict(status='PREPARED_REAL_BRANCH_PROTOTYPE',binding=save('protocol_v1.json',p),protected_files=len(rows))))''')
    text=function(text,'check_sources','''def check_sources(protocol):
    for row in protocol['sources']:verify(row)
    require(protocol['profiles']['cpu']['expected_counts']==dict(joint=8,audio=17,expression=17,gesture=20) and protocol['profiles']['gpu']['expected_counts']==dict(joint=200,audio=401,expression=401,gesture=500) and protocol['profiles']['gpu']['fine_steps']==50 and protocol['profiles']['gpu']['gesture_steps']==25,'Exact prototype profiles')''')
    # Reuse the original owner and cleanup, one real worker per profile.
    text=text.replace('def run():','def run(mode):').replace("framework_free();p=load('protocol_v1.json');check_sources(p)","framework_free();p=load('protocol_v1.json');check_sources(p);profile=p['profiles'][mode]\n    if mode=='gpu':require(load('actual_cpu_v1.json')['status']=='PASS_BRANCH_PROTOTYPE_CPU','CPU real stage replay before GPU')",1)
    text=text.replace("OUT/'run_consumed_v1.json'","OUT/f'run_consumed_{mode}_v1.json'").replace("save('run_consumed_v1.json'","save(f'run_consumed_{mode}_v1.json'").replace('wall_seconds=180',"wall_seconds=profile['owner_seconds']")
    text=text.replace("for case in p['cases']:","for case in [mode]:")
    a=text.index("            steps,seed,pose_history,face_history=");b=text.index('            budget();case_start=',a);text=text[:a]+"            label=mode\n"+text[b:]
    text=text.replace("env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID","env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID if mode=='gpu' else ''")
    text=text.replace("'--worker',str(steps),str(seed),str(pose_history),str(face_history)]","'--worker',mode]")
    text=text.replace("60*case_start['frequency_hz']","profile['worker_seconds']*case_start['frequency_hz']").replace("75*now['frequency_hz']","profile['watchdog_seconds']*now['frequency_hz']")
    text=text.replace('nonce=nonce,steps=steps,seed=seed,pose_history_steps=pose_history,face_history_steps=face_history,command=command','nonce=nonce,mode=mode,command=command')
    a=text.index("result=load(f'worker_{label}_result.json');require(");b=text.index("\n                result['parent_popen_close']",a)
    text=text[:a]+"result=load(f'worker_{label}_result.json');require(result['status']=='PASS_BRANCH_PROTOTYPE_'+mode.upper() and result['actual_counts']==profile['expected_counts'],'Complete real profile and actual head counts')"+text[b:]
    text=text.replace("status='PASS_MODALITY_HISTORY_GENERATION' if not failures and len(results)==4 else 'FAIL_MODALITY_HISTORY_GENERATION'","status='PASS_BRANCH_PROTOTYPE_'+mode.upper() if not failures and len(results)==1 else 'FAIL_BRANCH_PROTOTYPE_'+mode.upper()")
    text=text.replace("field_calls=sum(r['actual_field_calls'] for r in results)","actual_counts=results[0]['actual_counts'] if results else None")
    text=text.replace("    if status.startswith('PASS'):require(summary['field_calls']==400,'Exact complete four-cell actual NFE')\n",'')
    text=text.replace("save('actual_outcome_v1.json',summary)","save(f'actual_{mode}_v1.json',summary)")
    # The real source/module/checkpoint loader is preserved; only device policy changes.
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='worker');lines=text.splitlines();worker='\n'.join(lines[node.lineno-1:node.end_lineno]);worker=worker[:worker.index("    wi=p['window_index']")]
    worker=worker.replace('def worker(steps,seed,pose_history,face_history):','def worker(mode):')
    start=worker.index('    require(steps==25');end=worker.index('    require(os.getpid()',start)
    worker=worker[:start]+"    require(mode in ('cpu','gpu'),'Exact real profile');label=mode;p=load('protocol_v1.json');check_sources(p);profile=p['profiles'][mode];request=load(f'request_{label}.json');steps=50\n"+worker[end:]
    worker=worker.replace("list(p['history_inputs'].values())+list(p['corner_inputs'].values())","list(p['history_inputs'].values())")
    start=worker.index('    import ctypes as c');end=worker.index("    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))",start)
    nvml=worker[start:end];worker=worker[:start]+"    if mode=='gpu':\n"+''.join('    '+line+'\n' for line in nvml.splitlines())+worker[end:]
    start=worker.index("    require(str(torch.__version__)=='2.1.0+cu121'");end=worker.index('    source_rows=',start)
    worker=worker[:start]+'''    require(str(torch.__version__)=='2.1.0+cu121','Bound actual Torch version')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if mode=='gpu':
        require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Bound actual GPU')
        torch.cuda.set_per_process_memory_fraction(min(1.,(2<<30)/torch.cuda.get_device_properties(0).total_memory))
    else:require(not torch.cuda.is_initialized(),'CPU prototype has no CUDA context')
''' +worker[end:]
    worker=worker.replace("opt.device=torch.device('cuda:0')","opt.device=torch.device(profile['device'])")
    worker+='''    from assets import directed_branch_rk4_prototype_v1 as prototype
    wi=p['window_index'];indices=profile['clip_indices'];batch=profile['batch_size'];shape=(batch,34,192);seed=p['seed']
    prefix=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)[indices,wi,:20].copy()
    context=torch.zeros(shape,device=opt.device);mask=torch.zeros(shape,dtype=torch.bool,device=opt.device);context[:,:20]=torch.from_numpy(prefix).to(opt.device);mask[:,:20]=True;condition=dict(gt=context,outpainting_mask=mask)
    mel=torch.from_numpy(arrays['mel'][indices,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][indices,wi].copy()).to(opt.device);speaker=torch.from_numpy(arrays['speaker'][indices,wi].copy()).to(opt.device).long().reshape(-1)
    kwargs=dict(audio_emb=mel,length=torch.full((batch,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
    counts=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[]
    def observer(name):
        def pre(module,args):
            budget();require(not module.training and not torch.is_grad_enabled() and counts[name]<profile['expected_counts'][name],'Original real module call cap');counts[name]+=1
        return pre
    for name,module in (('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)):hooks.append(module.register_forward_pre_hook(observer(name)))
    def seed_rng():
        torch.manual_seed(seed)
        if mode=='gpu':torch.cuda.manual_seed_all(seed)
    def sync():
        if mode=='gpu':torch.cuda.synchronize()
    saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);seed_rng();sync();start=clock.sample()
    with torch.no_grad():
        reference=prototype.reference_sampler(diffusion,torch,profile['fine_steps'])(model,shape,kwargs,condition,progress=False,device=opt.device)
        if mode=='gpu':
            original=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)[:,wi]
            require(np.array_equal(reference.cpu().numpy(),original),'Original E251 entire 50-step window replay')
        seed_rng();initial=torch.randn(*shape,device=opt.device);noise=torch.randn_like(context)
        tape=prototype.expression_tape(model,diffusion,torch,initial,noise,condition,kwargs,profile['fine_steps'],50)
        equal,eq_timing=prototype.gesture_from_tape(diffusion,torch,tape,1)
        require(torch.equal(reference,equal),'Bitwise actual-source equal-grid replay')
        candidate,coarse_timing=prototype.gesture_from_tape(diffusion,torch,tape,2)
        require(torch.equal(reference[...,141:],candidate[...,141:]) and torch.equal(candidate[:,:20],context[:,:20]),'Original expression and exact known history preserved')
    sync();end=clock.sample();require(counts==profile['expected_counts'],'Exact actual module counts')
    for hook in hooks:hook.remove()
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER and all(not v.requires_grad and v.grad is None for v in model.parameters()),'Original weights/buffers and zero gradients')
    require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Original shared mode flags restored')
    bindings={}
    for key,value in (('reference',reference),('equal',equal),('candidate',candidate)):
        require(value.shape==shape and bool(torch.isfinite(value).all()),'Finite exact-shaped real outputs');np.save(OUT/f'{key}_{mode}.npy',value.cpu().numpy(),allow_pickle=False);bindings[key]=snapshot(NS+f'/{key}_{mode}.npy')['binding']
    require(mode=='gpu' or not torch.cuda.is_initialized(),'CPU remains free of CUDA context')
    result=dict(status='PASS_BRANCH_PROTOTYPE_'+mode.upper(),mode=mode,pid=os.getpid(),native_birth_100ns=native_birth()[0],actual_counts=counts,bindings=bindings,full_all50_equivalence=mode=='gpu',partial_cpu_step_count=profile['fine_steps'] if mode=='cpu' else None,
        bitwise_equal_grid=True,bitwise_original_expression_in_candidate=True,start_sample=start,end_sample=end,execution_ticks=end['tick']-start['tick'],execution_seconds=(end['tick']-start['tick'])/end['frequency_hz'],coarse_timing=coarse_timing,equal_timing=eq_timing,
        cached_expression_stages=4*profile['fine_steps'],cached_nodes=profile['fine_steps']+1,standalone_candidate_head_counts=p['standalone_candidate_head_counts'] if mode=='gpu' else dict(audio=9,expression=9,gesture=4,joint=0),standalone_candidate_cost_measured=False,
        model_hash_before=before,model_hash_after=after,optimizer_updates=0,parameter_gradients_present=False,mode_flags_restored=True,source_modules_executed=executed,CUDA_context_initialized=torch.cuda.is_initialized(),
        whole_worker_cuda_peaks=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()) if mode=='gpu' else None)
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    del reference,equal,candidate,tape,model,diffusion,context,mask,initial,noise;import gc;gc.collect()
    if mode=='gpu':torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{mode}_result.json',result);print(json.dumps(dict(status=result['status'],actual_counts=counts)));return 0'''
    text=function(text,'worker',worker)
    start=text.index("if __name__=='__main__':")
    text=text[:start]+'''if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif len(args)==2 and args[0]=='--run' and args[1] in ('cpu','gpu'):raise SystemExit(run(args[1]))
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',training_authorized=False,optimizer_updates=0)))
'''
    node=ast.parse(text).body[0];lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['"""Real E9 CPU-stage and guarded GPU full-grid branch replay. No training."""\n'];text=''.join(lines)
    target=ROOT/'assets/probe_e255_branch_prototype_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created source-derived real branch replay harness')
if __name__=='__main__':main()
