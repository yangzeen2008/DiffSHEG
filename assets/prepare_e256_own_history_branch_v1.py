"""Additive standalone own-history pair from the exercised E255 real owner."""
from pathlib import Path
import ast
ROOT=Path(__file__).absolute().parents[1]
def function(text,name,body):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name);lines=text.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=[body+'\n'];return ''.join(lines)
def main():
    text=(ROOT/'assets/probe_e255_branch_prototype_v1.py').read_text('utf8')
    text=text.replace('assets/probe_e255_branch_prototype_v1.py','assets/probe_e256_own_history_branch_v1.py').replace("NS='logs/e255_branch_prototype_20261013'","NS='logs/e256_own_history_branch_20261013'")
    text=text.replace("PREVIOUS='logs/e254_modality_history_20261013/final_receipt_v1.json'","PREVIOUS='logs/e255_branch_prototype_20261013/final_receipt_v1.json'").replace("PREVIOUS_SHA='7e917af26bfe58eb1ff0580fb20918ae57cfc9f31d02f5fdeb595f351bbdd467'","PREVIOUS_SHA='0db5794a8c42be285b7a977442d79a4ad5dc636b98c091cf8992111c6a8d6016'")
    text=text.replace("'assets/prepare_e255_branch_prototype_v1.py','assets/score_e255_branch_prototype_v1.py'","'assets/prepare_e256_own_history_branch_v1.py','assets/score_e256_own_history_branch_v1.py','assets/score_e251_self_history_v1.py'")
    text=function(text,'prepare','''def prepare():
    framework_free();require(not OUT.exists(),'Fresh own-history branch experiment namespace');old=snapshot(PREVIOUS);require(old['binding']['sha256']==PREVIOUS_SHA,'Pinned full real branch replay')
    final=json.loads((ROOT/PREVIOUS).read_bytes());require(final['GPU_runtime_result']=='PASS_BRANCH_PROTOTYPE_GPU' and final['full_all50_replay_verified'],'Previous full50 real replay')
    baseline=json.loads((ROOT/'logs/e255_branch_prototype_20261013/preservation_v1.json').read_bytes());rows={r['binding']['path']:r for r in baseline['protected']+final['source_snapshots']}
    record=next(b for b in final['documentation_bindings'] if b['path'].endswith('/2026-10-13-expression50-gesture25-prototype.md'))
    for b in final['artifact_bindings']+[old['binding'],record,final['formal_thesis_body']]:
        row=snapshot(b['path']);require(row['binding']==b,'Original prior artifact');rows[b['path']]=row
    for row in rows.values():verify(row)
    oldp=json.loads((ROOT/'logs/e255_branch_prototype_20261013/protocol_v1.json').read_bytes());materials=oldp['materials'];histories=oldp['history_inputs']
    for row in materials+list(histories.values()):verify(dict(binding=row['binding'],identity=row['identity']))
    sources={row['binding']['path']:row for row in oldp['sources']}
    for path in HELPERS:sources[path]=snapshot(path)
    sources=[sources[k] for k in sorted(sources)]
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources)<=16<<20,'Original source cap')
    for row in sources:verify(row);compile((ROOT/row['binding']['path']).read_bytes(),str(ROOT/row['binding']['path']),'exec',dont_inherit=True)
    OUT.mkdir();save('preservation_v1.json',dict(protected=[rows[k] for k in sorted(rows)],previous=old['binding']))
    cases=dict(reference=dict(device='cuda:0',expected_counts=dict(joint=3200,audio=3200,expression=3200,gesture=3200),worker_seconds=240,watchdog_seconds=270),candidate=dict(device='cuda:0',expected_counts=dict(joint=0,audio=3216,expression=3216,gesture=1600),worker_seconds=240,watchdog_seconds=270))
    p=dict(schema='E256_STANDALONE_OWN_HISTORY_BRANCH_PAIR_V1',sources=sources,materials=materials,history_inputs=histories,previous=old['binding'],cases=cases,order=['reference','candidate'],seed=144123,windows=16,batch_size=4,shape=[4,34,192],committed_shape=[4,180,192],
        first_commit=[0,30],later_commit=[20,30],next_history=[10,30],lookahead=[30,34],clips=oldp['clips'],fresh_process_each=True,gt_prefix=False,own_history=True,cache_shared_between_variants=False,cache_build_release_each_window=True,reference_all_windows_bitwise_required=True,candidate_all_window_expression_bitwise_required=True,
        gpu_uuid=UUID,gpu_name=GPU_NAME,encoder_sha256=ENCODER,precision='float32',solver='rk4',reference_steps=50,candidate_expression_steps=50,candidate_gesture_steps=25,owner_seconds=600,cleanup_seconds=2,host_rss_bytes=4<<30,cuda_allocated_bytes=2<<30,raw_export_bytes=8<<20,reserve_bytes=1<<20,
        postprocessing=False,warmup_calls=0,training_authorized=False,optimizer_updates=0,sealed_outputs_read=False,independent_review=False,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',quality='PENDING_OPEN_DEVELOPMENT_DESCRIPTIVE_SCORE',CPU_score_seconds=30,CPU_score_rss_bytes=2<<30,
        timing_scope='sum synchronized per-window sampler intervals, including noise draws, candidate cache build/inspection/release and actual module observers; excludes condition preparation/seeding/D2H/file writes/state hashes; separate chain/end-to-end wall',
        cache_measurement='unique tensor storage referenced by tape, includes existing conditions; not incremental memory; actual CUDA allocator peak also reported',fixed_order_one_seed=True,no_confidence_interval_or_population_speedup_claim=True)
    print(json.dumps(dict(status='PREPARED_STANDALONE_OWN_HISTORY_BRANCH_PAIR',binding=save('protocol_v1.json',p),protected_files=len(rows))))''')
    text=function(text,'check_sources','''def check_sources(p):
    for row in p['sources']:verify(row)
    require(p['order']==['reference','candidate'] and p['windows']==16 and p['seed']==144123 and p['cases']['reference']['expected_counts']==dict(joint=3200,audio=3200,expression=3200,gesture=3200) and p['cases']['candidate']['expected_counts']==dict(joint=0,audio=3216,expression=3216,gesture=1600),'Exact own-history pair')''')
    text=text.replace('def run(mode):','def run():')
    start=text.index("    framework_free();p=load('protocol_v1.json');check_sources(p);profile=");end=text.index('    require(not ',start)
    text=text[:start]+"    framework_free();p=load('protocol_v1.json');check_sources(p)\n"+text[end:]
    text=text.replace("OUT/f'run_consumed_{mode}_v1.json'","OUT/'run_consumed_v1.json'").replace("save(f'run_consumed_{mode}_v1.json'","save('run_consumed_v1.json'").replace("wall_seconds=profile['owner_seconds']","wall_seconds=p['owner_seconds']")
    text=text.replace('for case in [mode]:\n            label=mode',"for variant in p['order']:\n            label=variant;profile=p['cases'][variant]\n            if variant=='candidate':require(len(results)==1 and results[0]['original_full_chain_bitwise_replayed'],'Original chain before candidate')")
    text=text.replace("CUDA_VISIBLE_DEVICES=UUID if mode=='gpu' else ''","CUDA_VISIBLE_DEVICES=UUID").replace("'--worker',mode]","'--worker',variant]").replace('nonce=nonce,mode=mode,command=command','nonce=nonce,variant=variant,command=command')
    text=text.replace("result['status']=='PASS_BRANCH_PROTOTYPE_'+mode.upper()","result['status']=='PASS_OWN_HISTORY_BRANCH_CHAIN' and result['variant']==variant")
    text=text.replace("status='PASS_BRANCH_PROTOTYPE_'+mode.upper() if not failures and len(results)==1 else 'FAIL_BRANCH_PROTOTYPE_'+mode.upper()","status='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' if not failures and len(results)==2 else 'FAIL_STANDALONE_OWN_HISTORY_BRANCH_PAIR'")
    text=text.replace("actual_counts=results[0]['actual_counts'] if results else None","actual_counts={key:sum(row['actual_counts'][key] for row in results) for key in ('joint','audio','expression','gesture')}")
    text=text.replace("save(f'actual_{mode}_v1.json',summary)","save('actual_outcome_v1.json',summary)")
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='worker');lines=text.splitlines();worker='\n'.join(lines[node.lineno-1:node.end_lineno]);worker=worker[:worker.index('    from assets import directed_branch_rk4_prototype_v1')]
    start=worker.index('def worker(mode):');end=worker.index('    require(os.getpid()',start)
    worker="def worker(variant):\n    require(variant in ('reference','candidate'),'Exact real chain');mode='gpu';label=variant;p=load('protocol_v1.json');check_sources(p);profile=p['cases'][variant];request=load(f'request_{label}.json');steps=50\n"+worker[end:]
    worker+='''    from assets import directed_branch_rk4_prototype_v1 as prototype
    import random
    old=np.load(ROOT/p['history_inputs']['50']['binding']['path'],allow_pickle=False)
    counts=dict(joint=0,audio=0,expression=0,gesture=0);hooks=[]
    def observer(name):
        def pre(module,args):
            budget();require(not module.training and not torch.is_grad_enabled() and counts[name]<profile['expected_counts'][name],'Actual readonly branch call cap');counts[name]+=1
        return pre
    for name,module in (('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)):hooks.append(module.register_forward_pre_hook(observer(name)))
    def cache_storage(tape):
        storages={}
        def walk(x):
            if isinstance(x,torch.Tensor):
                s=x.untyped_storage();storages[(str(x.device),s.data_ptr())]=s.nbytes()
            elif isinstance(x,dict):
                for v in x.values():walk(v)
            elif isinstance(x,(list,tuple)):
                for v in x:walk(v)
        walk(tape);return sum(storages.values()),len(storages)
    windows=[];commits=[];intervals=[];prefix=None;cache_peak=0;saved_flags=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only);chain_start=clock.sample()
    for wi in range(16):
        budget();context=torch.zeros((4,34,192),device=opt.device);mask=torch.zeros((4,34,192),dtype=torch.bool,device=opt.device)
        if wi:context[:,:20]=torch.from_numpy(prefix.copy()).to(opt.device);mask[:,:20]=True
        condition=dict(gt=context,outpainting_mask=mask)
        mel=torch.from_numpy(arrays['mel'][:,wi].copy()).to(opt.device);hubert=torch.from_numpy(arrays['hubert'][:,wi].copy()).to(opt.device);speaker=torch.from_numpy(arrays['speaker'][:,wi].copy()).to(opt.device).long().reshape(-1)
        kwargs=dict(audio_emb=mel,length=torch.full((4,),34,dtype=torch.long,device=opt.device),person_id=torch.nn.functional.one_hot(speaker,num_classes=opt.speaker_dim).float(),add_cond=dict(pretrain_aud_feat=hubert),y=condition,pe_type=opt.PE)
        random.seed(p['seed']+wi);np.random.seed(p['seed']+wi);torch.manual_seed(p['seed']+wi);torch.cuda.manual_seed_all(p['seed']+wi)
        rng=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest();prior=dict(counts);torch.cuda.synchronize();start=clock.sample();cache_bytes=0;cache_storages=0;coarse=None
        with torch.no_grad():
            if variant=='reference':output=diffusion.sample_with_inpaint(model,(4,34,192),kwargs,condition,progress=False,device=opt.device)
            else:
                initial=torch.randn(4,34,192,device=opt.device);noise=torch.randn_like(context)
                tape=prototype.expression_tape(model,diffusion,torch,initial,noise,condition,kwargs,50,50);cache_bytes,cache_storages=cache_storage(tape);cache_peak=max(cache_peak,cache_bytes)
                output,coarse=prototype.gesture_from_tape(diffusion,torch,tape,2);del tape,initial,noise
        torch.cuda.synchronize();end=clock.sample();released_allocated=torch.cuda.memory_allocated()
        generated=output.cpu().numpy().copy();require(generated.shape==(4,34,192) and generated.dtype==np.float32 and np.isfinite(generated).all(),'Exact finite window')
        if wi:require(np.array_equal(generated[:,:20],prefix),'Exact own previous history')
        if variant=='reference':require(np.array_equal(generated,old[:,wi]),'Original E251 full window bitwise replay')
        else:require(np.array_equal(generated[:,:,141:],old[:,wi,:,141:]),'Own-history expression equals original50 at every window')
        require(saved_flags==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Shared mode flags restored each window')
        delta={key:counts[key]-prior[key] for key in counts};expected={key:val//16 for key,val in profile['expected_counts'].items()};require(delta==expected,'Actual per-window branch counts')
        row=dict(window_index=wi,seed=p['seed']+wi,start_sample=start,end_sample=end,sampling_ticks=end['tick']-start['tick'],sampling_seconds=(end['tick']-start['tick'])/end['frequency_hz'],actual_counts=delta,input_rng_sha256=rng,own_history=wi>0,GT_prefix=False,cache_referenced_unique_storage_bytes=cache_bytes,cache_storage_count=cache_storages,cuda_allocated_after_cache_release=released_allocated,coarse_timing=coarse)
        intervals.append(row);windows.append(generated);commits.append(generated[:,:30] if wi==0 else generated[:,20:30]);prefix=generated[:,10:30].copy()
        with (OUT/f'windows_{variant}.jsonl').open('ab') as f:f.write((json.dumps(row,sort_keys=True,separators=(',',':'))+'\\n').encode('utf8'));f.flush();os.fsync(f.fileno())
        del output;print(json.dumps(dict(variant=variant,window=wi+1,of=16,actual_counts=counts)),flush=True)
    chain_end=clock.sample();require(counts==profile['expected_counts'],'Complete actual chain branch counts')
    for hook in hooks:hook.remove()
    after=hash_source.nested_tensor_hash(model.state_dict(),torch,check=budget);require(before==after==ENCODER and all(not v.requires_grad and v.grad is None for v in model.parameters()),'No parameter/buffer or gradient change')
    generated=np.stack(windows,axis=1);committed=np.concatenate(commits,axis=1);require(committed.shape==(4,180,192),'Exact180 physical commit')
    np.save(OUT/f'generated_{variant}.npy',generated,allow_pickle=False);np.save(OUT/f'committed_{variant}.npy',committed,allow_pickle=False)
    result=dict(status='PASS_OWN_HISTORY_BRANCH_CHAIN',variant=variant,seed=p['seed'],pid=os.getpid(),native_birth_100ns=native_birth()[0],actual_counts=counts,completed_windows=16,original_full_chain_bitwise_replayed=variant=='reference',expression_all_windows_bitwise_preserved=True,
        output_binding=snapshot(NS+f'/generated_{variant}.npy')['binding'],committed_binding=snapshot(NS+f'/committed_{variant}.npy')['binding'],window_intervals=intervals,chain_start_sample=chain_start,chain_end_sample=chain_end,
        sampling_ticks=sum(x['sampling_ticks'] for x in intervals),sampling_seconds=sum(x['sampling_ticks'] for x in intervals)/chain_end['frequency_hz'],chain_wall_seconds=(chain_end['tick']-chain_start['tick'])/chain_end['frequency_hz'],cache_referenced_storage_peak_bytes=cache_peak,
        whole_worker_cuda_peaks=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()),model_hash_before=before,model_hash_after=after,optimizer_updates=0,parameter_gradients_present=False,mode_flags_restored=True,source_modules_executed=executed,timing_scope=p['timing_scope'])
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    del model,diffusion,windows,commits,prefix,context,mask,kwargs,mel,hubert;import gc;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{variant}_result.json',result);print(json.dumps(dict(status=result['status'],variant=variant,actual_counts=counts)));return 0'''
    text=function(text,'worker',worker)
    start=text.index("if __name__=='__main__':");text=text[:start]+'''if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print(json.dumps(dict(status='DESCRIBE_ONLY',training_authorized=False,optimizer_updates=0)))
'''
    n=ast.parse(text).body[0];lines=text.splitlines(keepends=True);lines[n.lineno-1:n.end_lineno]=['"""Real fresh-process original50 and expression50/gesture25 own-history pair."""\n'];text=''.join(lines)
    target=ROOT/'assets/probe_e256_own_history_branch_v1.py';assert not target.exists();compile(text,str(target),'exec',dont_inherit=True)
    with target.open('xb') as f:f.write(text.encode('utf8'))
    print('Created additive standalone complete-own-history branch runner')
if __name__=='__main__':main()
