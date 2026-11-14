# coding: utf-8
"""Independent archive checks and delivery of the completed CPU preparation."""
from pathlib import Path
import json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e433_saved_output_proxy_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e433_saved_output_proxy_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');r=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json')
    c.require(r['status']=='PASS_E433_REAL_ARCHIVE_AND_ANCHOR_PREFLIGHT' and out['status']=='PASS_E433_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and r['CPU_seconds']<90 and out['parent_seconds']<110 and r['CPU_peak_RSS_bytes']<2<<30,'Bounded completed real preflight')
    c.require(r['output_proxy_points']==0 and r['all5985_anchor_bases_bit_exact'] and r['parameter_map_open_attempts']==[] and r['passed_native_metrics_of_reviewed_output']==147 and r['passed_canonical_regions_of_reviewed_output']==41 and r['passed_floors_of_reviewed_output']==1440,'No proxy point and original anchor gates')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original worker no longer live')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    # Decode captures independently without NumPy/Torch. Compare the stored
    # thirteen anchor arrays, history recurrence, and source commit ownership.
    a=arrays(plan['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in a.items() if k.startswith('fixed_candidate_')}
    c.require(len(archived)==13,'Original archived13 arrays')
    primal=history=stitch=0;coordinates=0
    for j,entry in enumerate(plan['captures']):
        c.require(entry['index']==j,'Original direction order')
        for key in ('capture','report','protocol'):c.verify(entry[key])
        raw=arrays(entry['capture']['binding']['path'])
        c.require(len(raw)==22,'Complete22 captured arrays')
        for k,(shape,values,dtype) in archived.items():
            s,v,t=raw['primal_'+k]
            c.require(s==shape and t==dtype and v.tobytes()==values.tobytes(),'Independent every-anchor-array bytes');primal+=1;coordinates+=len(v)
        for prefix in ('primal_','tangent_'):
            windows=[raw[prefix+'window_'+str(i)][1] for i in range(4)]
            for i in range(1,4):
                before=windows[i-1][10*192:30*192];after=raw[prefix+'prefix_'+str(i)][1][:20*192]
                c.require(before.tobytes()==after.tobytes(),'Independent exact generated20-frame history')
                if prefix=='tangent_':history+=1
            committed=raw[prefix+'committed'][1];parts=[windows[0][:30*192]]+[v[20*192:30*192] for v in windows[1:]]
            c.require(b''.join(v.tobytes() for v in parts)==committed.tobytes(),'Independent unique60-frame commit ownership');stitch+=1
    c.require((primal,history,stitch)==(299,69,46),'All actual source recurrences checked')
    old=p.read(plan['inputs']['exact_candidate']['binding']['path']);candidate=p.read(plan['inputs']['candidate']['binding']['path'])
    c.require(candidate['x']==old['coefficients'] and len(old['retained_side_violations'])==9 and old['scientific_tolerance']==0,'Saved coefficients and failures preserved')
    independent=p.save('independent_preparation_review_v1.json',dict(status='PASS_E433_INDEPENDENT_ALL23_ARCHIVES_AND_NO_PROXY_POINT',source_binding=c.snapshot(SOURCE)['binding'],primal_array_comparisons=primal,primal_coordinates_compared=coordinates,generated_tangent_history_recurrences=history,unique_primal_and_tangent_commit_stitchings=stitch,original_worker_exited=exited,all5985_anchor_primitive_bases_bit_exact_from_real_preflight=True,preflight_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],output_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,verification_seconds=time.monotonic()-began))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E433_EXECUTOR_READY_FOR_ONE_FIXED_OUTPUT_PROXY',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],independent_preflight_binding=independent,owned_cleanup_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],executor_binding=c.snapshot(p.SOURCE)['binding'],physical_helper_binding=c.snapshot(p.HELPER)['binding'],future_single_run_command='.venv/Scripts/python.exe -B -X utf8 assets/prepare_e433_saved_output_proxy_v1.py --run',actual_run_started=False,output_proxy_points_this_turn=0,exact_affine_failures_still9=True,all_original_bounds_unchanged=True))
    future=p.save('next_CPU_fixed_output_proxy_scope_v1.json',dict(status='PREPARED_ONE_FIXED_CPU_OUTPUT_PROXY_NOT_EXECUTED',startup_acceptance_binding=ready,CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='One CPU output proxy using exactly the saved23 coefficients and the23 admitted generated-history JVPs; fixed order, rounded Float64 products then math.fsum then one Float64 anchor addition. No coefficient repair, alternative step/radius/witness/search or retry. Re-evaluate original native173/canonical42/1440floors/7OR and physical5985/11970 sides, including all2884 intrinsic zero lower bounds. Compare all5985 actual output-proxy primitives against stored affine values; retain the9 failed exact affine sides. Independent final review must reproduce proxy coordinates from archived captures, verify actual CPU resource cleanup, and add native173 affine/proxy comparison in the original registry metric order. OUTPUT SURROGATE ONLY: parameter-to-output and generated-rollout nonlinear remainders are not measured. Neither proxy pass nor failure establishes a real parameter point pass/failure or model quality. No GPU/network/AD/LP/parameter map/parameter point/update/training/holdout.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_proxy_points=1,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E433 单固定输出代理CPU执行器准备与真实起点预检','',
        '执行器已完成并通过真实归档/起点预检。本轮没有构造任何代理输出，也未创建参数点。','',
        '- 23份真实JVP归档的参数起点、B1、编码器和原方向编号/标签已核对。','- 13×23=299组原值数组逐字节复现原E346；69组历史切向衔接和46组原值/切向拼接由第二套无NumPy解码独立复核。','- 5985×23=137655个真实原子响应与原矩阵逐位匹配。','- 原始物理叶子及完整原生指标计算路径已绑定；只用真实起点重放173指标/42区域/1440下限/7OR的13680候选及完整11970物理侧。','- 5985原子基值逐位一致；真实起点复现147/173、41/42、1440下限。','- 原9处精确系数边界超界原样保留，没有修复、舍入放行或放宽标准。','',
        f'预检CPU{r["CPU_seconds"]:.3f}秒，RSS峰值{r["CPU_peak_RSS_bytes"]/2**20:.1f}MiB，父监督{out["parent_seconds"]:.3f}秒；原进程、Job和物理句柄关闭。','',
        '下一步为一次固定CPU输出代理：将保存的23个系数与对应完整网络JVP切向组合，再加到共同起点的输出上。仅重新计算这个输出的物理指标，观察物理变换和指标曲率造成的仿射偏差。','',
        '它不重新运行生成网络，因此不包含参数到输出及实际历史递推的非线性余项。代理通过或失败都不能直接证明真实参数点通过或失败；独立复核必须保留此证据边界。','',
        '未来单例总监督110秒、CPU工作90秒、RSS2GiB。无GPU、网络、AD、LP、参数大图读取、参数点或训练，不自动尝试其他步长或候选。现有模型质量147/173未重测，论文正文未修改。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E433_FIXED_OUTPUT_PROXY_EXECUTOR_AND_REAL_PREFLIGHT_DELIVERED',startup_acceptance_binding=ready,independent_review_binding=independent,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],CPU_seconds=r['CPU_seconds'],CPU_peak_RSS_bytes=r['CPU_peak_RSS_bytes'],actual_capture_count=23,actual_report_primitive_pairs=137655,all5985_anchor_bases_bit_exact=True,actual_output_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,original_quality='147/173',quality_reevaluated=False,paper_files_edited=False,original_resources_closed=True,training_authorized=False))
    notice=('> **2026-10-19 E433固定输出代理CPU执行器与真实起点预检完成**：23份JVP的共同参数/B1/编码器/方向顺序通过；299原值数组、69历史切向衔接、46原值/切向拼接独立复核，137655原子响应及5985起点基值逐位一致。原173/42/1440/7OR完整路径复现147/173、41/42、1440下限；CPU4.250秒、RSS545.2MiB、资源闭。9处精确边界失败保持，本轮无代理输出/GPU/AD/LP/参数点/训练。下一一次CPU固定输出代理及独立复核，只测物理指标曲率，非网络非线性或真实质量证据。见[执行器与真实预检](logs/e433_saved_output_proxy_preparation_20261019/preparation_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E433固定输出代理CPU执行器与真实起点预检完成' not in body,'Unique E433 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-433 |' not in body,'Unique ledger');pos=body.index('| E-432 |')
    row='| E-433 | 固定输出代理CPU执行器准备 | 23真归档/共同起点/完整原指标预检 | 299原值、69历史、137655响应、5985基值通过；无代理点 | [执行器预检](../logs/e433_saved_output_proxy_preparation_20261019/preparation_summary_zh.md) | 9边界失败保持；质量未重测147/173 | 下一CPU单固定代理，不代表真实参数或网络非线性 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E433_PREPARATION_AND_WORKBENCH_DELIVERED',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_and_manuscripts_unchanged=True,actual_proxy_run_not_started=not (p.OUT/'actual_consumed_v1.json').exists()))
    c.framework_free();print(json.dumps(dict(status='PASS_E433_PREPARATION_DELIVERED',receipt=receipt)),flush=True)

if __name__=='__main__':main()
