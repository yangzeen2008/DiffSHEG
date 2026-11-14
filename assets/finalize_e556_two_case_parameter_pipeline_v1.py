"""Independently inspect real prefix samples and freeze the two-case GPU plan."""
from pathlib import Path
from fractions import Fraction as F
import ast, json, struct, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e556_two_case_parameter_pipeline_v1 as p
from assets.build_e556_two_case_parameter_pipeline_v1 import build,RUNTIME,TARGET
from assets.audit_e273_single_real_field_precision_v1 import not_live
c=p.c;NS=p.NS
SOURCE='assets/finalize_e556_two_case_parameter_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    c.framework_free();ready=p.read(NS+'/independent_preflight_v1.json');p.check(ready['prepared_plan_binding'])
    plan=p.read(ready['prepared_plan_binding']['path'])
    for b in plan['worker_bindings']:p.check(b)
    runtime,worker=build()
    c.require((ROOT/RUNTIME).read_text('utf8')==runtime and (ROOT/TARGET).read_text('utf8')==worker
        and (ROOT/p.SUPPORT).read_text('utf8')==p.build_support(),'Reproducible actual bound executors')
    actual=p.read(ready['actual_numeric_binding']['path']);paths=p.read(ready['actual_GPU_read_paths_binding']['path'])
    result=actual['stable_historical_prefix'];directions=plan['review_directions']
    c.require(result['prefix_only'] and not result['full_SHAs_verified'] and result['original_handles_closed']
        and result['coordinates']==262144 and result['bytes_read']==10485760,'Actual prefix only, never full new parameter evidence')
    raw=[];handle_facts=[]
    for d in directions:
        row=d['raw_gradient'];path=ROOT/row['binding']['path']
        c.require(c.identity(c.plain(path))==row['identity'],'Actual old map identity before independent sample read')
        with path.open('rb',buffering=0) as f:
            data=f.read(262144*8);c.require(len(data)==262144*8 and c.identity(c.plain(path))==row['identity'],'Exact historical prefix bytes and stable identity')
        raw.append(data);handle_facts.append(dict(path=row['binding']['path'],bytes_read=len(data),original_handle_closed=f.closed))
    samples=result['exact_product_checks'];sum_samples=result['exact_shared_sum_checks']
    c.require(len(samples)==4608 and len(sum_samples)==256,'Actual18 dot products x256 exact samples and256 shared sums')
    def value(i,k):return struct.unpack_from('<d',raw[i],8*k)[0]
    def vectors(k):
        return [value(i,k)/d['raw_normalizer'] if d['direction_sign']==1 else (-value(i,k))/d['raw_normalizer'] for i,d in enumerate(directions)]
    for j in range(18):
        for record in samples[j*256:(j+1)*256]:
            k=record['coordinate'];a=value(0,k);b=value(1,k);h=a+b;low=F(a)+F(b)-F(h);v=list(map(F,vectors(k)))
            scalars=[F(a),F(b),F(h),low]
            if j<12:expected=scalars[j//3]*v[j%3]
            else:
                left,right=((F(a),F(a)),(F(b),F(b)),(F(a),F(b)),(F(h),F(h)),(low,low),(F(h),low))[j-12]
                expected=left*right
            saved=F(int(record['exact_product']['numerator']),int(record['exact_product']['denominator']))
            c.require(saved==expected,'Independent raw-byte Fraction checks for each historical dot sample')
    for record in sum_samples:
        k=record['coordinate'];a=value(0,k);b=value(1,k);h=a+b
        c.require(F(record['exact_sum'])==F(a)+F(b) and F(record['rounded_sum_exact'])==F(h)
            and F(record['rounding_remainder_exact'])==F(a)+F(b)-F(h),'Independent exact rounded-sum decomposition')
    exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        out=p.read(NS+'/'+phase+'_owned_outcome_v1.json');c.require(not out['errors'] and out['resources_closed'],'All original CPU preflight phases closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for mode,expected in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        token=p.read(NS+'/'+mode+'_guard_token_v1.json');observed=p.read(NS+'/'+mode+'_guard_result_v1.json')
        descriptor=token['descriptor'];c.require(descriptor['owner_deadline_ns']-descriptor['owner_start_ns']==3600*10**9
            and observed['condition']==expected,'Actual production3600s shared timer and stop')
    c.require(paths['all_actual_small_GPU_read_paths_passed'] and paths['actual_binding_checks']==332
        and len(paths['denied_opens'])==13 and len(actual['denied_operations'])==5,'Actual current production IO replay and denials')
    # Confirm only seed/reference selection changed in the actual pullback body.
    original=(ROOT/'assets/current_native3_parameter_vjp_e546_v1.py').read_text('utf8')
    derived=(ROOT/'assets/case_native4_parameter_vjp_e556_v1.py').read_text('utf8')
    marker='    for name in names:\n'
    old_body=original[original.index(marker):].replace('native3_parameter_gradients.bin','native4_parameter_gradients.bin').replace('native3 violation scalar','native4 violation scalar')
    c.require(derived[derived.index(marker):]==old_body,'Actual full checkpoint/recompute/AD/export/restoration body unchanged')
    c.require("plan['case_specs'][case_index]" in derived and "z[label+'_cotangent']" in derived
        and "z[label+'_original_anchor_committed']" in derived,'Explicit own reference, own cotangent, own anchor')
    independent=p.save('independent_source_prefix_and_guard_readback_v1.json',dict(status='PASS_E556_CASE_BOUND_SOURCES_AND_ACTUAL_PREFIX_READBACK',
        prepared_plan_binding=ready['prepared_plan_binding'],exact_raw_product_samples_verified=4608,exact_shared_sum_samples_verified=256,
        independent_original_prefix_handle_facts=handle_facts,original_CPU_process_exit_facts=exits,
        actual_checkpoint_AD_restoration_body_unchanged=True,actual_3600s_timer_STOP_and_deadline_passed=True,
        actual_production_GPU_small_read_checks=332,actual_GPU_denials=13,actual_CPU_denials=5,
        new_GPU_calls=0,new_parameter_AD_calls=0,full_new_parameter_maps_not_yet_available=True))
    lines=['# E556：双案例参数回传与共享梯度复核执行器CPU准备', '',
        '**执行器已完成CPU预检：可在资源达标后运行一次Scott→Wayne顺序参数回传，随后联合复核共享参数梯度。本轮没有启动GPU或参数AD。**', '',
        '原执行器固定Wayne参考的索引已改为显式案例索引。每例从已准入双案例归档中选自己的余切、独立余切和原始锚点，使用自己的生成特征、种子及13数组参考。原checkpoint前向、完整20帧历史、一次pullback、552参数导出及源状态/RNG/对象/版本恢复的实际主体逐字保持。', '',
        '## 已完成的真实CPU检查', '',
        '- 两案例×三方向，共6项实际保存输出种子与JVP的精确二进制乘积重算通过；锚点与各自E521原参考一致。',
        '- 生产五图流式内核在真实历史参数图前262144坐标运行，读10MiB、关闭五原句柄。独立用原始字节和有理数复核4608个乘积及256个相加舍入分解。这里是历史数据算术预检，尚无新四条件参数梯度图，也未执行完整6.24GB扫描。',
        '- 实际GPU启动/末尾332项小文件读取通过，13条禁止输入均在读取前拒绝；两例GT和现有JVP捕获保持CPU专用。CPU流式边界的5项禁止操作拒绝，唯一输出归档独占创建与读回通过。',
        '- 跨进程生产3600秒共享时钟的STOP、截止测试通过；4个原CPU进程、Job及物理句柄均核验关闭。', '',
        '## 合成复核防止漏掉什么', '',
        '两次VJP必须使用相同552张参数名称、形状和156042224个坐标。每份梯度分别核对三个既有方向的伴随；合成梯度按同一坐标相加，不拼成两个参数块。流式记录两个范数、交叉项、实际Float64相加结果及TwoSum舍入余项，并核对完整范数恒等式和联合伴随。', '',
        '因此不会把两个独立范数都非零误当成合成梯度非零，也不会把逐案例相反投影的抵消误写成没有梯度。即便取得非零共享参数信息，仍不生成新方向、修正系数或有限参数点；完整质量与可行性尚未知。', '',
        '## 下一实际任务的固定范围', '',
        '| 阶段 | 工作上限 | 必须完成 |', '|---|---:|---|',
        '| Scott GPU | 1200秒 | 一次自身固定种子VJP，1600次原字段/网络 |',
        '| Wayne GPU | 1200秒 | 一次自身固定种子VJP，1600次原字段/网络 |',
        '| 联合CPU | 900秒 | 五图完整哈希、三方向逐例/联合伴随、合成与抵消复核 |',
        '| 共享owner | 3600秒 | 每次启动保留剩余全部工作和150秒清理余量 |', '',
        '实际资源门槛保持：空闲显存至少10240MiB、可用主存至少16GiB、磁盘至少16GiB。资源不达标时不消耗实际任务；不会关闭用户程序。两个新图合计2496675584字节，联合扫描五图共6241688960字节；额外合成图不必导出。GPU阶段仍有8GiB主存/6GiB已分配显存限制，联合CPU2GiB主存限制。', '',
        '历史单例耗时只作参考；本次两例实际成本、合成梯度范数及是否抵消均未测。尚未检查本次实时GPU资源，因此没有声称GPU已经启动或就绪。下一次继续可直接按资源门槛执行唯一命名E557，无需再次询问时长，不自动重试或追加批次。', '',
        '**本轮0GPU、0输出AD、0参数AD、0新方向/参数点/更新。质量仍Scott173/173、Wayne75/173，原全部科学保护及OR义务保持。**', '',
        '[CPU实际数值预检](CPU_actual_preflight_v1.json) · [生产GPU读取边界](CPU_actual_GPU_startup_and_postcheck_paths_v1.json) · [独立源码/原始前缀复核](independent_source_prefix_and_guard_readback_v1.json) · [唯一后续执行范围](next_two_case_parameter_VJP_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E556双案例参数回传执行器CPU预检通过**：显式自身种子/参考，真实6伴随、五图历史前缀及4608乘积/256舍入独立复核，'
        '332读取/13GPU拒绝、3600秒STOP/截止及4原资源闭；实际回传主体保持。0GPU/0AD，质量173/75保持。'
        '后续资源达标可直接唯一E557两VJP及共享稳定复核，不新方向/点/训练。见[执行准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E556双案例参数回传执行器CPU预检通过' not in raw.decode('utf8'),'Fresh E556 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-556 |' not in raw and raw.count(b'| E-555 |')==1,'Fresh E556 row')
    row=('| E-556 | 双例参数VJP及共享稳定复核准备 | 原回传主体、逐例绑定、五图/ThreeSum舍入与6伴随、真实IO/STOP | '
        '6真实配对/历史前缀4608乘积及256相加复核、332读取/13拒绝、4原资源闭；0GPU | [执行准备](../'+NS+'/result_summary_zh.md) | '
        '新VJP/合成范数及完整成本未测，前缀不作完整参数证据 | 资源达标直接唯一E557，不新方向/参数点/训练 |')
    row=row.replace('ThreeSum','TwoSum')
    path.write_bytes(raw.replace(b'| E-555 |',(row+nl).encode('utf8')+b'| E-555 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    source_paths=[SOURCE,p.SOURCE,'assets/build_e556_two_case_parameter_pipeline_v1.py',RUNTIME,TARGET,p.SUPPORT,
        'assets/case_native4_parameter_vjp_e556_v1.py','assets/shared_native4_parameter_review_e556_v1.py']
    diff=command(['git','diff','--check','--']+DOCS+source_paths);c.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['worker_bindings']:p.check(b)
    c.require(not (ROOT/'logs/e557_two_case_native4_parameter_vjp_20261020').exists(),'No actual GPU attempt during CPU preparation')
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).iterdir()) if x.is_file()]+DOCS+source_paths
    p.save('post_delivery_check_v1.json',dict(status='PASS_E556_TWO_CASE_PARAMETER_PIPELINE_CPU_PREPARATION_DELIVERED',
        bindings=[p.bind(x) for x in paths],independent_binding=independent,next_scope_binding=p.bind(NS+'/next_two_case_parameter_VJP_scope_v1.json'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,original_process_exit_facts=exits,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E556_DELIVERY',new_GPU_calls=0,new_AD_calls=0,ready_later_bounded_two_case_VJP=True,broken_links=0)))


if __name__=='__main__':main()
