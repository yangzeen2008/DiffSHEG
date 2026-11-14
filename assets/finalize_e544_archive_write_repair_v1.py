"""Deliver the preserved E543 stop and real CPU-only E544 boundary repair."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e544_archive_write_repair_v1 as r
from assets.audit_e273_single_real_field_precision_v1 import not_live
c=r.c
SOURCE='assets/finalize_e544_archive_write_repair_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    c.framework_free();complete=r.read(r.NS+'/CPU_repair_completion_v1.json')
    old_plan=r.read(r.OLD+'/CPU_plan_v1.json')
    for b in old_plan['input_bindings']:r.check(b)
    for b in (complete['independent_binding'],complete['next_scope_binding']):r.check(b)
    ready=r.read(complete['independent_binding']['path']);test=r.read(ready['actual_archive_test_binding']['path'])
    c.require(test['original_inputs_unchanged'] and test['CPU_output_AD_calls']==0 and len(test['actual_blocked_opens'])==3,'Real archive operations passed without new AD')
    r.check(test['real_written_archive_binding'])
    facts=[]
    for namespace in (r.OLD,r.NS):
        out=r.read(namespace+'/CPU_owned_outcome_v1.json');c.require(out['resources_closed'] and r.p.closed(out['owned_cleanup']),'Every original CPU task resources closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];facts.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    pre=r.read(r.OLD+'/pre_AD_actual_native3_values_and_six_pairings_v1.json')
    c.require(len(pre['value_checks'])==3 and len(pre['independent_native_JVP_pairs'])==6 and pre['CPU_output_AD_calls']==0,'Only durable original pre-AD evidence admitted')
    c.require(ready['mathematical_worker_tail_AST_unchanged'] and not (ROOT/'logs/e545_current_Wayne_native3_output_cotangent_20261020').exists(),'Numerical work unchanged and no output AD retry')
    old_report=['# E543：真实输出导数任务在归档写入处停止', '',
        '**本次任务没有完成，完整输出导数未保存、不准入为后续参数回传输入。** 原停止、stderr和资源记录保持。', '',
        '已保存的前置检查包括三项真实原生值和六个独立解析余切/JVP配对，均使用当前Wayne E521数据。随后实际代码路径执行了一次CPU输出叶求导，并在创建新NPZ归档时被只允许四个输入归档的审计规则阻止。缺完整数组和最终回执，不能将已执行路径写成完整数值准入。', '',
        '根因是我将输出写入也按只读输入清单拦截。没有加载网络、参数回传、GPU、新参数点或训练。原CPU进程、Job和句柄关闭。', '',
        '[原停止stderr](CPU_stderr.txt) · [原资源关闭](CPU_owned_outcome_v1.json) · [已保存前置检查](pre_AD_actual_native3_values_and_six_pairings_v1.json)', '',
        '[后续仅CPU读写边界修复](../e544_CPU_archive_boundary_repair_20261020/result_summary_zh.md)', '']
    with (ROOT/r.OLD/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(old_report))
    report=['# E544：CPU导数归档读写边界修复验收', '',
        '**修复已通过真实文件读写检查；本轮没有重新求导，完整导数仍未准入。** 现有数学计算、数值限及原E543停止均保持。', '',
        '生产规则明确区分：四个科学输入只读；当前阶段唯一指定的新NPZ只允许独占创建一次，并允许其后完整性哈希与读回；参数图/检查点始终禁止读取。没有开放任意科学文件或目录。', '',
        '真实隔离CPU子进程已读取并校验四个原输入，使用原已保存三项指标值写出新NPZ、完整性校验并用NumPy读回。实际尝试改写输入、再次创建输出和读取参数图，三次均在任何字节操作前被拒绝；输入SHA前后相同。测试进程、Job、物理句柄已关闭。', '',
        '新命名E545 CPU执行器只替换归档审计；从平台缓存导入开始的全部原生/独立解析/一次输出AD/坐标/配对/保存计算AST与E543完全相同，输出几何源码及全部原限值未变。原已执行AD未被静默重跑，前置值/配对记录仅明确复用为历史证据。', '',
        '下一次继续可运行唯一E545 CPU任务：至多一次真实输出叶AD，保存完整当前native3输出余切并复核11520坐标、三项原生值和两份当前JVP；不加载模型、不参数AD、不GPU、不生成方向或新参数点。无需重新询问时间授权。', '',
        '[原停止与证据边界](original_E543_stop_and_evidence_boundary_v1.json) · [真实生产归档测试](actual_production_archive_boundary_review_v1.json) · [独立修复验收](independent_archive_boundary_repair_preflight_v1.json) · [唯一后续CPU范围](next_named_current_native3_CPU_scope_v1.json)', '']
    with (ROOT/r.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E543归档停止已保留，E544读写修复CPU验收通过**：一次输出AD后写新NPZ被误拦，完整余切未保存/未准入。'
        '新生产规则四输入只读、唯一输出独占写/哈希/读回均实测通过，三种禁止操作读写前拒绝；原数值AST/限值不变，原资源闭，本轮0AD重试/0GPU。'
        '下一继续可运行唯一E545 CPU完整导数任务。见[修复记录](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E543归档停止已保留，E544读写修复CPU验收通过' not in raw.decode('utf8'),'Fresh stop/repair publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+r.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-543 |' not in raw and b'| E-544 |' not in raw and raw.count(b'| E-542 |')==1,'Fresh two attempt rows')
    rows=('| E-544 | CPU归档边界独占输出修复 | 四实际输入只读、唯一输出写/校验/读回、原数值AST不变 | 真实文件检查通过、原资源闭；0AD重试/0GPU | [修复记录](../'+r.NS+'/result_summary_zh.md) | 完整余切仍未准入 | 下一继续可运行唯一E545 CPU输出导数任务 |'+nl+
        '| E-543 | 当前native3 CPU输出导数尝试 | 当前26原始数组/3值/6解析JVP配对，一次输出AD | STOP：写新NPZ被输入白名单误拦，完整余切未保存；资源闭 | [原停止](../'+r.OLD+'/result_summary_zh.md) | 未完成，不能当完整输出/参数梯度 | 原停止保留，E544仅CPU修复不自动重跑AD |'+nl)
    path.write_bytes(raw.replace(b'| E-542 |',rows.encode('utf8')+b'| E-542 |',1))
    def command(args):
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(result.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);c.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in old_plan['input_bindings']:r.check(b)
    old_paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/r.OLD).rglob('*')) if x.is_file()]+['assets/prepare_e543_current_native3_cotangent_v1.py','assets/native3_output_geometry_e543_v1.py']
    p=r.p
    p.c.require(not (ROOT/r.OLD/'post_delivery_check_v1.json').exists(),'Fresh immutable original-stop delivery')
    pth=ROOT/r.OLD/'post_delivery_check_v1.json'
    with pth.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(status='DELIVERED_E543_STOP_FULL_OUTPUT_NOT_ADMITTED',bindings=[r.bind(x) for x in old_paths],
            original_process_exit_fact=facts[0],CPU_output_AD_reached_once_by_execution_path=True,complete_output_saved=False,
            output_seed_admitted=False,new_GPU_calls=0,new_parameter_points=0),f,sort_keys=True,separators=(',',':'));f.write('\n')
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/r.NS).rglob('*')) if x.is_file()]+[r.SOURCE,r.POLICY,r.TARGET,SOURCE]+DOCS
    r.save('post_delivery_check_v1.json',dict(status='PASS_E544_ACTUAL_ARCHIVE_BOUNDARY_CPU_REPAIR_DELIVERED',bindings=[r.bind(x) for x in paths],
        independent_binding=complete['independent_binding'],next_scope_binding=complete['next_scope_binding'],original_process_exit_facts=facts,
        original_E543_stop_preserved=True,full_cotangent_still_not_admitted=True,new_output_AD_calls=0,new_parameter_AD_calls=0,new_GPU_calls=0,
        new_parameter_points=0,new_directions=0,optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E543_STOP_AND_E544_CPU_REPAIR_DELIVERY',full_cotangent_admitted=False,new_AD_calls_in_repair=0,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
