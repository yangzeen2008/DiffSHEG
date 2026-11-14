"""Independent metadata readback and operational publication for E536."""
from pathlib import Path
import json, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e536_common_anchor_information_v1 as d
e=d.e
SOURCE='assets/finalize_e536_common_anchor_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    complete=e.read(d.NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['inventory_binding'],complete['design_binding']]:e.check(b)
    e.require(complete['status']=='COMPLETE_E536_INFORMATION_DESIGN' and complete['CPU_seconds']<90
        and not complete['framework_imported'] and not complete['large_parameter_material_read'],'Actual metadata-only CPU design')
    old=e.read(d.PREV+'/post_delivery_check_v1.json')
    for b in old['bindings']:
        if b['path'].startswith(d.PREV+'/'):e.check(b)
    inventory=e.read(complete['inventory_binding']['path']);design=e.read(complete['design_binding']['path'])
    plan=e.read(e.PREV+'/execution_plan_v1.json');catalog=e.read(plan['direction_catalog_binding']['path'])
    expected_cells=[]
    for row,original in zip(inventory['directions'],catalog['directions']):
        e.require(row['index']==original['index'] and row['existing_raw_gradient']==original['raw_gradient']
            and row['direction_sign']==original['direction_sign'] and row['raw_normalizer']==original['raw_normalizer']
            and d.identity(ROOT/row['existing_raw_gradient']['binding']['path'])==row['existing_raw_gradient']['identity'],'Unchanged existing direction metadata')
        protocol=e.read(row['historical_protocol_binding']['path'])
        e.require(row['historical_JVP_anchor']==protocol['temporary_anchor_hash']
            =='d052486459429a0334542821d57434c66de68c5800311fcddf42bb2b1b259aaa','All historical23 JVPs at original E346')
        for case in row['cases']:
            if row['index']==0:
                e.check(case['response_binding'])
                r=e.read(case['response_binding']['path'])
                e.require(r['case_id']==case['case_id'] and case['status']=='ADMITTED_COMMON_E521_RESPONSE','Two existing real case responses')
            else:e.require(case['response_binding'] is None and case['status']=='MISSING_IN_FROZEN_BOUND_EVIDENCE','No invented response')
            expected_cells.append(case)
    e.require(len(inventory['directions'])==23 and len(expected_cells)==46
        and sum(r['response_binding'] is not None for r in expected_cells)==2 and inventory['missing_cells']==44,'Exact bounded inventory')
    selected=design['selected_existing_direction']
    e.require(selected==inventory['directions'][1] and selected['index']==1
        and not design['automatic_GPU_execution'] and design['maximum_new_parameter_JVPs']==2
        and design['maximum_new_parameter_points']==0 and design['maximum_new_direction_vectors']==0,'One additional existing direction pair only')
    required=dict(native_metrics=346,canonical_regions=84,floor_links=2880,physical_sides=23940,
        Scott_stricter_local_caps=2,OR_groups=14,OR_alternatives=27360,OR_witness_selected=False,scientific_tolerance=0)
    e.require(design['full_protection']==required and design['current_failed_floor']['minus_slack_derivative']<0,'Complete protections and adverse floor response retained')
    scope=e.read(d.NS+'/next_CPU_direction01_adapter_preparation_scope_v1.json')
    e.require(not scope['automatic_GPU_execution'] and scope['new_GPU_calls']==scope['new_coefficients']==0,'Next CPU preparation only')
    independent=d.save('independent_information_inventory_readback_v1.json',dict(status='PASS_E536_METADATA_INFORMATION_READBACK',
        inventory_binding=complete['inventory_binding'],design_binding=complete['design_binding'],admitted_cells=2,missing_bound_cells=44,
        selected_index=1,all23_historical_anchors_are_E346=True,old_E470_is_not_current=True,parameter_material_content_not_rehashed=True,
        original_E535_artifacts_unchanged=True,not_a_claim_of_required44_measurements=True,not_a_second_column_independence_proof=True))
    notice=('> **2026-10-20 E536下一列信息需求已固定**：现有23方向×2案例的绑定证据仅方向0具备两格同E521响应；'
        '旧E346/E470响应不能移植。下一按原目录最小缺失编号补方向1双例，不重跑方向0、不展开44格。'
        '本轮0GPU，下一仅CPU适配与预检；未求解/选步长。见[信息需求](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E536下一列信息需求已固定' not in raw.decode('utf8'),'Fresh E536 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+d.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-536 |' not in raw and raw.count(b'| E-535 |')==1,'Fresh experiment row')
    row=('| E-536 | 下一列同E521信息需求 | 23方向/2例元数据与原参数点身份，现有响应2/46格 | '
        '下一最小缺失编号1双例；旧响应不转移；0GPU | [信息设计](../'+d.NS+'/result_summary_zh.md) | '
        '44缺失不是执行要求；第二列独立性/效益未知 | 下一CPU方向1适配、真实历史捕获复核与严格预检，无自动GPU/求解 |')
    path.write_bytes(raw.replace(b'| E-535 |',(row+nl).encode('utf8')+b'| E-535 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in complete['input_bindings']:e.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/d.NS).rglob('*')) if x.is_file()]+[d.SOURCE,SOURCE]+DOCS
    d.save('post_delivery_check_v1.json',dict(status='PASS_E536_INFORMATION_DESIGN_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=independent,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
        original_E535_artifacts_unchanged=True,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,next_work='CPU direction01 adapter and strict execution preparation'))
    print(json.dumps(dict(status='PASS_E536_DELIVERY',selected_direction=1,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
