"""Derive the delivery reader for the strict version, without changing runtime."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'assets/finalize_e531_common_anchor_direction00_v1.py'
target=ROOT/'assets/finalize_e534_strict_common_anchor_direction00_v1.py'
text=source.read_text('utf8')
text=text.replace('from assets import common_anchor_runtime_e530_v1 as p','from assets import strict_common_anchor_runtime_e533_v1 as p')
text=text.replace('finalize_e531_common_anchor_direction00_v1.py','finalize_e534_strict_common_anchor_direction00_v1.py')
text=text.replace('E531','E534').replace('E-531','E-534').replace('E-530','E-533')
before="    for b in plan['worker_bindings']:p.binding_check(b)"
after="""    for b in plan['worker_bindings']:p.binding_check(b)
    from assets.gpu_read_manifest_e532_v1 import partition
    split=partition(plan)
    p.c.require(plan['GPU_read_policy']=='INSTALL_DENIED_AUDIT_IN_ARM_BEFORE_SCIENTIFIC_BINDINGS_GPU_HASH_ALLOWED_ONLY_CPU_PARENT_FULL_BEFORE_AFTER', 'Strict E534 file policy')
    p.c.require({b['path'] for b in plan['parent_integrity_bindings']}=={b['path'] for b in split['CPU_parent_before_after_integrity_bindings']}, 'All parent CPU integrity inputs preserved')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)"""
assert text.count(before)==1;text=text.replace(before,after,1)
text=text.replace("'同一固定E521参数、同一既有方向0的两次完整历史JVP已完成", "'同一固定E521参数、同一既有方向0的两次完整历史JVP已完成")
before="    inputs=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]"
after="""    if complete:
        p.save('strict_input_boundary_execution_receipt_v1.json',dict(status='COMPLETE_STRICT_INPUT_BOUNDARY_TWO_CASE_ATTEMPT',
            execution_plan_binding=bind(p.NS+'/execution_plan_v1.json'),independent_binding=out['independent_binding'],
            audit_installed_before_scientific_GPU_hashes=True,CPU_only_integrity_inputs=split['CPU_only_bindings'],
            GPU_postcheck_contains_no_denied_input=True,CPU_parent_integrity_before_after_each_GPU=True,
            all_four_phases_completed=True,old_E531_STOP_not_overwritten=True))
    inputs=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]"""
assert text.count(before)==1;text=text.replace(before,after,1)
before="    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\\n') as f:f.write('\\n'.join(report))"
after="""    report += ['本次使用E533严格读取边界：在GPU科学输入哈希之前安装隔离审计，GPU仅校验允许文件；评分GT和旧输出完整性由父CPU在各GPU阶段前后检查。原E531停止及其Scott数值捕获记录保持，不由本次结果改写。', '']
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\\n') as f:f.write('\\n'.join(report))"""
assert text.count(before)==1;text=text.replace(before,after,1)
compile(text,str(target),'exec')
with target.open('x',encoding='utf8',newline='\n') as f:f.write(text)
print('Prepared strict-version outcome delivery reader')
