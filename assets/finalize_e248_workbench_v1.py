"""Document the saved successful native run, then bind one actual workbench check."""
from pathlib import Path
import json,hashlib,os,sys
ROOT=Path(__file__).absolute().parents[1]
OP='logs/e248_parent_receipt_native_init_20261013'
NATIVE='logs/e247_native_entry_candidate_20261013'
RECORD='paper-workbench/records/2026-10-13-parent-receipt-native-init.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):
    raw=(ROOT/path).read_bytes();return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def save(name,value):
    path=ROOT/OP/name;raw=(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode('utf8')
    with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return bind(path.relative_to(ROOT).as_posix())
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();index=raw.index(b'\n')+1
    p.write_bytes(raw[:index]+b'\n'+text.encode('utf8')+b'\n'+raw[index:].lstrip(b'\r\n'))
def table_rows(path,rows):
    p=ROOT/path;raw=p.read_bytes();start=raw.index(b'|---');index=raw.index(b'\n',start)+1
    p.write_bytes(raw[:index]+rows.encode('utf8')+raw[index:])
def main():
    actual=json.loads((ROOT/OP/'actual_outcome_v1.json').read_bytes())
    native=json.loads((ROOT/NATIVE/'actual_outcome_v1.json').read_bytes())
    assert actual['status']=='PASS_BOUND_NATIVE_INIT_OPERATOR'
    assert native['status']=='PASS_NATIVE_MODEL_INIT_AND_CLEANUP'
    assert actual['native_saved_classification']['core_model_init_completion_saved'] is True
    assert actual['native_saved_classification']['core_owned_cleanup_saved'] is True
    init=native['worker_observations']['backend']['initialization']
    codec=json.loads((ROOT/NATIVE/'parent_receipt_v1.json').read_bytes())
    assert codec['schema']=='BOUND_PARENT_RECEIPT_ZLIB_V1'
    elapsed=native['outer_elapsed_seconds']
    brief=f"真实初始化及所属资源关闭整体PASS；outer {elapsed:.3f}秒，forward/更新0；encoder SHA不变，完整父回执无损保存。"
    if sys.argv[1:] == ['--documents']:
        p=ROOT/RECORD;assert not p.exists()
        body=f'''# 真实GPU模型零forward初始化及资源关闭整体通过

日期：2026-10-13；E-248；D-202；R-2026-10-13-091。

{brief} 操作器PASS_BOUND_NATIVE_INIT_OPERATOR，原Native PASS_NATIVE_MODEL_INIT_AND_CLEANUP，worker PASS_NATIVE_MODEL_INIT_WORKER。完整父回执实际发布/读取及原parent/worker完成复核均返回，原240/270/2秒期限未扩展。

原encoder SHA {init['encoder_state_hash_observed']} 与原目标完全一致；{init['parameters']['parameter_tensors']}个参数张量/{init['parameters']['parameter_elements']}元素，float32/cuda:0/eval，requires_grad=false且grad=None。完整模型初始/终态state hash、材料前后raw SHA复核通过；forward_calls={native['forward_calls']}、optimizer_updates={native['optimizer_updates']}。真实552参数模型和GPU初始化完成，无科学采样调用。

原父诊断JSON {codec['decoded_bytes']}字节，无损表示后实际文件{(ROOT/NATIVE/'parent_receipt_v1.json').stat().st_size}字节；原SHA {codec['decoded_sha256']}，读取时复核完整原字节及canonical JSON，诊断事件完整保留。原2MiB raw发布上限和已有4MiB消费者解码上限不变，不以扩大预算掩盖E246发布失败。

所属Job查询空且checked CloseHandle成功；worker QUERY和parent/outer原Popen句柄通过独立WaitForSingleObject、Handle.closed及INVALID_HANDLE/error6复核。原同两秒期限信号等待返回，关闭failure_facts为空；整体原回收完成证明通过。backend仅声明owned roots释放，不单独冒称外部CUDA allocator reclamation实测。

原件：[Native整体结果](../../{NATIVE}/actual_outcome_v1.json)、[worker完整结果](../../{NATIVE}/worker_done_v1.json)、[无损父回执](../../{NATIVE}/parent_receipt_v1.json)、[操作器实际结果](../../{OP}/actual_outcome_v1.json)。此前[E243测试迁移失败](2026-10-13-bounded-hash-budget.md)、[E245路径拒绝](2026-10-13-bounded-hash-native-init.md)、[E246父回执发布失败](2026-10-13-bounded-hash-native-init-r2.md)冻结保留，未升级旧状态。原82核心/76Native源图保持；正式正文和默认推理未改。

本轮作者自检，independent_review=false。原54+12兼容检查、五真实加载端、两真实操作器检查各按各代际一次执行；未新增模拟模型异常套件。当前工程入口已跑通，下一项为真实零更新GPU成本与梯度复核。25/50成本及完整reference尚无结果；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。初始化通过不等于论文方法已提升质量。
'''
        p.write_bytes(body.encode('utf8'))
        after_title('paper-workbench/tasks.md',f'> **2026-10-13 E248真实初始化修复完成**：{brief} 下一项真实零更新成本/梯度复核；quality未评估、训练NO_GO。见[R091](records/2026-10-13-parent-receipt-native-init.md)。\n\n- [x] P1 排查并修复重复hash检查、Windows终止信号竞争及父回执大小，完成一次真实GPU零forward模型初始化与资源关闭终态归档；工程PASS，非质量/训练准入。')
        records=[(248,202,91,'parent-receipt-native-init','真实初始化及回收整体PASS'),(247,201,90,'parent-receipt-codec','无损父回执codec；真实加载与54/12通过'),(246,200,89,'bounded-hash-native-init-r2','worker初始化和关闭通过；父回执发布整体FAIL'),(245,199,88,'bounded-hash-native-init','启动前规范路径拒绝；无Native资源'),(244,198,87,'bounded-hash-budget-r2','轻量hash预算及句柄等待CPU接线PASS'),(243,197,86,'bounded-hash-budget','原54中的旧fixture导入迁移遗漏；FAIL保留')]
        rows=''.join(f'| E-{e} | 真实初始化修复 | 原预算不变；作者自检 | {label} | [记录](records/2026-10-13-{slug}.md) | 工程证据；无质量/梯度主结论 | 训练NO_GO |\n' for e,d,r,slug,label in records)
        table_rows('paper-workbench/experiments.md',rows)
        rows=''.join(f'| R-2026-10-13-{r:03d} | 2026-10-13 | [{label}](2026-10-13-{slug}.md) | E-{e}；D-{d} | 作者自检，旧负结果不升级 |\n' for e,d,r,slug,label in records)
        table_rows('paper-workbench/records/README.md',rows)
        after_title('paper-workbench/decisions.md','\n'.join(f'## 2026-10-13 D-{d}：{label}\n\n'+(brief if e==248 else label)+'；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见'+f'[R{r:03d}](records/2026-10-13-{slug}.md)。\n' for e,d,r,slug,label in records))
        for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):
            after_title(path,f'> **2026-10-13 最新实测 E248**：{brief} 三处修复已真实验证；下一项零更新GPU成本/梯度复核，quality未评估，梯度0/2、训练NO_GO。见[当前记录]({RECORD})。')
        print(json.dumps(dict(documents_written=True,brief=brief),ensure_ascii=False));return
    assert sys.argv[1:] == ['--reviews']
    cli=json.loads((ROOT/'logs/e248_workbench_cli_raw_20261013.json').read_bytes())
    assert [row['exit_code'] for row in cli]==[0,0,1]
    p=ROOT/'paper-workbench/DASHBOARD.md';raw=p.read_bytes();target='下一项：真实零更新GPU成本与梯度复核；初始化入口及资源关闭已整体PASS，论文质量仍待验证。'
    after_title('paper-workbench/DASHBOARD.md',f'> **当前证据 E248**：{brief} {target} 见[R091](records/2026-10-13-parent-receipt-native-init.md)。')
    # Replace generator's stale first recommendation only, preserving its computed statistics.
    raw=p.read_text('utf8');import re
    raw=re.sub(r'(?m)^1\. .*$', '1. '+target,raw,count=1);p.write_bytes(raw.encode('utf8'))
    footer='\n\n工作台update/status/check --strict各一次，退出码0/0/1；实际stdout/stderr、Base64和SHA保留。strict现有缺致谢/开放任务不属于本次工程故障；正式正文未修改。八份最终文档绑定，作者自检明确非独立复核。\n'
    with (ROOT/RECORD).open('ab') as f:f.write(footer.encode('utf8'))
    ab=bind(OP+'/actual_outcome_v1.json');pb=bind(OP+'/protocol_v1.json');docs=[bind(path) for path in DOCS]
    save('actual_independent_review_v1.json',dict(status=actual['status'],author_is_reviewer=True,independent_review=False,blocking_findings=[],actual_binding=ab,protocol_binding=pb,review_kind='SELF_REVIEW_WITH_REAL_NATIVE_SUCCESS',model_completion_saved=True,owned_cleanup_saved=True))
    wb=save('workbench_check_v1.json',dict(status='BOUND_ACTUAL_WORKBENCH_COMMANDS',commands=cli,command_evidence_binding=bind('logs/e248_workbench_cli_raw_20261013.json'),documentation_bindings=docs,actual_binding=ab,protocol_binding=pb,independent_review=False))
    save('outcome_documentation_review_v1.json',dict(status='PASS_DOCUMENTED_NATIVE_INIT_OPERATOR_BOUNDARY',author_is_reviewer=True,independent_review=False,blocking_findings=[],actual_binding=ab,protocol_binding=pb,documentation_bindings=docs,workbench_binding=wb))
    print(json.dumps(dict(reviews_written=True,independent_review=False)))
if __name__=='__main__':main()
