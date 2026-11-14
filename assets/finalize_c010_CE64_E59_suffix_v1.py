"""One E-only recovery post-run publication; no training launch or retry.

Wait for the exact existing owner to exit. Publish its completed or incomplete
result once. Update only workbench files whose entire captured bytes still match.
"""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def read(path):return json.loads(Path(path).read_text('utf8'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--plan-sha',required=True);a=p.parse_args()
    require(file_binding(a.plan)['sha256']==a.plan_sha,'Exact single postrun publication plan')
    plan=read(a.plan);folder=Path(plan['run_root']);root=folder/'actual_run'
    token=read(root/'owner_token_v1.json');require(plan['owner']==token['owner'],'Existing original owner only')
    require(file_binding(Path(__file__))==plan['finalizer_binding']
        and file_binding(ROOT/'assets/summarize_c010_CE64_E59_suffix_v1.py')==plan['summary_reader_binding'],'Frozen postrun readers')
    bounded_json(folder/'automatic_finalizer_started_v1.json',dict(status='WAITING_FOR_EXACT_EXISTING_OWNER_EXIT',
        identity=Identity.observe(os.getpid()).__dict__,owner=token['owner'],new_training_starts=0,
        new_AD=0,new_updates=0,automatic_retry=False,deadline=token['owner_deadline']+120))
    failure=None;written=[];skipped=[]
    try:
        while Identity(**token['owner']).alive():
            require(time.monotonic()<token['owner_deadline']+120,'Postrun waiter ends after original deadline and cleanup grace')
            time.sleep(10)
        require((root/'lifecycle_v1.json').exists(),'Original owner lifecycle required')
        require(not (folder/'postrun_summary_v1.json').exists(),'One summary publication only')
        child=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'assets/summarize_c010_CE64_E59_suffix_v1.py'),
            '--run-root',str(folder)],cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf8',timeout=30,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        bounded_json(folder/'automatic_summary_receipt_v1.json',dict(return_code=child.returncode,
            stdout=child.stdout[-12000:],stderr=child.stderr[-12000:],new_training_starts=0,automatic_retry=False))
        require(child.returncode==0,'Single summary reader failed; no retry')
        summary=read(folder/'postrun_summary_v1.json');complete=summary['status'].startswith('SINGLE_E59_SUFFIX_COMPLETE_')
        if complete:
            gates='，'.join(f+': '+summary['recipes'][f]['gate'] for f in ('C','E'))
            statement='本次E59→64五步续接及旧C64合并32例评价已结束；'+gates+'。结果不构成收敛或根因定论。'
            counts='本次新E62432场、5次更新；旧C51488场/32更新、停止的E前缀已确认129600场/27更新分别保留。三次尝试新增更新合计64，两组绝对步号均64；已确认场数下界243520，旧E60中断的额外场数未知。'
        else:
            statement='本次E59五步续接未完整完成，已停止，不自动重试或扩步；旧C64与E59前缀保留，不能将未完成运行当作完整配对质量结果。'
            checkpoint=summary['last_checkpoint_only'].get('last_checkpoint') or {}
            counts='最后完整journal检查点：'+json.dumps({k:checkpoint.get(k) for k in ('fields','AD_completed','updates','absolute_steps','pending_AD','pending_update')},ensure_ascii=False)+'。未落盘工作仍可能不确定。'
        note=ROOT/'paper-workbench/records/2026-10-27-c010-E59-suffix-result.md'
        require(not note.exists(),'Exclusive result note')
        text='# C-010：E59五步续接与旧C64合并评价结果\n\n**'+statement+'**\n\n'+counts+'\n\n'
        text+='资源关闭回执：`'+str(summary['resources_closed'])+'`；owner耗时约'+str(round(summary['owner_seconds'],1))+'秒。\n\n'
        text+='[本次机读摘要](../../'+str((folder/'postrun_summary_v1.json').relative_to(ROOT)).replace('\\','/')+')；[本次范围](2026-10-27-c010-E59-suffix-run.md)。\n\n'
        if complete:
            for f in ('C','E'):
                d=summary['recipes'][f]
                text+='## '+f+'\n\n原E9局部回退项'+str(d['vs_E9']['regression_count'])+'；相对自身32步回退项'+str(d['vs_own32']['regression_count'])+'。\n\n'
                text+='| 原核心指标 | 相对E9变化 | 相对自身32步变化 |\n|---|---:|---:|\n'
                for x,y in zip(d['vs_E9']['core'],d['vs_own32']['core']):
                    require(x['metric']==y['metric'],'Same original core order')
                    fmt=lambda v:'未定义' if v['baseline']==0 else format((v['candidate']/v['baseline']-1)*100,'.6f')+'%'
                    text+='| '+x['metric']+' | '+fmt(x)+' | '+fmt(y)+' |\n'
                text+='\n物理纠正rho：'+json.dumps({s:v['rho'] for s,v in d['physical_jerk_correction'].items()},ensure_ascii=False)+'；固定开发配对ES变化：'+str(d['development_pair_ES']['relative_delta'])+'。\n\n'
            text+='E64相对C64：局部回退项'+str(summary['E64_vs_C64']['regression_count'])+'；固定平均ES差'+str(summary['mean_ES_E64_minus_C64'])+'。有限E增量支持标志：`'+str(summary['finite_E_incremental_support'])+'`。\n\n'
        else:text+='停止原因：`'+json.dumps(summary.get('failure'),ensure_ascii=False)+'`。\n\n'
        text+='保持默认推理；没有自动重试、扩步或后续模型队列。原定评分只覆盖固定开发样本，只有完整评分回执才构成开发结果，不是独立确认。\n'
        with note.open('x',encoding='utf8',newline='\n') as stream:stream.write(text)
        written.append(str(note))
        for item in plan['workbench_files']:
            path=Path(item['binding']['path'])
            if not path.exists() or file_binding(path)!=item['binding']:
                skipped.append(dict(path=str(path),reason='Current bytes changed; preserve later edits'));continue
            body=path.read_text('utf8');needle=item['replace_line']
            require(body.count(needle)==1,'Exact own run paragraph replacement only')
            link='[本次执行结果]('+item['result_link']+')'
            finished_date=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d')
            replacement=('> ' if item.get('quote') else '')+'**'+finished_date+' C-010单次E59五步续接已结束。** '+statement+' '+link
            if item.get('preserve_original'):
                replacement+='\n\n启动时记录：'+needle
            body=body.replace(needle,replacement,1)
            if path.name=='C010_CURRENT.md':
                body=body.replace('更新：2026-10-27。此页是当前决定入口；','更新：'+finished_date+'。此页是当前决定入口；',1)
            body=body.replace('上述唯一获确认的学习运行执行中，没有其他模型任务队列；结束后按冻结评价和停止边界处理，不自动追加批次。',
                '上述唯一获确认的学习运行已结束，没有其他模型任务队列；按冻结停止边界处理，不自动追加批次。')
            temp=path.with_name(path.name+'.CE64_finalizer_'+str(os.getpid())+'.tmp')
            try:
                with temp.open('x',encoding='utf8',newline='\n') as stream:stream.write(body)
                require(file_binding(path)==item['binding'],'Preserve concurrent later edit before replacement')
                os.replace(temp,path)
            finally:
                if temp.exists():temp.unlink()
            written.append(str(path))
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    bounded_json(folder/'automatic_finalization_result_v1.json',dict(status='POSTRUN_PUBLICATION_COMPLETE' if failure is None else 'POSTRUN_PUBLICATION_STOP_NO_RETRY',
        failure=failure,workbench_written=written,workbench_later_edits_preserved=skipped,
        new_training_starts=0,new_AD=0,new_optimizer_updates=0,automatic_retry=False,queued_actions=[],
        summary_binding=file_binding(folder/'postrun_summary_v1.json') if (folder/'postrun_summary_v1.json').exists() else None))
    print('POSTRUN_PUBLICATION_COMPLETE' if failure is None else 'POSTRUN_PUBLICATION_STOP_NO_RETRY',flush=True)
    if failure is not None:raise SystemExit(1)


if __name__=='__main__':main()
