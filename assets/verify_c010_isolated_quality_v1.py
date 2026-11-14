"""New case routing/barrier checks and two real CPU-only owned case processes.

No tensor/model/label imports. Synthetic cases can never satisfy production
case results; no old scoring, Adam, graph or single-case performance suites.
"""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_isolated_quality_v1 as R
from utils import c010_isolated_quality_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,make_token,WindowsJob,supervise_stage,python_command,await_release,Identity
from utils.c010_ce_live_outputs import LiveResourceGuard


def fixture_worker(protocol,path,sha):
    p=C.load(protocol);token=await_release(path,sha,'worker');parent=C.read(token['parent_token_binding']['path']);C.check_case_token(p,token,parent)
    require('torch' not in sys.modules and not p['execution_enabled'],'Only disabled metadata fixture execution')
    bounded_json(Path(token['output_dir'])/'worker_result_v1.json',dict(schema='synthetic_case_route_fixture_v1',origin='synthetic_fixture',case_index=token['case_index'],
        scheme=p['cases'][token['case_index']]['scheme'],fields=0,AD=0,updates=0,labels_read=0,nonce=token['nonce'],global_attempt_nonce=parent['nonce']))


def checks(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False);results=[]
    protocol=out/'disabled_fixture_protocol_v1.json';p=R.build_protocol(protocol);bounded_json(protocol,p);C.load(protocol)
    require('torch' not in sys.modules,'Model-free test process')
    def budget():require(time.monotonic()-started<45,'New CPU flow test absolute cap')
    def expect_reject(name,fn):
        budget()
        try:fn()
        except (ValueError,FileNotFoundError):results.append(dict(name=name,rejected=True));return
        raise ValueError('Unexpected acceptance: '+name)
    expect_reject('disabled_before_scope_or_process',lambda:C.admit(p,None))
    with patch.object(R.subprocess,'run',return_value=SimpleNamespace(stdout=str((p['limits']['minimum_free_GPU_bytes']>>20)-1))):
        expect_reject('original_GPU_floor_before_scope_consumption',lambda:R.preflight(p))
    require([t['scheme'] for t in p['cases']]==[C.OLD.SCHEMES[0]]*16+[C.OLD.SCHEMES[1]]*16 and [t['case_index'] for t in p['cases']]==list(range(16))*2,'Original ordered U16/W16 routing')
    results.append(dict(name='original32_scheme_and_condition_routes',passed=True))
    root=out/'owned_routing';root.mkdir();scope=out/'synthetic_scope.json';bounded_json(scope,dict(origin='synthetic_fixture',training=False,quality=False))
    parent=make_token(root,dict(protocol_sha256=C.digest(p),limits=p['limits']));parent.update(protocol_file=str(protocol),launch_scope=file_binding(scope));bounded_json(root/'owner_token_v1.json',parent)
    good=C.case_token(p,parent,16,'1'*48,time.monotonic());C.check_case_token(p,good,parent)
    require(good['worker_deadline']<=parent['worker_deadline'] and good['worker_deadline']<=good['case_started_monotonic']+330,'Shared and tighter case deadline')
    results.append(dict(name='one_time_origin_and_tighter_case_deadline',passed=True))
    for name,changes in (
        ('extended_case_deadline',dict(worker_deadline=good['worker_deadline']+1)),
        ('different_owner',dict(owner=dict(pid=1,created=1))),
        ('escaped_case_control_path',dict(output_dir=str(out/'foreign_control'))),
        ('case_index_bool',dict(case_index=True)),
        ('global_nonce_reused',dict(nonce=parent['nonce'])),
        ('case_scope_swapped',dict(launch_scope={})),
        ('time_origin_reset',dict(start=parent['start']+1)),
    ):
        changed=copy.deepcopy(good);changed.update(changes);expect_reject(name,lambda changed=changed:C.check_case_token(p,changed,parent))
    # Only the new all-exit barrier is mocked; the established numerical/raw
    # validator is not rerun, and synthetic rows never reach a label consumer.
    captures=[dict(index=i,origin='synthetic_fixture') for i in range(32)]
    proofs=[dict(index=i,case_nonce=f'{i+1:048x}',child=dict(pid=10000+i,created=i+1),bindings=[]) for i in range(32)]
    index=dict(cases=captures);generation=dict(graph_captures=1088,warmup_block_forwards=3264,graph_replay_requests=870400)
    exits=dict(schema='c010_isolated_quality_exit_index_v1',protocol_sha256=C.digest(p),attempt_nonce=parent['nonce'],cases=proofs)
    def barrier_fixture(exits_value=exits,generation_value=generation,bad_accept=None):
        values={'capture_index_v1.json':index,'worker_result_v1.json':generation_value,'case_exit_index_v1.json':exits_value}
        def accepted(p,t,i):
            if i==bad_accept:raise ValueError('Synthetic failure in case exit')
            return captures[i],proofs[i],{}
        with patch.object(C,'read',lambda path:values[Path(path).name]),patch.object(C.OLD,'index_check',lambda *a:None),patch.object(C,'check_case_exit',accepted):
            return C.label_barrier(p,parent,root)
    require(barrier_fixture()==(index,generation),'All32 synthetic exit proofs in new barrier')
    results.append(dict(name='new32_exit_barrier_metadata_only',passed=True))
    missing=copy.deepcopy(exits);missing['cases'].pop();expect_reject('missing_exit_blocks_labels',lambda:barrier_fixture(missing))
    wrongschema=copy.deepcopy(exits);wrongschema['schema']='wrong';expect_reject('wrong_exit_schema_blocks_labels',lambda:barrier_fixture(wrongschema))
    duplicate=copy.deepcopy(exits);duplicate['cases'][31]['case_nonce']=duplicate['cases'][0]['case_nonce'];expect_reject('duplicate_nonce_blocks_labels',lambda:barrier_fixture(duplicate))
    reused=copy.deepcopy(exits);reused['cases'][31]['child']=reused['cases'][0]['child'];expect_reject('reused_process_identity_blocks_labels',lambda:barrier_fixture(reused))
    swapped=copy.deepcopy(exits);swapped['cases'][16]['bindings']=[dict(sha256='wrong')];expect_reject('exit_proof_bytes_swapped',lambda:barrier_fixture(swapped))
    counts=copy.deepcopy(generation);counts['graph_captures']=1087;expect_reject('incomplete_graph_counts',lambda:barrier_fixture(generation_value=counts))
    expect_reject('case_failure_at_W_boundary',lambda:barrier_fixture(bad_accept=16))
    counts=R.failed_field_accounting(out,3)
    require(counts==dict(attempted_fields_exact=None,attempted_fields_lower_bound=4800,attempted_fields_upper_bound=6400),'Unknown partial fields stay an interval')
    results.append(dict(name='native_exit_keeps_partial_count_unknown',passed=True))
    partial=out/'partial_counts';(partial/'control_03').mkdir(parents=True);bounded_json(partial/'control_03/worker_result_v1.json',dict(attempted_fields=17))
    require(R.failed_field_accounting(partial,3)['attempted_fields_exact']==4817,'Durable partial count is used')
    results.append(dict(name='durable_partial_count_preserved',passed=True))
    from assets import run_c010_x2_quality_v1 as OriginalQuality
    from utils.c010_es_bound_inputs import BoundInputs
    trace=out/'label_trace_fixture';trace.mkdir()
    def fake_score(*a):
        BoundInputs.development_label(None,{'fixture':0});BoundInputs.development_label(None,{'fixture':1})
    with patch.object(OriginalQuality,'score',fake_score),patch.object(BoundInputs,'development_label',side_effect=[{},ValueError('synthetic read failure')]):
        expect_reject('label_failure_trace_is_durable',lambda:R.original_score(p,parent,trace,budget))
    traced=C.read(trace/'scorer_status_v1.json')
    require(traced['development_label_read_attempts']==2 and traced['completed_label_payload_reads']==1 and traced['development_label_payload_reads'] is None,'Failed payload read is not fabricated as exact zero')
    results.append(dict(name='failed_label_payload_count_stays_unknown',passed=True))
    # New control folders/nonces are exercised with two real serial processes;
    # the normal GPU stage is disabled, and these return only synthetic JSON.
    job=WindowsJob(parent['job_name']);guard=LiveResourceGuard(parent,job);owned=[]
    class CheckGuard:
        def sample(self,*a,**kw):budget();return guard.sample('worker_deadline')
        @property
        def peak_RSS(self):return guard.peak_RSS
    try:
        for i in (0,16):
            control=root/f'control_{i:02d}';control.mkdir();ct=C.case_token(p,parent,i,f'{i+100:048x}',time.monotonic());path=control/'owner_token_v1.json';bounded_json(path,ct)
            command=python_command(__file__,['--fixture-worker','--protocol',str(protocol),'--token',str(path),'--token-sha',file_binding(path)['sha256']],venv_root=ROOT/'.venv')
            supervise_stage(command,'worker',ct,path,job,cwd=ROOT,guard=CheckGuard())
            row=C.read(control/'worker_result_v1.json');receipt=C.read(control/'worker_owner_receipt_v1.json')
            require(row['case_index']==i and row['scheme']==p['cases'][i]['scheme'] and row['origin']=='synthetic_fixture' and row['fields']==0
                and receipt['return_code']==0 and not job.members() and not Identity(**receipt['child']).alive(),'New serial U/W token route and exact process exit')
            owned.append(receipt['child'])
            bounded_json(control/'worker_exit_ready_v2.json',{});bounded_json(control/'decoder_graph_receipt_v1.json',{})
            expect_reject('synthetic_worker_cannot_be_quality_'+str(i),lambda i=i:C.check_case_exit(p,parent,i))
    finally:
        if job.members():job.terminate()
        require(not job.members(),'No new fixture process left');job.close()
    require(len({(x['pid'],x['created']) for x in owned})==2 and 'torch' not in sys.modules,'Two independent CPU-only case processes')
    results.append(dict(name='two_real_new_case_control_processes_closed',passed=True));budget()
    r=dict(status='ISOLATED_QUALITY_NEW_CPU_CONTROLS_PASS_NOT_QUALITY',checks=len(results),results=results,real_CPU_fixture_processes=2,all_fixture_processes_exited=True,
        real_parent_fields=0,AD=0,optimizer_instances=0,updates=0,label_payload_reads=0,old_suites_rerun=False,actual_quality_runtime_validated=False,
        elapsed_seconds=time.monotonic()-started,source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_isolated_quality_contract_v1.py'),file_binding(ROOT/'assets/run_c010_isolated_quality_v1.py')],queued_actions=[])
    bounded_json(out/'CPU_check_v1.json',r);print(dict(status=r['status'],checks=r['checks'],elapsed_seconds=r['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--checks',action='store_true');g.add_argument('--fixture-worker',action='store_true')
    for n in ('out','protocol','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.checks:checks(a.out)
    else:fixture_worker(a.protocol,a.token,a.token_sha)
