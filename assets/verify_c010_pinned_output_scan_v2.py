"""New Windows census equivalence, race/failure boundaries and real FS timing.

No model, GPU, AD, optimizer, training or new child lifecycle suite. Junctions
and rename tests are confined to this fresh test directory and cleaned locally.
"""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import asdict
from pathlib import Path
import os
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_pinned_output_scan_v2 as NEW
from utils import c010_ce_live_outputs as OLD
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity
from utils import c010_W32_resource_adapter_v4 as T


def run(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.monotonic();checks=[];skipped=[]
    def budget():require(time.monotonic()-started<120,'New scanner CPU verification120s')
    def passed(name,**data):checks.append(dict(name=name,passed=True,**data));budget()
    def rejected(fn):
        try:fn()
        except (ValueError,OSError):return
        raise AssertionError('Expected rejection')
    def parity(name,folder,expected=None):
        a=OLD.live_output_sizes(folder);b=NEW.live_output_sizes(folder);require(a==b and (expected is None or b==expected),'Legacy/new exact totals: '+name);passed(name,total_bytes=b[0],log_bytes=b[1]);return b
    unicode_root=out/'İfolder';unicode_root.mkdir();(unicode_root/'value').write_bytes(b'ABC');parity('unicode_case_expanding_root_path_preserved',unicode_root,(3,0))
    unicode_parent=out/'unicode_parent';unicode_parent.mkdir();(unicode_parent/'İchild').mkdir();(unicode_parent/'İchild'/'value').write_bytes(b'AB');parity('unicode_case_expanding_child_path_preserved',unicode_parent,(2,0))
    basic=out/'basic';basic.mkdir();(basic/'empty_dir').mkdir();(basic/'子目录').mkdir()
    for name,data in (('a.bin',b'123'),('a.txt',b'4567'),('b.jsonl',b'89'),('ignore.TXT',b'AB'),('active.json.partial_'+'a'*16,b'P')):(basic/name).write_bytes(data)
    (basic/'子目录'/'动作.bin').write_bytes(b'XYZ')
    parity('nested_unicode_empty_dirs_and_case_sensitive_log_suffix',basic,(15,6))
    links=out/'hardlinks';links.mkdir();(links/'a').write_bytes(b'ABCD');os.link(links/'a',links/'b');parity('hardlinks_counted_per_name_like_legacy',links,(8,0))
    pinpub=out/'pin_publication';pinpub.mkdir()
    with NEW.DirectoryPin(pinpub):bounded_json(pinpub/'published.json',{})
    parity('directory_pin_allows_atomic_file_publication',pinpub,(2,0))
    grow=out/'growth';grow.mkdir();(grow/'x.bin').write_bytes(b'A')
    @contextmanager
    def grow_after_listing(path):
        with os.scandir(path) as entries:listed=list(entries)
        with (grow/'x.bin').open('ab') as f:f.write(b'BCDE')
        yield iter(listed)
    require(NEW.live_output_sizes(grow,scandir=grow_after_listing)==(5,0),'Fresh metadata must see post-enumeration growth');passed('fresh_leaf_stat_not_cached_directory_entry_size')
    # Deterministic versions of the exact publication race, same mutation for
    # old walk and new scandir. These are tests of the new scanner, not old suites.
    def race_trial(kind,which):
        root=out/(kind+'_'+which);root.mkdir();name='published.json.partial_'+'b'*16
        if kind=='wrong_partial':name='published.json.partial_NOTHEX'
        temp=root/name
        if kind=='directory_missing':temp.mkdir()
        else:temp.write_bytes(b'ABC')
        if kind=='directory_counterpart':(root/'published.json').mkdir()
        if kind=='wrong_partial':(root/'published.json').write_bytes(b'ABC')
        def mutate():
            if kind=='published':os.rename(temp,root/'published.json')
            elif kind=='directory_missing':os.rmdir(temp)
            else:temp.unlink()
        @contextmanager
        def scan(path):
            with os.scandir(path) as entries:listed=list(entries)
            mutate();yield iter(listed)
        def walk(*a,**kw):
            with os.scandir(root) as it:listed=list(it)
            dirs=[e.name for e in listed if e.is_dir(follow_symlinks=False)];files=[e.name for e in listed if not e.is_dir(follow_symlinks=False)]
            mutate();yield str(root),dirs,files
        return OLD.live_output_sizes(root,walk=walk) if which=='old' else NEW.live_output_sizes(root,scandir=scan)
    require(race_trial('published','old')==race_trial('published','new')==(3,0),'Exact vanished publication fallback');passed('vanished_exact_partial_uses_regular_published_counterpart')
    for kind in ('ordinary_missing','wrong_partial','directory_counterpart','directory_missing'):
        # Ordinary missing is deliberately named without the publication suffix.
        if kind=='ordinary_missing':
            root=out/'ordinary_missing';root.mkdir();leaf=root/'lost.npz';leaf.write_bytes(b'A')
            @contextmanager
            def gone_scan(path):
                with os.scandir(path) as it:listed=list(it)
                leaf.unlink();yield iter(listed)
            rejected(lambda:NEW.live_output_sizes(root,scandir=gone_scan))
            leaf.write_bytes(b'A')
            def gone_walk(*a,**kw):leaf.unlink();yield str(root),[],['lost.npz']
            rejected(lambda:OLD.live_output_sizes(root,walk=gone_walk))
        else:
            rejected(lambda kind=kind:race_trial(kind,'old'));rejected(lambda kind=kind:race_trial(kind,'new'))
        passed('same_fail_closed_'+kind)
    missing_final=out/'missing_final';missing_final.mkdir()
    class MissingEntry:
        name='absent.json.partial_'+'c'*16
        def is_dir(self,**kw):return False
    @contextmanager
    def missing_scan(path):yield iter([MissingEntry()])
    rejected(lambda:NEW.live_output_sizes(missing_final,scandir=missing_scan));rejected(lambda:OLD.live_output_sizes(missing_final,walk=lambda *a,**kw:[(str(missing_final),[],[MissingEntry.name])]))
    passed('same_fail_closed_missing_published_counterpart')
    @contextmanager
    def denied_scan(path):raise PermissionError('synthetic metadata access error');yield
    def denied_walk(*a,**kw):kw['onerror'](PermissionError('synthetic metadata access error'));yield
    rejected(lambda:NEW.live_output_sizes(basic,scandir=denied_scan));rejected(lambda:OLD.live_output_sizes(basic,walk=denied_walk));passed('access_errors_propagate_not_partial_success')
    class EscapeEntry:
        name='../outside'
        def is_dir(self,**kw):return False
    @contextmanager
    def escape_scan(path):yield iter([EscapeEntry()])
    rejected(lambda:NEW.live_output_sizes(basic,scandir=escape_scan));passed('invalid_enumerated_child_name_rejected')
    # Real Windows junctions require no elevation. Targets are this test's own
    # files; rmdir removes only the link itself after checking its reparse bit.
    def junction(link,target):
        require(link.parent.resolve().is_relative_to(out) and target.resolve().is_relative_to(out),'Junction fixture stays in test workspace')
        subprocess.run(['cmd.exe','/d','/c','mklink','/J',str(link),str(target)],capture_output=True,text=True,check=True,timeout=10)
    def unlink_junction(link):
        require(os.path.abspath(link).startswith(str(out)+os.sep) and link.lstat().st_file_attributes&0x400,'Remove only this fixture junction')
        os.rmdir(link)
    target=out/'junction_target';target.mkdir();(target/'sentinel').write_bytes(b'KEEP')
    jroot=out/'root_junction';junction(jroot,target)
    try:rejected(lambda:OLD.live_output_sizes(jroot));rejected(lambda:NEW.live_output_sizes(jroot));passed('real_root_junction_rejected_by_both')
    finally:unlink_junction(jroot)
    jfolder=out/'child_junction';jfolder.mkdir();child=jfolder/'escape';junction(child,target)
    try:rejected(lambda:OLD.live_output_sizes(jfolder));rejected(lambda:NEW.live_output_sizes(jfolder));passed('real_nested_junction_rejected_by_both')
    finally:unlink_junction(child)
    (target/'nested').mkdir();(target/'nested'/'value.txt').write_bytes(b'OK')
    ancestor=out/'ancestor_alias';junction(ancestor,target)
    try:parity('ancestor_alias_resolves_to_same_nonreparse_owned_root',ancestor/'nested',(2,2))
    finally:unlink_junction(ancestor)
    symroot=out/'file_link';symroot.mkdir();sym=symroot/'link.bin'
    try:os.symlink(target/'sentinel',sym)
    except OSError as exc:skipped.append(dict(name='real_file_symlink',winerror=getattr(exc,'winerror',None)))
    else:
        try:rejected(lambda:OLD.live_output_sizes(symroot));rejected(lambda:NEW.live_output_sizes(symroot));passed('real_file_symlink_rejected_by_both')
        finally:sym.unlink()
    require((target/'sentinel').read_bytes()==b'KEEP','No junction target data removed')
    # A directory replacement/type change fails closed; no stale enum acceptance.
    changed=out/'type_changed';changed.mkdir();leaf=changed/'node';leaf.write_bytes(b'X')
    @contextmanager
    def type_scan(path):
        with os.scandir(path) as it:listed=list(it)
        leaf.unlink();leaf.mkdir();yield iter(listed)
    rejected(lambda:NEW.live_output_sizes(changed,scandir=type_scan));passed('post_listing_node_type_change_rejected')
    pinned=out/'rename_guard';pinned.mkdir();moved=out/'renamed_guard'
    def safe_rename(a,b):
        require(a.resolve().is_relative_to(out) and b.resolve().is_relative_to(out),'Rename fixture stays inside test directory');os.rename(a,b)
    with NEW.DirectoryPin(pinned):
        try:safe_rename(pinned,moved)
        except OSError:pass
        else:safe_rename(moved,pinned);raise AssertionError('Pinned directory unexpectedly renamed')
    safe_rename(pinned,moved);safe_rename(moved,pinned);passed('directory_rename_denied_while_pinned_and_allowed_after_close')
    parent=out/'ancestor_parent';parent.mkdir();(parent/'child').mkdir();other=out/'ancestor_moved'
    with NEW.DirectoryPin(parent/'child'):
        try:safe_rename(parent,other)
        except OSError:pass
        else:safe_rename(other,parent);raise AssertionError('Pinned ancestor unexpectedly renamed')
    safe_rename(parent,other);safe_rename(other,parent);passed('ancestor_rename_denied_while_child_pinned')
    # No leaked native handles on success or rejected directory pin.
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE
    k.GetProcessHandleCount.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetProcessHandleCount.restype=wintypes.BOOL
    def handles():
        n=wintypes.DWORD();require(k.GetProcessHandleCount(k.GetCurrentProcess(),ctypes.byref(n)),'Process handle counter');return n.value
    before=handles()
    for _ in range(20):
        NEW.live_output_sizes(basic)
        def mismatched_pin():
            with NEW.DirectoryPin(basic,expected=str(target)):pass
        rejected(mismatched_pin)
    after=handles();require(after==before,'No native directory handle leak');passed('native_handles_closed_on_success_and_exception',before=before,after=after)
    # Full resource semantics: real PID/RSS, fixture membership, no child/Job.
    import psutil
    class MembershipFixture:
        def members(self):return {os.getpid()}
    token=dict(owner=asdict(Identity.observe(os.getpid())),output_dir=str(basic),worker_deadline=time.monotonic()+120,
        limits=dict(worker_RSS_bytes=1<<30,output_bytes=1<<20,log_bytes=1<<20))
    new_guard=NEW.FastCompletedSampleGuard(token,MembershipFixture());result=new_guard.sample(force=True)
    require((result['output_bytes'],result['log_bytes'])==OLD.live_output_sizes(basic) and result['pids']==[os.getpid()],'Full guard preserves real membership/RSS/totals')
    (basic/'STOP').touch();rejected(new_guard.sample);(basic/'STOP').unlink();passed('new_full_guard_MRO_counts_and_uncached_STOP')
    for key in ('output_bytes','log_bytes','worker_RSS_bytes'):
        limited=dict(token,limits=dict(token['limits'],**{key:0}));rejected(lambda limited=limited:NEW.FastCompletedSampleGuard(limited,MembershipFixture()).sample(force=True));passed('same_resource_cap_enforced_'+key)
    # Same immutable directory volumes; AB/BA reduces warm-cache ordering bias.
    timings=[]
    fs=ROOT/'logs/c010_resource_cadence_real_FS_20261026'
    for name,folder in (('772',fs/'volume_772'),('4654',fs/'volume_4654'),('actual_stopped_83',ROOT/'logs/c010_W32_plus512_real_20261025T163112Z/actual_run')):
        expected=parity('static_totals_'+name,folder)
        rows=[]
        for i in range(4):
            for policy in (('old','new') if i%2==0 else ('new','old')):
                budget();start=time.perf_counter();value=(OLD.live_output_sizes if policy=='old' else NEW.live_output_sizes)(folder);seconds=time.perf_counter()-start
                require(value==expected,'Byte/log equality in every timed census');rows.append(dict(policy=policy,seconds=seconds))
        med={p:statistics.median(x['seconds'] for x in rows if x['policy']==p) for p in ('old','new')}
        timings.append(dict(volume=name,totals=list(expected),samples=rows,median_seconds=med,median_speed_ratio=med['old']/med['new']))
    p=T.load();require(not any(p[x] for x in T.FLAGS),'No training activation');T.sources(p)
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model/framework')
    report=dict(schema='c010_pinned_output_scan_CPU_v2',status='NEW_FULL_CENSUS_EQUIVALENCE_AND_FS_COST_VERIFIED_NOT_GPU_VALIDATION',
        checks=checks,check_count=len(checks),skipped=skipped,timings=timings,CPU_wall_seconds=time.monotonic()-started,actual_parent_fields=0,AD=0,updates=0,
        optimizer_instances=0,label_payload_reads=0,model_or_GPU_processes=0,junction_fixture_helper_processes=3,training_retry_started=False,
        default_runtime_or_guard_replaced=False,new_scanner_not_yet_integrated_into_training=True,GPU_or_full512_throughput_not_demonstrated=True,
        limitations=['Live census is not an atomic tree snapshot','Fresh metadata, with directory pins during traversal; concurrent new names can wait until next scan','Node type changes now fail closed','Tests of permission errors are injected; no ACL changes'],
        bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_pinned_output_scan_v2.py'),file_binding(ROOT/'utils/c010_ce_live_outputs.py'),file_binding(ROOT/'utils/c010_completed_sample_guard_v1.py'),file_binding(T.DEFAULT),file_binding(ROOT/'logs/c010_resource_GPU_probe_v2_real_20261025T170723Z/final_handoff_v2.json')])
    bounded_json(out/'CPU_verification_v1.json',report)
    print(dict(status=report['status'],checks=report['check_count'],skipped=skipped,timings=[dict(volume=x['volume'],median_seconds=x['median_seconds'],speed_ratio=x['median_speed_ratio']) for x in timings],seconds=report['CPU_wall_seconds']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out)
