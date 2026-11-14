"""Dormant exact-output IO policy and cooperative quotas for the new attempt.

The old research-read-only policy is unchanged. This module grants no training
permission, creates no run and imports no numerical library. Native writes and
inherited descriptors require the separate owner watchdog/bounded stdout pump;
Python audit hooks are not an OS sandbox or a disk partition.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time

from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO
from utils import c010_auxiliary_bundle_prepare_v1 as C

ROOT = Path(__file__).resolve().parents[1]
MIB, GIB = 1 << 20, 1 << 30
PAYLOAD_SUFFIXES = {'.npy','.npz','.tar','.pt','.pth','.ckpt','.mdb','.lmdb','.bvh','.rng'}
ROLES = ('owner','worker','physical_scorer','decision_consumer')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def output_rules(source_names, writer_pid):
    """Finite paths for this fixed panel, not extension-wide output permission."""
    require(type(writer_pid) is int and writer_pid>0, 'Concrete worker PID')
    rules = {}
    def add(name, kind='json', cap=MIB, writers=('worker',), mode='create_once'):
        require(name not in rules and not Path(name).is_absolute() and '..' not in Path(name).parts,
                'Unique exact relative output')
        rules[name] = dict(kind=kind,cap=cap,writers=list(writers),mode=mode)
    for name in ('owner_token_v1.json','runtime_spec_v1.json'):
        add(name,writers=('owner',),mode='bootstrap_read_only')
    for name in ('owner_result_v1.json','io_policy_readback.json','STOP_REQUESTED'):
        add(name,writers=('owner',))
    for name in ('endpoints.json','generation_complete.json','scoring_jobs.json','metrics_result.json',
                 'metric_only_result.json','quality_consumer_manifest.json'):
        add(name)
    add('events.jsonl','log',16*MIB,mode='append')
    add('worker_output_v1.txt','log',16*MIB,writers=('owner','worker'),mode='append')
    add('owner_output_v1.txt','log',MIB,writers=('owner',),mode='append')
    add('quality_consumer_output.txt','log',MIB,mode='append')
    for arm in C.ARMS:
        add(arm+'/parent_restoration.json')
        for epoch in range(10,15):
            stem=arm+'/model/e%03d'%epoch
            add(stem+'.tar','checkpoint',2*GIB,mode='rename_only')
            add(stem+'.partial','checkpoint_stage',2*GIB,mode='rename_only')
            add(stem+'.partial.tmp-%d'%writer_pid,'checkpoint_stage',2*GIB,mode='native_create_once')
            add(stem+'.rng','rng',MIB)
    for case in C.cases():
        for track in C.TRACKS:
            name=case['id']+'_'+track
            add('captures/'+name+'.npz','capture')
            add('captures/'+name+'.json')
            add('scoring_inputs/'+name+'.npz','score_input')
            add('scoring_inputs/'+name+'.json')
            add('metrics/'+name+'.json',writers=('physical_scorer',))
            add('metrics/'+name+'.txt','log',MIB,mode='append')
    for index in range(44):
        add('fixed_risk/rows_%03d.json'%index)
    for name in ('row_index.json','summary.json','completion.json','STOP.json'):
        add('fixed_risk/'+name)
    for comparison in ('A_vs_E9','B_vs_E9','B_vs_A'):
        for field in ('all_cost_differences','regressions'):
            for index in range(12):
                add('quality_decision/comparisons_%s_%s_%03d.json'%(comparison,field,index),writers=('decision_consumer',))
    for name in ('index.json','consumer_status.json'):
        add('quality_decision/'+name,writers=('decision_consumer',))
    for name in source_names:
        require(name.endswith('.py') and name.split('/')[0] in ('models','trainers','datasets','utils','options'),
                'Only archived source leaves')
        add('bound_sources/'+name,'source')
    return rules


class BoundedWriter:
    """Exact UTF-8/binary byte extent checks; no unbounded fileno export."""
    def __init__(self, policy, path, mode):
        require(mode in ('x','xb','a','ab'), 'Only create-once or log append')
        self.policy,self.path,self.mode = policy,Path(path).resolve(),mode
        self.text = 'b' not in mode
        self.raw = self.path.open('ab' if mode.startswith('a') else 'xb')
        self.closed = False

    def write(self, value):
        require(not self.closed, 'Writer is closed')
        require(type(value) is str if self.text else isinstance(value,(bytes,bytearray,memoryview)), 'Writer data type')
        encoded=value.encode('utf-8') if self.text else bytes(value)
        if self.mode.startswith('a'):
            self.raw.seek(0,os.SEEK_END)
        end=self.raw.tell()+len(encoded)
        self.policy.before_write(self.path,end)
        count=self.raw.write(encoded)
        require(count==len(encoded), 'Incomplete output write')
        return len(value) if self.text else count

    def writelines(self, values):
        for value in values:
            self.write(value)

    def tell(self):
        return self.raw.tell()

    @property
    def name(self):
        return str(self.path)

    @property
    def encoding(self):
        return 'utf-8' if self.text else None

    def writable(self):
        return not self.closed

    def readable(self):
        return False

    def seekable(self):
        return not self.mode.startswith('a')

    def seek(self, offset, whence=os.SEEK_SET):
        require(not self.mode.startswith('a'), 'Log append cannot seek')
        position=self.raw.seek(offset,whence)
        self.policy.before_write(self.path,position)
        return position

    def flush(self):
        self.raw.flush()

    def fileno(self):
        raise RuntimeError('Use a bounded owner pipe pump, not inherited raw output descriptors')

    def close(self):
        if not self.closed:
            try:
                self.raw.flush()
                os.fsync(self.raw.fileno())
            finally:
                self.raw.close()
                self.closed=True
            self.policy.seal_file(self.path)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.close()
        else:
            self.raw.close();self.closed=True  # Keep an unfinished lease/file; do not delete it.


class OwnedTrainingIO(OwnedDependencyIO):
    def __init__(self, root, manifest, *, role, assigned_metric=None):
        super().__init__(root)
        require(role in ROLES, 'Explicit process role')
        self.manifest,self.role,self.assigned_metric = manifest,role,assigned_metric
        self.rules=output_rules(manifest['archived_source_names'],manifest['writer_pid'])
        self.absent_bytecode_probes=set()
        for name in manifest['archived_source_names']:
            source=self.root/'bound_sources'/name
            for suffix in ('','.opt-1','.opt-2'):
                self.absent_bytecode_probes.add(source.parent/'__pycache__'/(
                    source.stem+'.'+sys.implementation.cache_tag+suffix+'.pyc'))
        self.directories={''}
        for name in self.rules:
            self.directories.update(p.as_posix() for p in Path(name).parents if p.as_posix()!='.')
        self.directories.update((arm+'/meta') for arm in C.ARMS)
        self.directories.update(('cache','temporary'))
        self.read_files={os.path.normcase(str(Path(row['path']).resolve())):row for row in manifest['read_only_files']}
        self.read_trees=[Path(p).resolve() for p in manifest['read_only_trees']]
        self.blocked_development={os.path.normcase(str(Path(p).resolve())) for p in manifest['generation_gated_files']}
        self.generation_unlocked=False
        self.leases={}
        self.sealed=set()
        self.active_checkpoint=None
        self.last_inventory=None
        self.last_scan=0.0
        self.denied_count=0
        self.events=[]

    def _deny(self, message):
        self.denied_count+=1
        self.events.append(dict(denied=message))
        if len(self.events)>64:
            del self.events[:-64]
        raise RuntimeError(message)

    def _relative(self, path):
        require(path.is_relative_to(self.root), 'Not an owned output')
        return path.relative_to(self.root).as_posix()

    def _rule(self, path):
        relative=self._relative(path)
        if relative in self.rules:
            return self.rules[relative]
        if relative.startswith(('cache/','temporary/')) and not set(path.suffixes)&PAYLOAD_SUFFIXES:
            return dict(kind='cache',cap=16*MIB,writers=list(ROLES),mode='cache')
        self._deny('Unknown output path: '+relative)

    def _check_role(self, path, rule):
        require(self.role in rule['writers'], 'Role cannot write '+self._relative(path))
        if self.role=='physical_scorer':
            require(self._relative(path)=='metrics/'+self.assigned_metric+'.json', 'One assigned metric packet only')

    def _readonly_read(self, path):
        key=os.path.normcase(str(path))
        if key in self.blocked_development and not self.generation_unlocked:
            self._deny('Development/risk input before all30 generation barrier')
        if key in self.read_files:
            require(self.role in self.read_files[key]['readers'], 'Role cannot read this input payload')
            self.payload_opens.append(str(path))
            return
        if self.role=='worker' and any(path.is_relative_to(tree) for tree in self.read_trees):
            self.payload_opens.append(str(path))
            return
        self._deny('Unselected input payload: '+str(path))

    def _authorize_open(self, path, mode, flags):
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if not writing:
            if path.is_relative_to(self.root):
                if path in self.absent_bytecode_probes:
                    require(not path.exists(), 'Owned bytecode must remain absent under -B')
                else:
                    self._rule(path)
            elif set(path.suffixes)&PAYLOAD_SUFFIXES or path.name=='source_snapshot.zip':
                self._readonly_read(path)
            return
        if not path.is_relative_to(self.root):
            self._deny('Output outside owned root: '+str(path))
        rule=self._rule(path)
        self._check_role(path,rule)
        relative=self._relative(path)
        if relative.startswith(('scoring_inputs/','metrics/','fixed_risk/','quality_decision/')):
            require(self.generation_unlocked, 'No risk/scoring output before generation barrier')
        if rule['mode'] in ('rename_only','bootstrap_read_only') or relative in self.sealed:
            self._deny('Published/read-only file cannot be opened for write: '+relative)
        append=(isinstance(mode,str) and mode.startswith('a')) or (isinstance(flags,int) and bool(flags & os.O_APPEND))
        if rule['mode']=='append':
            require(append or not path.exists(), 'Only append to existing log')
        elif rule['mode']=='native_create_once':
            require(self.active_checkpoint and str(path)==self.active_checkpoint['native'], 'No unreserved native checkpoint writer')
            require(not path.exists(), 'Native checkpoint cannot overwrite')
        elif rule['mode']=='create_once':
            require(not path.exists() and relative not in self.leases, 'Create-once output cannot overwrite or retry')
        if rule['mode']!='cache':
            self.leases[relative]=dict(cap=rule['cap'],kind=rule['kind'])
        self.inventory(force=True)

    def audit(self, event, args):
        before=self.denied_count
        try:
            self._audit(event,args)
        except (RuntimeError,OSError,ValueError) as exc:
            if self.denied_count==before:
                self._deny(type(exc).__name__+': '+str(exc))
            raise

    def _audit(self, event, args):
        if event.startswith(('socket.connect','socket.getaddrinfo','urllib.Request')):
            self._deny('Network unavailable in owned attempt')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=self._path(args[0])
            if 'sealed' in str(path).lower():
                self._deny('Sealed source access')
            self._authorize_open(path,args[1],args[2])
        elif event=='os.mkdir':
            path=self._path(args[0],args[2])
            relative=self._relative(path)
            require(relative in self.directories or relative.startswith(('cache/','temporary/')), 'Unknown output directory')
        elif event=='os.rename':
            source,target=self._path(args[0],args[2]),self._path(args[1],args[3])
            a,b=self._rule(source),self._rule(target)
            self._check_role(source,a);self._check_role(target,b)
            src,dst=self._relative(source),self._relative(target)
            cache=a['kind']==b['kind']=='cache'
            checkpoint=self.active_checkpoint and (str(source),str(target)) in (
                (self.active_checkpoint['native'],self.active_checkpoint['partial']),
                (self.active_checkpoint['partial'],self.active_checkpoint['final']))
            require(cache or checkpoint, 'Only exact checkpoint transitions or owned cache rename')
            require(cache or (not target.exists() and dst not in self.leases), 'Never replace a published output')
            require(source.stat().st_size<=min(a['cap'],b['cap']), 'Rename file cap')
            if checkpoint:
                self.leases[dst]=self.leases.pop(src,dict(cap=b['cap'],kind=b['kind']))
            self.inventory(force=True)
        elif event in ('os.remove','os.rmdir'):
            path=self._path(args[0],args[1])
            relative=self._relative(path)
            require(relative.startswith(('cache/','temporary/')), 'Preserve all research/results/failed staging outputs')
            if event=='os.remove':
                require(self._rule(path)['kind']=='cache', 'Only disposable dependency scratch removal')
            self.leases.pop(relative,None)
        elif event in ('os.chmod','os.chown','os.symlink','os.link'):
            self._deny('No permissions/links mutation')
        elif event=='os.truncate':
            self._deny('No direct truncate; bounded writers only')
        elif event=='os.utime':
            path=self._path(args[0],args[3])
            require(self._relative(path).startswith(('cache/','temporary/')), 'No published artifact metadata mutation')

    def inventory(self, *, force=False):
        now=time.monotonic()
        if not force and now-self.last_scan<2 and self.last_inventory is not None:
            return self.last_inventory
        files={}
        stack=[(self.root,0)]
        groups=dict(total=0,non_checkpoint=0,logs=0,cache=0,fixed_risk=0,quality_decision=0,checkpoint_stage_files=0)
        while stack:
            directory,depth=stack.pop()
            require(depth<=16, 'Bounded output tree depth')
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        info=entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue  # A disposable cache entry may vanish between calls.
                    require(not entry.is_symlink() and not getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400),
                            'No reparse/symlink output')
                    path=Path(entry.path).resolve()
                    relative=self._relative(path)
                    if stat.S_ISDIR(info.st_mode):
                        require(relative in self.directories or relative.startswith(('cache/','temporary/')), 'Unknown output subtree')
                        stack.append((path,depth+1));continue
                    require(stat.S_ISREG(info.st_mode) and info.st_nlink<=1, 'Regular unlinked output only')
                    rule=self._rule(path)
                    require(info.st_size<=rule['cap'], 'File cap: '+relative)
                    files[relative]=info.st_size
                    require(len(files)<=4096, 'Bounded output file count')
                    groups['total']+=info.st_size
                    if rule['kind'] not in ('checkpoint','checkpoint_stage'):
                        groups['non_checkpoint']+=info.st_size
                    if rule['kind']=='checkpoint_stage':groups['checkpoint_stage_files']+=1
                    if rule['kind']=='log':groups['logs']+=info.st_size
                    if rule['kind']=='cache':groups['cache']+=info.st_size
                    if relative.startswith('fixed_risk/'):groups['fixed_risk']+=info.st_size
                    if relative.startswith('quality_decision/'):groups['quality_decision']+=info.st_size
        require(self.sealed<=files.keys(), 'Published output disappeared')
        require(groups['total']<=24*GIB and groups['non_checkpoint']<=2*GIB, 'Total/noncheckpoint output cap')
        require(groups['logs']<=64*MIB and groups['cache']<=512*MIB, 'Log/dependency cache cap')
        require(groups['fixed_risk']<=32*MIB and groups['quality_decision']<=32*MIB, 'Scalar evidence subtree cap')
        require(groups['checkpoint_stage_files']<=1, 'One simultaneous native checkpoint serialization')
        reserved_total=groups['total']
        reserved_noncheckpoint=groups['non_checkpoint']
        for relative,lease in self.leases.items():
            remaining=max(0,lease['cap']-files.get(relative,0))
            reserved_total+=remaining
            if lease['kind'] not in ('checkpoint','checkpoint_stage'):
                reserved_noncheckpoint+=remaining
        require(reserved_total<=24*GIB and reserved_noncheckpoint<=2*GIB, 'Process-local outstanding reservations')
        require(shutil.disk_usage(self.root).free>=16*GIB, 'Disk free floor')
        result=dict(files=files,groups=groups,reserved_total_bytes=reserved_total,
                    reserved_noncheckpoint_bytes=reserved_noncheckpoint)
        self.last_scan,self.last_inventory=now,result
        return result

    def before_write(self, path, end):
        require(self.installed, 'IO policy must be explicitly installed')
        rule=self._rule(Path(path).resolve())
        require(0<=end<=rule['cap'], 'Bounded writer file extent')
        self.inventory()

    def seal_file(self, path):
        path=Path(path).resolve();relative=self._relative(path)
        rule=self._rule(path)
        require(path.is_file() and path.stat().st_size<=rule['cap'], 'Complete owned output size')
        self.leases.pop(relative,None)
        if rule['mode'] not in ('append','cache') and rule['kind']!='checkpoint_stage':
            self.sealed.add(relative)
        self.inventory(force=True)

    def open_bounded(self, path, mode='xb'):
        require(self.installed, 'Explicit installed policy required')
        return BoundedWriter(self,path,mode)

    @contextmanager
    def checkpoint_transaction(self, arm, epoch):
        require(self.installed and self.role=='worker' and self.active_checkpoint is None, 'One owned worker checkpoint transaction')
        require(arm in C.ARMS and type(epoch) is int and epoch in range(10,15), 'Exact checkpoint slot')
        stem=self.root/arm/'model'/('e%03d'%epoch)
        paths=dict(native=str(stem.with_suffix('.partial.tmp-%d'%self.manifest['writer_pid'])),
                   partial=str(stem.with_suffix('.partial')),final=str(stem.with_suffix('.tar')),
                   rng=str(stem.with_suffix('.rng')))
        require(not any(Path(path).exists() for path in paths.values()), 'No checkpoint overwrite/resume')
        self.active_checkpoint=paths
        self.leases[self._relative(Path(paths['native']))]=dict(cap=2*GIB,kind='checkpoint_stage')
        try:
            self.inventory(force=True)
            yield paths
            require(not Path(paths['native']).exists() and not Path(paths['partial']).exists(), 'Atomic chain completed')
            self.seal_file(paths['final']);self.seal_file(paths['rng'])
        finally:
            # Leave a failed native reservation/staging file visible; never retry/delete.
            self.active_checkpoint=None
            self.inventory(force=True)

    def unlock_generation_inputs(self, receipts):
        require(self.installed, 'Explicit installed generation barrier')
        C.check_generation_barrier(receipts)
        for row in receipts:
            expected=self.root/'captures'/(row['case_id']+'_'+row['track']+'.npz')
            require(Path(row['file']['path']).resolve()==expected.resolve(), 'Exact current capture binding')
            require(expected.stat().st_size==row['file']['bytes']<=MIB, 'Bounded current capture')
            with expected.open('rb') as stream:
                actual=hashlib.sha256(stream.read(MIB+1)).hexdigest()
            require(actual==row['file']['sha256'], 'All generated files committed before labels')
        self.generation_unlocked=True

    def install(self, attestation):
        require(self.manifest['execution_enabled'] is True and self.manifest['output_root'] is not None,
                'TRAINING_IO_DISABLED_WITHOUT_OWNED_RUN')
        require(Path(self.manifest['output_root']).resolve()==self.root and self.root.parent==(ROOT/'logs').resolve()
                and self.root.is_dir(), 'Owner must create the exclusive root first')
        require(not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules),
                'Install before numerical/dependency imports; existing backend needs a new early worker hook')
        require(sys.dont_write_bytecode, 'Owned worker/children require -B')
        import psutil
        current=psutil.Process()
        owner=psutil.Process(attestation['owner_pid'])
        require(owner.create_time()==attestation['owner_create_time'] and owner.is_running(), 'Original owner alive')
        require(owner.pid==current.pid or owner.pid in [p.pid for p in current.parents()], 'Owned ancestry')
        require(attestation['subject_pid']==current.pid and attestation['subject_create_time']==current.create_time()
                and attestation['role']==self.role and attestation['protocol_sha256']==self.manifest['protocol_sha256']
                and os.environ.get('C010_TRAINING_NONCE')==attestation['nonce'], 'Bound process/role/protocol token')
        require(self.role!='worker' or current.pid==self.manifest['writer_pid'], 'Exact native writer PID')
        if self.role=='physical_scorer':
            require(self.assigned_metric in [case['id']+'_'+track for case in C.cases() for track in C.TRACKS]
                    and attestation['assigned_metric']==self.assigned_metric, 'Bound scorer assignment')
        require(not (self.root/'STOP_REQUESTED').exists(), 'Owner already stopped')
        if attestation['registration']=='creator':
            require(self.role in ('owner','worker'), 'Only owner/worker starts fresh IO context')
            allowed={'owner_token_v1.json','runtime_spec_v1.json','worker_output_v1.txt'}
            require(all(p.is_file() and p.name in allowed for p in self.root.iterdir()), 'Fresh root with only owner bootstrap records')
        else:
            require(attestation['registration']=='attach' and attestation['existing_inventory_verified_by_owner'] is True,
                    'Child attaches only after owner verifies existing run inventory')
        self.inventory(force=True)
        self.sealed.update(name for name in ('owner_token_v1.json','runtime_spec_v1.json') if (self.root/name).exists())
        # Inherit cache routing only; the overridden audit replaces the old
        # research-read-only open rule, without mutating that original source.
        super().install()
        if self.role in ('physical_scorer','decision_consumer'):
            manifest_binding=attestation['generation_manifest_binding']
            manifest_path=self.root/'generation_complete.json'
            require(Path(manifest_binding['path']).resolve()==manifest_path.resolve()
                    and manifest_path.stat().st_size==manifest_binding['bytes']<=MIB,
                    'Owner-bound generation manifest')
            with manifest_path.open('rb') as stream:
                raw=stream.read(MIB+1)
            require(hashlib.sha256(raw).hexdigest()==manifest_binding['sha256'], 'Generation manifest bytes')
            self.unlock_generation_inputs(json.loads(raw)['receipts'])

    def snapshot(self):
        return dict(schema='c010_owned_training_IO_snapshot_v1',root=str(self.root),role=self.role,
            installed=self.installed,development_inputs_unlocked=self.generation_unlocked,
            leases=len(self.leases),sealed_files=len(self.sealed),denied_events=self.denied_count,
            recent_denials=list(self.events),last_inventory=self.last_inventory,
            exact_path_rules=len(self.rules),process_local_reservations_only=True,
            native_write_and_descriptor_owner_monitor_required=True,
            cross_process_global_hard_quota_or_OS_sandbox_claimed=False,
            nonce_in_snapshot=False)
