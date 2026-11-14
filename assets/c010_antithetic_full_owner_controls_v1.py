"""Dormant owner guards for the fixed full pair; no launcher or activation.

Whole-family metadata accounting is separate from each worker's local quota
and the stricter evaluation subtree. Observation can STOP native overshoot;
it is not an OS disk reservation or a guarantee against transient overshoot.
"""
import ast
import copy
from dataclasses import asdict
import os
from pathlib import Path
import stat
import types

from assets import c010_antithetic_pair_supervision_v1 as S
from assets.c010_antithetic_full_training_services_v1 import FULL_LIMITS
from assets.c010_antithetic_pair_flow_v1 import digest
from assets.c010_antithetic_learning_backend_v1 import require

ROOT=Path(__file__).resolve().parents[1]


class FamilyQuota:
    """One owner instance across I, AT and evaluation; retain a failed sample."""
    def __init__(self,root):
        self.root=Path(root).absolute()
        require(self.root==self.root.resolve() and self.root.parent==(ROOT/'logs').resolve(),
            'Only the exact current owned family root')
        self.stopped=False;self.last=None;self.max_bytes=0;self.samples=0

    def _inventory(self):
        root_info=self.root.lstat()
        require(stat.S_ISDIR(root_info.st_mode) and not self.root.is_symlink()
            and not getattr(root_info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024),
            'No reparse/symlink family root')
        rows=[];stack=[(self.root,0)];entries_seen=0
        while stack:
            directory,depth=stack.pop()
            require(depth<=32,'Bounded owned-family traversal depth')
            with os.scandir(directory) as entries:
                for entry in entries:
                    entries_seen+=1;require(entries_seen<=65536,'Bounded owned-family entry count')
                    path=Path(entry.path)
                    # Windows DirEntry.stat may leave inode/nlink/device zero.
                    # lstat supplies the actual identity/link fields and still
                    # never follows a reparse point into another subtree.
                    try:info=path.lstat()
                    except FileNotFoundError:continue  # Exclusive partial publication may finish during a scan.
                    require(not entry.is_symlink() and not getattr(info,'st_file_attributes',0)&
                        getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024),'No linked/reparse output subtree')
                    if stat.S_ISDIR(info.st_mode):stack.append((path,depth+1));continue
                    require(stat.S_ISREG(info.st_mode),'Only regular owned-family output files')
                    require(info.st_nlink>=1 and info.st_ino>0,'Actual file identity/link metadata required')
                    rows.append(dict(path=str(path),bytes=info.st_size,nlink=info.st_nlink,
                        device=info.st_dev,inode=info.st_ino))
        # A legitimate OwnedOutput publication briefly exposes two names for
        # the same inode. Count both names conservatively. No external link is
        # accepted merely because the inode has a matching suffix.
        groups={}
        for row in rows:
            groups.setdefault((row['device'],row['inode']),[]).append(row)
        for linked in groups.values():
            if max(row['nlink'] for row in linked)<=1:continue
            paths={Path(row['path']) for row in linked}
            pair=len(paths)==2 and max(row['nlink'] for row in linked)==2 and any(
                Path(str(p)+'.partial') in paths for p in paths)
            if not pair:
                # Re-read only metadata for a publication whose partial name
                # disappeared during traversal. Missing files are retained in
                # this conservative byte sample, never silently subtracted.
                for row in linked:
                    try:current=Path(row['path']).lstat()
                    except FileNotFoundError:continue
                    require(current.st_nlink==1,'Unaccounted external or non-publication hardlink')
        return rows

    def _check_rows(self,rows):
        """Pure metadata control seam; production scan always calls _inventory."""
        require(not self.stopped,'Family quota STOP is terminal; no reset/retry')
        total=0;paths=set()
        try:
            for row in rows:
                p=Path(row['path'])
                require(p.is_absolute() and p.is_relative_to(self.root) and p!=self.root
                    and str(p) not in paths,'Unique current owned-family file')
                require(type(row['bytes']) is int and row['bytes']>=0,'Actual nonnegative stat byte count')
                paths.add(str(p));total+=row['bytes']
                if '.tar' in p.suffixes:
                    require(row['bytes']<=FULL_LIMITS['checkpoint_bytes'],'Original 3GiB checkpoint cap')
            self.last=dict(named_bytes=total,files=len(paths),cap_bytes=FULL_LIMITS['output_bytes'])
            self.max_bytes=max(self.max_bytes,total);self.samples+=1
            require(total<=FULL_LIMITS['output_bytes'],'Shared 32GiB family quota across all stages')
            return total
        except BaseException as exc:
            self.stopped=True
            self.last=dict(named_bytes=total,files=len(paths),cap_bytes=FULL_LIMITS['output_bytes'],
                failure=type(exc).__name__+': '+str(exc))
            self.max_bytes=max(self.max_bytes,total)
            raise

    def scan(self,root=None):
        require(root is None or Path(root).absolute()==self.root,'Do not substitute a per-worker quota root')
        require(not self.stopped,'Family quota STOP is terminal')
        try:return self._check_rows(self._inventory())
        except BaseException:
            self.stopped=True;raise

    def receipt(self):
        return dict(scope='CURRENT_OWNED_FAMILY_METADATA_ONLY',root=str(self.root),
            stopped=self.stopped,samples=self.samples,maximum_observed_named_bytes=self.max_bytes,
            last=copy.deepcopy(self.last),OS_partition_or_reservation=False,
            native_transient_overshoot_precluded=False)


def issued_deadline(job,expected,limits,owner_started,now):
    """Bind a monitor to the already-issued role, never its own watch start."""
    require(asdict(limits)==FULL_LIMITS,'Exact frozen full-family resources')
    c=job.role_contract
    require(digest(c)==expected['contract_sha256'] and c['nonce']==expected['nonce']
        and c['owner_started']==owner_started and c['limits']==FULL_LIMITS,
        'Issued current scope/nonce/owner clock and exact budget')
    family=Path(c['family_root']).resolve()
    require(Path(job.root).resolve()==family and family.parent==(ROOT/'logs').resolve(),
        'Whole current family, never an isolated worker root')
    if expected['stage']=='EVALUATE':
        require(c['schema']=='c010_full_pair_evaluation_scope_v1' and c['formal_start_authorized'] is True
            and c['evaluation_authorized'] is True and c['training_authorized'] is False,
            'Independent issued evaluation role')
        started,deadline,seconds=c['worker_active_started'],c['worker_active_deadline'],4200
        require(Path(c['root']).resolve()==family/'evaluation','Isolated evaluation role path')
    else:
        require(expected['stage'] in ('TRAIN_I','TRAIN_AT') and c['stage']==expected['stage']
            and c['schema']=='c010_full_pair_train_scope_v1' and c['formal_start_authorized'] is True
            and c['training_authorized'] is True and c['generation_authorized'] is False
            and c['scoring_authorized'] is False,'Independent issued complete training role')
        started,deadline,seconds=c['stage_started'],c['deadline'],2700
        require(Path(c['root']).resolve().is_relative_to(family)
            and Path(c['root']).resolve()!=family,'Current training child subtree')
    require(owner_started<=started<=now<deadline
        and deadline==min(started+seconds,owner_started+10800-300),
        'Only the original absolute role deadline, including launch/restoration')
    return deadline


def monitor_body(quota):
    """One deadline insertion and shared accounting; original stop/exit code."""
    tree=ast.parse(Path(S.__file__).read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='StageSupervisor')
    original=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_watch_body')
    method=copy.deepcopy(original)
    blocks=[n for n in method.body if isinstance(n,ast.Try)]
    require(len(blocks)==1,'One original ownership/monitor/cleanup scope')
    insertion=ast.parse('stage_deadline = min(stage_deadline, issued_deadline(job, expected, limits, owner_started, clock()))').body[0]
    blocks[0].body.insert(0,insertion)
    masked=copy.deepcopy(method)
    next(n for n in masked.body if isinstance(n,ast.Try)).body.pop(0)
    require(ast.dump(masked)==ast.dump(original),'Original registration, RSS, telemetry, STOP and exit logic preserved')
    ns=dict(vars(S),issued_deadline=issued_deadline,owned_bytes=quota.scan)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
        '<full-owner-issued-deadline-and-shared-quota>','exec'),ns)
    return method,ns['_watch_body']


class FullOwnerSupervisor:
    def __init__(self,quota):self.quota=quota;self._monitor=monitor_body(quota)[1]
    def watch(self,*args,**kwargs):raise RuntimeError('FULL_OWNER_DISABLED_NO_FORMAL_CURRENT_ACTIVATION')
    def exercise_cpu_fixture(self,job,controls,**kwargs):
        require(job.synthetic_only is True and controls.synthetic_only is True,'Only synthetic process controls')
        return self._watch_owned(job,controls,**kwargs)
    def _watch_owned(self,job,controls,**kwargs):
        require(Path(job.root).absolute()==self.quota.root,'Shared quota instance must survive all three stages')
        result=self._monitor(self,job,controls,**kwargs)
        result['shared_family_quota']=self.quota.receipt()
        return result
