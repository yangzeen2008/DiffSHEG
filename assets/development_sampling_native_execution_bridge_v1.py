"""Read-only E227 bridge inputs. No actor activation or native capability issuance."""
from pathlib import Path, PurePosixPath
import ast
import hashlib
import json
import os
import stat

ROOT = Path(__file__).absolute().parents[1]
CPU_NAMESPACE = 'logs/e226_native_protocol_producer_cpu_20261012'
NATIVE_NAMESPACE = 'logs/e226_native_protocol_candidate_20261012'
BASELINE = dict(path=CPU_NAMESPACE+'/preservation_baseline_v1.json', bytes=390909,
    sha256='a0d6b088b0654e69bec0e761fd10c1a13e8e2dc802e4a15dc0c09df110875be3')
FORMAL = dict(path='article/thesis_draft.md', bytes=88504,
    sha256='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a')
_PYTHON = 'C:\\Users\\yangz\\AppData\\Local\\Programs\\Python\\Python39\\'
_ABSOLUTE_ROWS = (
    ('Lib\\platform.py',41870,'be3bd339ade5eae880beb0addbcaefcec3dd64fd18fdb56a29c0361ac2dd6b98'),
    ('Lib\\subprocess.py',84724,'cb198f0c4ea2cc2ddd7dbe341979fa696d861881762ffb15a403d4564f2d9333'),
    ('lib\\concurrent\\futures\\_base.py',23221,'c1dde0dc8a8b54f4c86d964d7e5eb67bc37b45072f31c4304081f032b6b201a7'),
    ('lib\\concurrent\\futures\\thread.py',9007,'f53e2bed48b9828d273f7b7a16acba0d21005f5fdd9e3054536275538a70e719'),
    ('lib\\os.py',40181,'2fa6d0b04e7948d09274f28d606c63a7dd89136de320d89d165b65e8379099bd'),
    ('lib\\pathlib.py',55666,'3e06ca59733fdae423fe979b38f7e23ef1702acfc8bd6d6efbede34a931119a6'),
    ('lib\\pickletools.py',96376,'d9bb042bc26dad7a99d1a1adb3acee7c3e93d8b6f5068b55d9b55b6ff3ccd620'),
    ('lib\\threading.py',55731,'41457626d1dd7b637d4cc75b2e141490448511fffb80512acbe9e6f4e21d110f'),
    ('lib\\zipfile.py',89929,'bd7270eccd6b18b527cda804dcd5a9a1c7f32b03ad952db6e929819600e380ad'),
    ('python.exe',103416,'07c96337729e3c4c986e8f5660a97cb475c4c04842606be2654b37892af57de9'),
    ('python39.dll',4527096,'324963a39b8fd045ff634bb3271508dab5098b4d99e85e7648d0b47c32dc85c3'))
ABSOLUTE_HISTORY={_PYTHON+name:dict(path=_PYTHON+name,bytes=count,sha256=digest)
    for name,count,digest in _ABSOLUTE_ROWS}
ACTOR_BINDINGS={
    'bootstrap':dict(path='assets/development_sampling_native_model_init_bootstrap_v15.py',bytes=71237,
        sha256='85a4ec3f3a8073be4777cdc1362e0af865ab8fb89c492e6def8925a1788abf82'),
    'parent':dict(path='assets/development_sampling_native_model_init_parent_v15.py',bytes=59836,
        sha256='dba3edb9d1b65ead09395c00ec721f5a1a5ba04e8b962df6fd18f67d324ee055'),
    'worker':dict(path='assets/development_sampling_native_model_init_worker_v15.py',bytes=21435,
        sha256='df01539b6dfb6efa865c995988ffbd1cc8116af4a5525c2d18511b4ab5a101d5'),
    'driver':dict(path='assets/probe_development_sampling_native_model_init_v15.py',bytes=78989,
        sha256='8238878ac17dc01e96fa2fea4a8ec8248d92392a0df7454e98b6bc6763ef5599')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, label):
    require(type(actual) is type(expected), 'Typed '+label)
    if type(expected) is dict:
        require(set(actual)==set(expected), 'Closed '+label)
        for key in expected: same(actual[key], expected[key], label+'.'+key)
    elif type(expected) is list:
        require(len(actual)==len(expected), 'Length '+label)
        for index, value in enumerate(expected): same(actual[index], value, label+'[]')
    else:
        require(actual==expected, 'Exact '+label)


def strict_json(raw):
    def pairs(rows):
        value={}
        for key, item in rows:
            require(key not in value, 'Duplicate JSON key')
            value[key]=item
        return value
    def nonfinite(value):
        raise ValueError('Nonfinite JSON value: '+value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


def validate_binding(value, *, historical=False):
    require(type(value) is dict and set(value)=={'path','bytes','sha256'}, 'Closed raw binding')
    name=value['path']
    if historical and type(name) is str and name in ABSOLUTE_HISTORY:
        same(value,ABSOLUTE_HISTORY[name],'fixed historical runtime binding')
        require(value['bytes']<=16<<20,'Original runtime image limit')
        return
    require(type(name) is str and name and '\\' not in name and ':' not in name
        and str(PurePosixPath(name))==name and not PurePosixPath(name).is_absolute()
        and '..' not in PurePosixPath(name).parts, 'Canonical workspace relative path')
    require(type(value['bytes']) is int and 0<=value['bytes']<=4<<20, 'Typed bounded raw bytes')
    require(type(value['sha256']) is str and len(value['sha256'])==64
        and all(c in '0123456789abcdef' for c in value['sha256']), 'Raw SHA256')


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def validate_identity(value):
    require(type(value) is dict and set(value)=={'device','inode','size','mtime_ns','ctime_ns'},
        'Closed five-field identity')
    require(all(type(x) is int and x>=0 for x in value.values()), 'Typed file identity')


def plain(path):
    for member in (path, *path.parents):
        info=member.lstat()
        require(not member.is_symlink() and not getattr(info,'st_file_attributes',0)&0x400,
            'Plain file and ancestors')
    info=path.lstat()
    require(stat.S_ISREG(info.st_mode), 'Regular original file')
    return info


def read_bound(bound, *, check, root=ROOT, expected_identity=None, historical=False):
    validate_binding(bound,historical=historical)
    require(callable(check) and Path(root).is_absolute(), 'Explicit CPU budget and absolute root')
    check();path=Path(bound['path']) if historical and bound['path'] in ABSOLUTE_HISTORY else Path(root)/bound['path']
    before=identity(plain(path));check()
    require(before['size']==bound['bytes'], 'Exact pre-read size')
    if expected_identity is not None:
        validate_identity(expected_identity);same(before,expected_identity,'frozen identity')
    with path.open('rb') as stream:
        same(identity(os.fstat(stream.fileno())),before,'opened identity');check()
        raw=stream.read(bound['bytes']+1);check()
        same(identity(os.fstat(stream.fileno())),before,'held identity after read')
    same(identity(plain(path)),before,'path identity after read');check()
    require(len(raw)==bound['bytes'] and hashlib.sha256(raw).hexdigest()==bound['sha256'],
        'Exact original raw bytes and digest')
    return raw,before


def validate_baseline(value):
    require(type(value) is dict and set(value)=={'protected_files','protected_snapshots',
        'mutable_workbench_before','formal_thesis_body'}, 'Closed E226 preservation baseline')
    snapshots=value['protected_snapshots']
    require(type(snapshots) is list and len(snapshots)==827, 'Original protected history count')
    names=[]
    for row in snapshots:
        require(type(row) is dict and set(row)=={'binding','identity'}, 'Closed protected snapshot')
        validate_binding(row['binding'],historical=True);validate_identity(row['identity'])
        require(row['identity']['size']==row['binding']['bytes'], 'Snapshot size joins binding')
        names.append(row['binding']['path'])
    require(names==sorted(set(names)), 'Unique sorted original history')
    require(set(name for name in names if ':' in name or '\\' in name)==set(ABSOLUTE_HISTORY),
        'Only eleven fixed historical absolute paths')
    same(value['protected_files'],[row['binding'] for row in snapshots],'protected raw declarations')
    require(sum(row['binding']['bytes'] for row in snapshots)==36725134, 'Original history raw bytes')
    same(value['formal_thesis_body'],FORMAL,'formal thesis body')
    require(type(value['mutable_workbench_before']) is list and len(value['mutable_workbench_before'])==8,
        'Prior documentation declarations only')
    for bound in value['mutable_workbench_before']:validate_binding(bound)
    return value


def capture_cpu_baseline(protocol, *, check, root=ROOT, expected_identity=None):
    require(type(protocol) is dict, 'Typed staged protocol')
    same(protocol.get('preservation_baseline_binding'),BASELINE,'fixed CPU baseline pointer')
    raw,observed=read_bound(BASELINE,check=check,root=root,expected_identity=expected_identity)
    baseline=validate_baseline(strict_json(raw))
    return dict(baseline=baseline,binding=dict(BASELINE),observed_identity=observed,
        identity_provenance='CURRENT_E227_OBSERVATION_NOT_E226_SELF_IDENTITY',
        metadata_only=True,can_launch=False,native_authority_issued=False)


def verify_protected_history(capture, *, check, root=ROOT):
    same(capture['binding'],BASELINE,'captured CPU baseline')
    baseline=validate_baseline(capture['baseline'])
    for row in baseline['protected_snapshots']:
        read_bound(row['binding'],check=check,root=root,expected_identity=row['identity'],historical=True)
    read_bound(FORMAL,check=check,root=root)
    return dict(files=827,bytes=36725134,raw_sha256_unchanged=True,
        identity_five_fields_unchanged=True,metadata_only=True,can_launch=False,
        physical_resource_release_certified=False)


def _function(tree, name):
    matches=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    require(len(matches)==1, 'One current source function '+name)
    return matches[0]


def audit_staged_entry(protocol, *, payloads):
    """Inspect frozen source bytes; source preparation never becomes execution authority."""
    same(protocol.get('preservation_baseline_binding'),BASELINE,'CPU baseline pointer')
    require(protocol.get('native_execution_authorized') is False, 'Preserved staged nonauthorization')
    contract=protocol['current_reader_descriptor']['current_reader_contract']
    canonical=contract['current_canonical_bindings'];trees={};source_bindings={}
    for role in ('bootstrap','parent','worker','driver'):
        bound=canonical[role];validate_binding(bound);raw=payloads[bound['path']]
        same(bound,ACTOR_BINDINGS[role],'original current actor binding '+role)
        require(type(raw) is bytes and len(raw)==bound['bytes']
            and hashlib.sha256(raw).hexdigest()==bound['sha256'],'Bound current actor '+role)
        tree=ast.parse(raw);trees[role]=tree;source_bindings[role]=dict(bound)
        flags=[n.value for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(k,ast.Name) and k.id=='NATIVE_ACTIVATION_ENABLED' for k in n.targets)]
        require(len(flags)==1 and isinstance(flags[0],ast.Constant) and flags[0].value is False,
            'Current actor activation remains disabled')
    blockers=[dict(code='STAGED_NOT_AUTHORIZED',kind='EXPECTED_ISSUANCE_GATE'),
        dict(code='ACTOR_ACTIVATION_DISABLED',kind='EXPECTED_ISSUANCE_GATE')]
    for role in ('parent','worker'):
        for name in ('bootstrap','run'):
            fn=_function(trees[role],name)
            require(isinstance(fn.body[0],ast.Raise),'Current unconditional entry rejection remains')
            blockers.append(dict(code='UNCONDITIONAL_ENTRY_REJECTION',kind='EXECUTOR_HANDOFF_GAP',
                role=role,function=name,line=fn.body[0].lineno,source_binding=source_bindings[role]))
    history=_function(trees['driver'],'check_history')
    local_reads=[n for n in ast.walk(history) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='binding'
        and n.args and isinstance(n.args[0],ast.BinOp) and isinstance(n.args[0].op,ast.Div)
        and isinstance(n.args[0].left,ast.Name) and n.args[0].left.id=='OUT'
        and isinstance(n.args[0].right,ast.Constant) and n.args[0].right.value=='preservation_baseline_v1.json']
    require(len(local_reads)==1,'Bound original outer baseline mismatch site')
    blockers.append(dict(code='BASELINE_NAMESPACE_BINDING_CONFLICT',kind='EXECUTOR_HANDOFF_GAP',
        line=local_reads[0].lineno,source_binding=source_bindings['driver'],
        original_native_lookup=NATIVE_NAMESPACE+'/preservation_baseline_v1.json',
        expected_CPU_binding=dict(BASELINE),resolution_component=__name__+'.capture_cpu_baseline'))
    return dict(status='BLOCKED_NATIVE_EXECUTION_HANDOFF',blocking_findings=blockers,
        frozen_source_inspection_only=True,can_launch=False,native_authority_issued=False,
        native_calls=0,gpu_queries=0,model_calls=0,original_native_actor_sources_unchanged=True,
        baseline_resolver_implemented=True,resolver_integrated_into_frozen_native_actor=False,
        activation_by_flag_flip_supported=False)


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO_NO_NATIVE',can_launch=False,
        baseline_resolver_implemented=True,actor_activation_implemented=False)


if __name__=='__main__':
    import sys
    if sys.argv[1:] not in ([],['--describe']):raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))
