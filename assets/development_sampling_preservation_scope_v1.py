"""Pure bound-metadata ancestry for a current CPU preservation scope.

This verifier performs no file I/O and issues no capability. The CPU preparer
and independent reviewer capture the physical raw/id5 facts separately. Prior
raw archive evidence is embedded in the current bound CPU protocol, so every
reader can derive the same exact history union without a historical count.
"""
import base64
import copy
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath

SCHEMA = 'development_sampling_preservation_scope_v1'
SOURCE = 'assets/development_sampling_preservation_scope_v1.py'
CONTRACT_KEYS = {'schema','prior_final_binding','prior_baseline_binding',
    'prior_record_binding','scope_files','scope_bytes','manifest_sha256',
    'derivation','physical_custody_verified','native_authority'}
EVIDENCE_KEYS = {'prior_final_raw_base64','prior_baseline_raw_base64',
    'prior_artifact_snapshots','prior_record_snapshot'}
DERIVATION = 'PRIOR_BASELINE_UNION_PRIOR_SOURCES_CLOSED_ARTIFACTS_AND_IMMUTABLE_RECORD'


def require(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=True,allow_nan=False).encode('utf8')


def strict_json(raw):
    require(type(raw) is bytes and 0 < len(raw) <= 4 << 20,'Bounded prior metadata raw')
    def pairs(items):
        value = {}
        for key,item in items:
            require(key not in value,'Unique prior metadata JSON keys')
            value[key] = item
        return value
    return json.loads(raw.decode('utf8'),object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Finite prior metadata')))


def binding(value, *, history=False):
    require(type(value) is dict and set(value)=={'path','bytes','sha256'},'Exact preservation binding')
    path=value['path']
    require(type(path) is str and 0<len(path)<=1024 and not any(c in path for c in '\x00\n\r'),
        'Bounded plain preservation path declaration')
    relative=type(path) is str and bool(path) and '\\' not in path and ':' not in path \
        and not PurePosixPath(path).is_absolute() and '..' not in PurePosixPath(path).parts \
        and PurePosixPath(path).as_posix()==path
    original_windows=type(path) is str and bool(path) and PureWindowsPath(path).is_absolute() \
        and bool(PureWindowsPath(path).drive) and '..' not in PureWindowsPath(path).parts
    require(relative or history and original_windows,'Original history path or confined current binding')
    require(type(value['bytes']) is int and 0<=value['bytes']<=16<<20
        and type(value['sha256']) is str and len(value['sha256'])==64
        and all(c in '0123456789abcdef' for c in value['sha256']), 'Typed preservation raw binding')
    return copy.deepcopy(value)


def snapshot(value, *, history=True):
    require(type(value) is dict and set(value)=={'binding','identity'},'Exact preservation snapshot')
    bound=binding(value['binding'],history=history); identity=value['identity']
    require(type(identity) is dict and set(identity)=={'device','inode','size','mtime_ns','ctime_ns'}
        and all(type(v) is int and v>=0 for v in identity.values())
        and identity['size']==bound['bytes'],'Typed five-field preservation identity')
    return copy.deepcopy(value)


def rows(values, *, history=True):
    require(type(values) is list and values,'Nonempty preservation snapshots')
    result=[snapshot(v,history=history) for v in values]; paths=[v['binding']['path'] for v in result]
    require(paths==sorted(set(paths)),'Sorted unique preservation snapshot paths')
    return result


def raw_join(raw, bound):
    binding(bound)
    require(type(raw) is bytes and len(raw)==bound['bytes']
        and hashlib.sha256(raw).hexdigest()==bound['sha256'],'Original prior metadata raw join')
    return strict_json(raw)


def decoded(value):
    require(type(value) is str and 0<len(value)<=6<<20,'Bounded prior raw base64 declaration')
    raw=base64.b64decode(value.encode('ascii'),validate=True)
    require(base64.b64encode(raw).decode('ascii')==value,'Canonical prior raw base64')
    return raw


def derive(prior_final_binding, evidence):
    """Derive rows from bound prior raw, preserving overlap identities exactly."""
    prior_final_binding=binding(prior_final_binding)
    require(type(evidence) is dict and set(evidence)==EVIDENCE_KEYS,'Closed prior scope evidence')
    final=raw_join(decoded(evidence['prior_final_raw_base64']),prior_final_binding)
    require(type(final) is dict and final.get('archive_complete') is True
        and final.get('status')=='COMPLETE_CURRENT_NATIVE_ENTRY_WIRING_CPU_ARCHIVE'
        and final.get('runtime_result') in ('PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY',
            'FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'),'Completed prior archive, without upgrading its verdict')
    namespace=prior_final_binding['path'].rsplit('/',1)[0]
    require(prior_final_binding['path']==namespace+'/final_receipt_v1.json','Original prior final path')
    artifacts=final['artifact_bindings']
    require(type(artifacts) is list and artifacts,'Declared prior closed artifacts')
    artifact_bindings=[binding(v) for v in artifacts]
    paths=[v['path'] for v in artifact_bindings]
    require(paths==sorted(set(paths)) and prior_final_binding['path'] not in paths
        and all(v['path'].rsplit('/',1)[0]==namespace for v in artifact_bindings),
        'Unique confined prior archive membership')
    baseline_bindings=[v for v in artifact_bindings if v['path']==namespace+'/preservation_baseline_v1.json']
    require(len(baseline_bindings)==1,'One original prior preservation baseline')
    prior_baseline_binding=baseline_bindings[0]
    baseline=raw_join(decoded(evidence['prior_baseline_raw_base64']),prior_baseline_binding)
    require(type(baseline) is dict and set(baseline)=={'protected_snapshots','protected_files',
        'formal_thesis_body','mutable_workbench_before'},'Original closed prior baseline')
    inherited=rows(baseline['protected_snapshots'])
    require(baseline['protected_files']==[v['binding'] for v in inherited],'Prior flat and identity declarations join')
    formal=binding(baseline['formal_thesis_body'])
    require(final['formal_thesis_body']==formal,'Prior archive preserves its original thesis body')
    history=final['protected_history_after']
    require(type(history) is dict and type(history.get('files')) is int
        and history['files']==len(inherited) and type(history.get('bytes')) is int
        and history['bytes']==sum(v['binding']['bytes'] for v in inherited)
        and history.get('raw_sha256_unchanged') is True
        and history.get('identity_five_fields_unchanged') is True,'Prior completed history receipt joins original baseline')
    sources=rows(final['source_snapshots'],history=False)
    require(len(sources)<=128 and all(v['binding']['bytes']<=1<<20 for v in sources)
        and sum(v['binding']['bytes'] for v in sources)<=16<<20,'Prior source caps remain distinct from history count')
    held_artifacts=rows(evidence['prior_artifact_snapshots'],history=False)
    expected=sorted(artifact_bindings+[prior_final_binding],key=lambda v:v['path'])
    require([v['binding'] for v in held_artifacts]==expected,'Exact prior closed artifacts plus original final')
    docs=final['documentation_bindings']
    require(type(docs) is list and len(docs)==8,'Prior eight-document archive declaration')
    doc_bindings=[binding(v) for v in docs]
    require(len({v['path'] for v in doc_bindings})==8,'Distinct prior document paths')
    record_bindings=[v for v in doc_bindings if v['path'].startswith('paper-workbench/records/')
        and v['path'].endswith('.md') and not v['path'].endswith('/README.md')]
    require(len(record_bindings)==1,'Unique immutable prior outcome record')
    record=snapshot(evidence['prior_record_snapshot'],history=False)
    require(record['binding']==record_bindings[0],'Immutable prior record raw declaration joins prior final')
    merged={}
    for row in inherited+sources+held_artifacts+[record]:
        path=row['binding']['path']
        require(path not in merged or merged[path]==row,'Overlapping original raw and identity custody remain exact')
        merged[path]=row
    result=[merged[path] for path in sorted(merged)]
    require(formal['path'] in merged and merged[formal['path']]['binding']==formal,'Original formal body remains in history union')
    return result,prior_baseline_binding,record['binding'],formal,doc_bindings


def make_contract(derived, prior_final_binding, prior_baseline_binding, prior_record_binding):
    return dict(schema=SCHEMA,prior_final_binding=binding(prior_final_binding),
        prior_baseline_binding=binding(prior_baseline_binding),prior_record_binding=binding(prior_record_binding),
        scope_files=len(derived),scope_bytes=sum(v['binding']['bytes'] for v in derived),
        manifest_sha256=hashlib.sha256(encoded(derived)).hexdigest(),derivation=DERIVATION,
        physical_custody_verified=False,native_authority=False)


def verify_scope(cpu_protocol, current_baseline):
    require(type(cpu_protocol) is dict and type(current_baseline) is dict,'Explicit CPU scope metadata')
    contract=cpu_protocol['preservation_scope_contract']; evidence=cpu_protocol['preservation_scope_evidence']
    require(type(contract) is dict and set(contract)==CONTRACT_KEYS,'Closed current preservation scope contract')
    require(type(contract['scope_files']) is int and contract['scope_files']>0
        and type(contract['scope_bytes']) is int and contract['scope_bytes']>=0,
        'Typed derived preservation count and bytes')
    require(contract['physical_custody_verified'] is False and contract['native_authority'] is False,
        'Scope metadata cannot declare physical custody or native authority, including integer aliases')
    require(contract['prior_final_binding']==cpu_protocol['prior_final_binding'],'Current protocol carries the original prior final pointer')
    derived,prior_baseline,record,formal,prior_docs=derive(contract['prior_final_binding'],evidence)
    require(contract==make_contract(derived,contract['prior_final_binding'],prior_baseline,record),
        'Current count and manifest derived from exact prior bound archive union')
    require(set(current_baseline)=={'protected_snapshots','protected_files','formal_thesis_body','mutable_workbench_before'},
        'Current closed preservation baseline')
    actual=rows(current_baseline['protected_snapshots'])
    require(actual==derived and current_baseline['protected_files']==[v['binding'] for v in actual]
        and current_baseline['formal_thesis_body']==formal,'Current original baseline is the complete derived history union')
    require(type(current_baseline['mutable_workbench_before']) is list
        and current_baseline['mutable_workbench_before']==prior_docs,
        'Current mutable document bindings exactly join the original prior archive')
    for value in current_baseline['mutable_workbench_before']:binding(value)
    return dict(schema=SCHEMA,derived_scope_current_verified=True,
        current_preservation_scope_files=len(actual),current_preservation_scope_bytes=contract['scope_bytes'],
        manifest_sha256=contract['manifest_sha256'],physical_custody_verified=False,native_authority=False)


def build_scope(current_baseline, *, prior_final_binding, prior_final_raw, prior_baseline_raw,
        prior_artifact_snapshots, prior_record_snapshot):
    require(type(prior_final_raw) is bytes and type(prior_baseline_raw) is bytes,'Explicit held prior archive raw')
    evidence=dict(prior_final_raw_base64=base64.b64encode(prior_final_raw).decode('ascii'),
        prior_baseline_raw_base64=base64.b64encode(prior_baseline_raw).decode('ascii'),
        prior_artifact_snapshots=copy.deepcopy(prior_artifact_snapshots),
        prior_record_snapshot=copy.deepcopy(prior_record_snapshot))
    derived,baseline,record,unused,unused_docs=derive(prior_final_binding,evidence)
    contract=make_contract(derived,prior_final_binding,baseline,record)
    cpu=dict(prior_final_binding=prior_final_binding,preservation_scope_contract=contract,
        preservation_scope_evidence=evidence)
    verify_scope(cpu,current_baseline)
    return dict(contract=contract,evidence=evidence)
