"""Execute actual stdlib Gate/actor definitions and their real ownership validators."""
from pathlib import Path
import ast
import hashlib
import json
import os
import struct
import sys
import types

def _stable_code_key(code):
    """Compare content, including locations; immutable reference sharing is irrelevant."""
    nodes = 0
    size = 0
    def value(item, depth):
        nonlocal nodes, size
        nodes += 1
        if depth > 64 or nodes > 100000:
            raise ValueError("Code-content traversal budget")
        kind = type(item)
        if item is None:
            return ("none",)
        if item is Ellipsis:
            return ("ellipsis",)
        if kind is bool:
            return ("bool", item)
        if kind is int:
            size += max(1, (item.bit_length()+7)//8)
            result = ("int", item)
        elif kind is float:
            result = ("float", struct.pack("!d", item))
            size += 8
        elif kind is complex:
            result = ("complex", struct.pack("!dd", item.real, item.imag))
            size += 16
        elif kind in (str, bytes):
            size += len(item.encode("utf8", "surrogatepass")) if kind is str else len(item)
            result = ("str" if kind is str else "bytes", item)
        elif kind in (tuple, frozenset):
            children = tuple(value(part, depth+1) for part in item)
            result = ("tuple", children) if kind is tuple else ("frozenset", tuple(sorted(children)))
        elif kind is types.CodeType:
            result = ("code", tuple(value(getattr(item, name), depth+1) for name in (
                "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals",
                "co_stacksize", "co_flags", "co_code", "co_consts", "co_names", "co_varnames",
                "co_filename", "co_name", "co_firstlineno", "co_lnotab", "co_freevars", "co_cellvars")))
        else:
            raise ValueError("Unsupported compiled constant type: "+kind.__name__)
        if size > 4 << 20:
            raise ValueError("Code-content byte budget")
        return result
    if type(code) is not types.CodeType:
        raise ValueError("Original CodeType required")
    return value(code, 0)

ROOT = Path(__file__).absolute().parents[1]
CPU = ROOT/"logs/e239_stable_native_loader_cpu_20261013"
GATE_SOURCE = "assets/development_sampling_native_activation_gate_v3.py"
GATE_MODULE = GATE_SOURCE[:-3].replace("/",".")
ACTORS = ("assets/probe_development_sampling_native_model_init_v20.py",
    "assets/development_sampling_native_model_init_parent_v20.py",
    "assets/development_sampling_native_model_init_worker_v20.py",
    "assets/development_sampling_native_model_init_bootstrap_v20.py")

def binding(path,raw):
    return {"path":path.relative_to(ROOT).as_posix(),"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}

def original(row):
    path=ROOT/row["binding"]["path"]
    info=path.stat()
    identity=dict(device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
    raw=path.read_bytes()
    after=path.stat()
    assert identity==row["identity"] and binding(path,raw)==row["binding"]
    assert (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)==(
        info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    return raw

def held_module(path,row):
    raw=original(row)
    name=path[:-3].replace("/",".")
    assert name not in sys.modules
    module=types.ModuleType(name)
    module.__file__=str(ROOT/path)
    module.__package__="assets"
    module.__cached__=None
    sys.modules[name]=module
    compiled=compile(raw,module.__file__,"exec",dont_inherit=True)
    exec(compiled,vars(module))
    assert original(row)==raw
    module.__held_source_binding__=dict(row["binding"])
    module.__held_source_identity__=dict(row["identity"])
    module.__held_source_namespace__=vars(module)
    module.__held_source_code__=compiled
    names={n.name for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
    if path==GATE_SOURCE:
        names|={"_KEY","_TOKENS","NativeEntryToken"}
    module.__held_source_ownership__={"namespace":vars(module),"originals":{n:vars(module)[n] for n in names}}
    return module,raw

def verify_gate(module,raw,row):
    assert sys.modules[GATE_MODULE] is module
    assert module.__held_source_namespace__ is vars(module)
    compiled=compile(raw,module.__file__,"exec",dont_inherit=True)
    assert _stable_code_key(module.__held_source_code__)==_stable_code_key(compiled)
    candidates={}
    def collect(code):
        for item in code.co_consts:
            if type(item) is types.CodeType:
                candidates.setdefault((item.co_name,item.co_firstlineno),[]).append(_stable_code_key(item))
                collect(item)
    collect(compiled)
    checked=0
    def check(fn):
        nonlocal checked
        assert type(fn) is types.FunctionType and fn.__globals__ is vars(module)
        assert _stable_code_key(fn.__code__) in candidates[(fn.__code__.co_name,fn.__code__.co_firstlineno)]
        checked+=1
    for node in ast.parse(raw).body:
        if isinstance(node,ast.FunctionDef):
            check(vars(module)[node.name])
        elif isinstance(node,ast.ClassDef):
            cls=vars(module)[node.name]
            assert cls.__module__==GATE_MODULE
            for member in node.body:
                if isinstance(member,ast.FunctionDef):
                    fn=vars(cls)[member.name]
                    if isinstance(fn,(classmethod,staticmethod)):fn=fn.__func__
                    if isinstance(fn,property):
                        for part in (fn.fget,fn.fset,fn.fdel):
                            if part is not None:check(part)
                    else:check(fn)
    anchors=module.__held_source_ownership__
    assert all(vars(module)[key] is val for key,val in anchors["originals"].items())
    assert len(module._TOKENS)==0
    assert module._RUNTIME_ISSUED is module._ARCHIVE_ISSUED is module._PUBLICATION_ATTEMPTED is False
    return checked

def main():
    assert sys.argv[1:]==["--check"]
    assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
    assert tuple(sys.version_info[:3])==(3,9,13)
    raw=(CPU/"protocol_v1.json").read_bytes()
    protocol=json.loads(raw)
    pb=binding(CPU/"protocol_v1.json",raw)
    rows={r["binding"]["path"]:r for r in protocol["frozen_probe_sources"]}
    assert not (ROOT/"logs/e239_native_entry_candidate_20261013").exists()
    gate,source=held_module(GATE_SOURCE,rows[GATE_SOURCE])
    checked=verify_gate(gate,source,rows[GATE_SOURCE])
    observations=[{"source_binding":rows[GATE_SOURCE]["binding"],"actual_module_definitions_executed":True,"source_functions_checked":checked,"normal_load_valid":True}]
    for path in ACTORS:
        actor,actor_raw=held_module(path,rows[path])
        assert actor._verify_activation_gate_namespace(gate,source,rows[GATE_SOURCE]) is gate
        assert original(rows[path])==actor_raw
        observations.append({"source_binding":rows[path]["binding"],"actual_module_definitions_executed":True,"real_gate_validator_called":True,"normal_load_valid":True})
    assert gate._RUNTIME_ISSUED is gate._ARCHIVE_ISSUED is gate._PUBLICATION_ATTEMPTED is False
    assert len(gate._TOKENS)==0
    assert not any(name.split(".")[0] in ("torch","numpy","psutil","models","datasets","trainers") for name in sys.modules)
    receipt={"status":"PASS_REAL_NATIVE_LOADER_NORMAL_PATH","protocol_binding":pb,
        "actual_sources":observations,"normal_modules":5,"actual_actor_validator_calls":4,
        "mock_callbacks":0,"issued_tokens":0,"model_calls":0,"gpu_queries":0,"optimizer_updates":0,
        "native_namespace_absent":True,"independent_review":False,"review_kind":"SELF_REVIEW_WITH_RAW_NORMAL_LOAD"}
    raw=(json.dumps(receipt,sort_keys=True,separators=(",",":"))+chr(10)).encode("utf8")
    with (CPU/"real_loader_receipt_v1.json").open("xb") as stream:
        assert stream.write(raw)==len(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(receipt))

if __name__=="__main__":
    main()

