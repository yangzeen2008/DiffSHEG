"""Lossless bounded parent receipt representation; no new event/budget authority."""
from pathlib import Path
import ast,json,re,hashlib
ROOT=Path(__file__).absolute().parents[1]
def assign(text,name,value):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[name+' = '+value+'\n'];return ''.join(lines)
def main():
    old=json.loads((ROOT/'logs/e244_source_preparation_20261013.json').read_bytes())['mapping']
    mapping={p:re.sub(r'_v(\d+)(?=(?:_checks)?\.py$)',lambda m:'_v'+str(int(m[1])+1),p) for p in old.values()}
    candidates={};before={}
    for old,new in mapping.items():
        raw=(ROOT/old).read_bytes();st=(ROOT/old).stat();before[old]=(hashlib.sha256(raw).hexdigest(),st.st_mtime_ns,st.st_ctime_ns)
        text=raw.decode('utf8')
        for a,b in sorted(mapping.items(),key=lambda p:-len(p[0])):
            text=text.replace(a,b).replace(a[:-3].replace('/','.'),b[:-3].replace('/','.')).replace(a.rsplit('/',1)[-1][:-3],b.rsplit('/',1)[-1][:-3])
        text=text.replace('logs/e244_bounded_hash_cpu_20261013','logs/e247_parent_receipt_cpu_20261013').replace('logs/e244_native_entry_candidate_20261013','logs/e247_native_entry_candidate_20261013').replace('e244_','e247_')
        if old.endswith('native_reference_support_v4.py'):
            marker='\ndef read_json(path, max_bytes=2 << 20):'
            addition='''
def decode_parent_receipt(value, maximum):
    """Lossless JSON decoding with the pre-existing consumer bound, no authority."""
    import base64,zlib
    require(type(value) is dict and set(value)=={'schema','codec','decoded_bytes','decoded_sha256','payload_base64'}
        and value['schema']=='BOUND_PARENT_RECEIPT_ZLIB_V1' and value['codec']=='zlib', 'Closed compressed parent receipt')
    require(type(maximum) is int and 0 < maximum <= 4 << 20
        and type(value['decoded_bytes']) is int and 2 << 20 < value['decoded_bytes'] <= maximum,
        'Original four-MiB consumer decoded limit')
    require(type(value['payload_base64']) is str and len(value['payload_base64']) <= 2 << 20
        and type(value['decoded_sha256']) is str and len(value['decoded_sha256'])==64, 'Bounded encoded payload')
    packed=base64.b64decode(value['payload_base64'].encode('ascii'),validate=True)
    decoder=zlib.decompressobj();raw=decoder.decompress(packed,maximum+1)
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
        and len(raw)==value['decoded_bytes'] and len(raw)<=maximum
        and hashlib.sha256(raw).hexdigest()==value['decoded_sha256'], 'Complete original parent JSON bytes and SHA')
    def pairs(items):
        result={}
        for key,item in items:
            require(key not in result,'Duplicate decoded JSON key');result[key]=item
        return result
    value=json.loads(raw.decode('utf8'),object_pairs_hook=pairs,
        parse_constant=lambda unused:(_ for _ in ()).throw(ReferenceError('Nonfinite decoded parent JSON')))
    require((canonical(value)+'\\n').encode('utf8')==raw,'Exact canonical original decoded bytes')
    return value

def encode_parent_receipt(raw):
    import base64,zlib
    require(type(raw) is bytes and 2 << 20 < len(raw) <= 4 << 20,'Original consumer limit before parent compression')
    value=dict(schema='BOUND_PARENT_RECEIPT_ZLIB_V1',codec='zlib',decoded_bytes=len(raw),
        decoded_sha256=hashlib.sha256(raw).hexdigest(),payload_base64=base64.b64encode(zlib.compress(raw)).decode('ascii'))
    require((canonical(decode_parent_receipt(value,4<<20))+'\\n').encode('utf8')==raw,'Actual lossless encoder roundtrip')
    return (canonical(value)+'\\n').encode('utf8')
'''
            assert text.count(marker)==1;text=text.replace(marker,addition+marker)
            needle='    canonical(value)  # Also reject exponent overflow such as 1e400.\n    return value'
            assert text.count(needle)==1;text=text.replace(needle,"    canonical(value)  # Also reject exponent overflow such as 1e400.\n    if Path(path).name=='parent_receipt_v1.json' and type(value) is dict and value.get('schema')=='BOUND_PARENT_RECEIPT_ZLIB_V1':\n        value=decode_parent_receipt(value,min(max_bytes,4<<20))\n    return value")
            needle="    raw = (canonical(value) + '\\n').encode('utf8')\n    require(len(raw) <= 2 << 20, 'Bounded exclusive metadata publication')"
            assert text.count(needle)==1;text=text.replace(needle,"    raw = (canonical(value) + '\\n').encode('utf8')\n    if Path(path).name=='parent_receipt_v1.json' and len(raw)>2<<20:\n        raw=encode_parent_receipt(raw)\n    require(len(raw) <= 2 << 20, 'Bounded exclusive metadata publication')")
        if old.endswith('probe_development_sampling_native_entry_wiring_v6.py'):
            text=assign(text,'PREVIOUS',repr('logs/e244_bounded_hash_cpu_20261013'))
            text=assign(text,'PREVIOUS_FINAL',"dict(path=PREVIOUS+'/final_receipt_v1.json',bytes=31448,sha256='9a5b8c52ad0aa3a99fee193636c9252881f29398f449fb8e1e5fcf803d000fb7')")
            text=assign(text,'OLD_RECORD',repr('paper-workbench/records/2026-10-13-bounded-hash-budget-r2.md'))
            text=assign(text,'RECORD',repr('paper-workbench/records/2026-10-13-parent-receipt-codec.md'))
            text=text.replace("and final['runtime_result']=='FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'","and final['runtime_result']=='PASS_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY'")
            fn=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='_source_names')
            node=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='replacements' for t in n.targets))
            lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=['    replacements='+repr(mapping)+'\n'];text=''.join(lines)
        compile(text,str(ROOT/new),'exec',dont_inherit=True);assert not (ROOT/new).exists();candidates[new]=text.encode('utf8')
    for path,raw in candidates.items():
        with (ROOT/path).open('xb') as f:f.write(raw)
    for path,held in before.items():
        raw=(ROOT/path).read_bytes();st=(ROOT/path).stat();assert (hashlib.sha256(raw).hexdigest(),st.st_mtime_ns,st.st_ctime_ns)==held
    with (ROOT/'logs/e247_source_preparation_20261013.json').open('xb') as f:f.write((json.dumps(dict(mapping=mapping,old_sources_unchanged=True),sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(generated=len(candidates),old_sources_unchanged=True)))
if __name__=='__main__':main()
