"""One local byte-only publication continuation; no research or remote replay."""
import gzip,hashlib,io,json,lzma,tarfile,time
from pathlib import Path
import psutil
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
OUT=P/'publication_lossless_v1'
FILTERS=[dict(id=lzma.FILTER_LZMA2,dict_size=16<<20,mode=lzma.MODE_FAST,mf=lzma.MF_HC4,nice_len=64,depth=8)]
def bind(q):
    b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
class CappedOutput:
    def __init__(self,raw,check,maximum=4<<20):self.raw=raw;self.check=check;self.total=0;self.maximum=maximum
    def write(self,b):
        self.check();assert self.total+len(b)<=self.maximum,'Publication archive4MiB cap'
        n=self.raw.write(b);assert n==len(b);self.total+=n;return n
    def flush(self):self.raw.flush()
class DigestReader:
    def __init__(self,raw,check):self.raw=raw;self.check=check;self.h=hashlib.sha256();self.total=0
    def read(self,n=-1):
        self.check();b=self.raw.read(n);self.h.update(b);self.total+=len(b);return b
def write_archive(raw,items,check):
    cap=CappedOutput(raw,check);members=[]
    with lzma.LZMAFile(cap,'w',format=lzma.FORMAT_XZ,check=lzma.CHECK_CRC64,filters=FILTERS)as compressed:
        with tarfile.open(fileobj=compressed,mode='w|',format=tarfile.USTAR_FORMAT)as archive:
            for item in items:
                name=item['name'];assert Path(name).name==name
                info=tarfile.TarInfo(name);info.size=item['bytes'];info.mtime=0;info.mode=0o600;info.uid=info.gid=0
                with item['open']()as source:
                    reader=DigestReader(source,check);archive.addfile(info,reader);assert reader.read(1)==b''and reader.total==info.size
                    members.append(dict(name=name,bytes=reader.total,sha256=reader.h.hexdigest()))
    return members,cap.total
def verify_archive(raw,members,check):
    seen=[]
    with tarfile.open(fileobj=raw,mode='r|xz')as archive:
        for info in archive:
            assert info.isfile();source=archive.extractfile(info);h=hashlib.sha256();count=0
            while True:
                check();b=source.read(65536)
                if not b:break
                h.update(b);count+=len(b)
            seen.append(dict(name=info.name,bytes=count,sha256=h.hexdigest()))
    assert seen==members
    return seen
def main():
    started=time.monotonic();stop=json.loads((P/'analysis_publication_STOP.json').read_text('utf-8'))
    definition=json.loads((P/'publication_continuation_definition.json').read_text('utf-8'))
    assert bind(Path(__file__))==definition['source']and bind(P/'analysis_publication_STOP.json')==definition['prior_STOP']
    for b in stop['complete_raw_files']:assert bind(Path(b['path']))==b
    OUT.mkdir(exist_ok=False);me=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,me.memory_info().rss);assert time.monotonic()-started<60 and peak<=2<<30
    def save(n,v):
        with(OUT/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
    try:
        sizes={x['path']:x['gzip_ISIZE']for x in stop['expanded_csv_metadata']};items=[]
        for b in stop['complete_raw_files']:
            q=Path(b['path']);compressed=q.suffix=='.gz';size=sizes[str(q)]if compressed else b['bytes']
            items.append(dict(name=q.name[:-3]if compressed else q.name,bytes=size,
                open=(lambda q=q:gzip.open(q,'rb'))if compressed else(lambda q=q:q.open('rb'))))
        archive=OUT/'complete_original_scalar_tables.tar.xz'
        with archive.open('xb')as raw:members,count=write_archive(raw,items,check)
        with archive.open('rb')as raw:verified=verify_archive(raw,members,check)
        for b in stop['complete_raw_files']:assert bind(Path(b['path']))==b
        result=dict(status='COMPLETE_LOSSLESS_LOCAL_PUBLICATION_NOT_NEW_SCIENTIFIC_COMPUTATION',archive=bind(archive),members=verified,
            input_compressed_bytes=stop['actual_output_bytes'],output_archive_bytes=count,cap_bytes=4<<20,
            original_analysis_native_exit=1,original_STOP_and_raw_files_preserved=True,float_values_or_table_rows_recomputed=False,
            new_neural_physical_Q_remote_calls=0,new_research_budget=0,old_runtime_and_budget_unknowns='PRESERVED',
            identity=dict(pid=me.pid,create_time=me.create_time()),peak_RSS_bytes=peak,local_archival_seconds=time.monotonic()-started)
        save('result.json',result)
        save('delivery_manifest.json',dict(files=[bind(q)for q in OUT.iterdir()if q.is_file()],old_raw_bindings=stop['complete_raw_files']))
        print(json.dumps(dict(status=result['status'],archive_bytes=count,seconds=result['local_archival_seconds'])),flush=True)
    except BaseException as exc:
        save('STOP.json',dict(status='STOP_LOCAL_LOSSLESS_PUBLICATION',error=repr(exc),elapsed_seconds=time.monotonic()-started,peak_RSS_bytes=peak,
            new_model_or_physical_Q_remote_calls=0,old_source_STOP_and_raw_files_preserved=True));raise
if __name__=='__main__':main()
