"""One bounded raw E9 checkpoint read, without framework or model execution."""
from pathlib import Path
import hashlib,json,os,sys,time
ROOT=Path(__file__).absolute().parents[1]
PATH="checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar"
SIZE=1878148394
SHA="7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9"
def identity(s):
 return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def main():
 assert sys.argv[1:]==["--check"]
 output=ROOT/"logs/e242_checkpoint_io_baseline_20261013.json"
 assert not output.exists()
 path=ROOT/PATH;before=identity(path.stat());assert before["size"]==SIZE
 start=time.perf_counter();digest=hashlib.sha256();total=chunks=0
 with path.open("rb") as f:
  assert identity(os.fstat(f.fileno()))==before
  while True:
   assert time.perf_counter()-start<30,"CPU-only raw read observation bound"
   b=f.read(1<<20)
   if not b:break
   digest.update(b);total+=len(b);chunks+=1
  assert identity(os.fstat(f.fileno()))==before
 elapsed=time.perf_counter()-start
 assert identity(path.stat())==before
 value=dict(status="PASS_RAW_CHECKPOINT_IO_BASELINE" if total==SIZE and digest.hexdigest()==SHA else "FAIL_RAW_CHECKPOINT_IO_BASELINE",
  path=PATH,bytes=total,sha256=digest.hexdigest(),identity=before,elapsed_seconds=elapsed,chunks=chunks,
  chunk_bytes=1<<20,observer="monotonic deadline per chunk; no native process/argv/source-scope guard",
  CPU_observation_seconds=30,os_hard_timeout=False,arrays_decoded=False,checkpoint_deserialized=False,
  torch_imported=False,model_calls=0,gpu_queries=0,optimizer_updates=0,automatic_retries=0)
 with output.open("xb") as f:f.write((json.dumps(value,sort_keys=True)+chr(10)).encode("utf8"))
 print(json.dumps(value))
if __name__=="__main__":main()

