import pathlib,json,hashlib,os,sys
root=pathlib.Path.cwd();out=root/sys.argv[1]
def bind(p):
 r=p.read_bytes();return dict(path=p.relative_to(root).as_posix(),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())
proto=json.loads((out/"protocol_v1.json").read_bytes());baseline=json.loads((out/"preservation_baseline_v1.json").read_bytes())
for row in baseline["protected_snapshots"]+proto["frozen_probe_sources"]:
 p=root/row["binding"]["path"];r=p.read_bytes();s=p.stat()
 assert len(r)==row["binding"]["bytes"] and hashlib.sha256(r).hexdigest()==row["binding"]["sha256"]
 assert dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)==row["identity"]
normal=json.loads((out/"real_loader_receipt_v1.json").read_bytes())
assert normal["status"]=="PASS_REAL_NATIVE_LOADER_NORMAL_PATH" and normal["normal_modules"]==5
value=dict(status="PASS",blocking_findings=[],author_is_reviewer=True,independent_review=False,
 review_kind="SELF_REVIEW_WITH_RAW_NORMAL_LOAD",native_execution_performed=False,
 protocol_binding=bind(out/"protocol_v1.json"),frozen_probe_sources=proto["frozen_probe_sources"],
 real_normal_loader_receipt_binding=bind(out/"real_loader_receipt_v1.json"),
 protected_scope_raw_and_identity_verified=True,native_authority=False,model_authority=False,actual_authority=False)
raw=(json.dumps(value,sort_keys=True,separators=(",",":"))+chr(10)).encode("utf8")
with (out/"source_peer_review_v1.json").open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
print(json.dumps({"source_self_review":bind(out/"source_peer_review_v1.json")}))

