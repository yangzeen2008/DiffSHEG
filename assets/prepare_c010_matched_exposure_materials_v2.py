"""Prepare restricted exposure banks and authenticated E9 baseline material; no models."""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_matched_exposure_materials_real_LAN_20261108_once_v2'
WORK = ROOT/'.lan-runtime/matched_exposure_materials_v2'
CONTEXT = ROOT/'logs/c010_matched_exposure_materials_CPU_20261108_v2/plan.json'
START = time.monotonic()
PRODUCED = set()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    require(len(raw) <= 1 << 20, 'Single scalar JSON1MiB')
    with (RUN/name).open('xb') as f:
        f.write(raw)
    PRODUCED.add((RUN/name).resolve())


def material_output_paths(run):
    top = {'claim.json','preflight_cpu.json','material_index.json','input_final_SHA.json',
           'result.json','STOP.json','Expose88.npz','Expose99.npz'}
    paths = {run/name for name in top}
    for start in (0, 1000, 2000, 3000, 4000):
        for seed in (1234, 4321):
            name = 'val_chain_%05d_seed_%s_E9' % (start, seed)
            for directory, suffix in (('captures','.npz'),('scoring_inputs','.npz'),
                                      ('scoring_inputs','.json'),('metrics','.json')):
                paths.add(run/'baseline'/directory/(name+suffix))
    paths.update(run/'baseline'/'fixed_risk'/('E9_rows_%03d.json'%i) for i in range(15))
    return paths


def install_material_audit(root, run, context, work, base, allowed, produced):
    outputs = material_output_paths(run)
    def audit(event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.fork', 'os.posix_spawn', 'socket.connect', 'socket.bind'):
            raise PermissionError('CPU reader cannot spawn/connect')
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'models', 'trainers'):
            raise PermissionError('No neural imports')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1] or '', args[2]
        writing = any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            require(p in outputs, 'Only exact current material outputs writable')
            require(bool(flags & os.O_EXCL) and not (flags & os.O_TRUNC), 'Exclusive create only')
        elif p.is_relative_to(root):
            library = p.is_relative_to(root/'.venv') or p.is_relative_to(base/'Lib') or p.is_relative_to(base/'DLLs') or p == base/'python39.zip'
            own_readback = p in outputs and p in produced
            require(str(p) in allowed or p == context or p == work/'monitor_ready.json' or library or own_readback,
                    'Unbound project read: '+str(p))
    sys.addaudithook(audit)
    return audit


def main():
    import psutil
    me = psutil.Process()
    plan = json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(plan['role'] == 'matched_exposure_materials_CPU_once', 'Exact role')
    require(sys.version_info[:3] == (3, 9, 13) and Path(sys.base_prefix).resolve() == Path(plan['runtime_base_prefix']).resolve(), 'Private Python identity')
    require(plan['remaining_wall_seconds'] == 150 and plan['owner_wall_seconds'] == 180, 'Frozen150/180 bounds')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid, create_time=me.create_time())
    save('claim.json', dict(identity=identity, nonce=plan['nonce']))
    allowed = {str(Path(e['path']).resolve()) for e in plan['input_bindings']}
    install_material_audit(ROOT, RUN, CONTEXT, WORK, Path(sys.base_prefix).resolve(), allowed, PRODUCED)
    peak = 0
    reads = []
    decoded_bytes = 0
    np = host = flags = restoration = None
    error = None
    pairing = {}
    rows = []
    final_hashes = []

    def check():
        nonlocal peak
        peak = max(peak, me.memory_info().rss)
        require(time.monotonic()-START < 150, 'Worker150 deadline')
        require(peak <= 2 << 30 and not me.children(recursive=True), 'CPU tree2GiB/no child')
        require(sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) <= 16 << 20, 'Material output16MiB')

    def original_function(path, name, ns):
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        require(len(nodes) == 1 and not nodes[0].decorator_list, 'Unique original hash function')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<original-hash-only>', 'exec'), ns)
        return ns[name]

    def decode(z, name, file):
        nonlocal decoded_bytes
        reads.append(dict(path=str(file), member=name, completed=False))
        value = z[name].copy()
        reads[-1].update(completed=True, shape=list(value.shape), dtype=value.dtype.str, bytes=value.nbytes)
        decoded_bytes += value.nbytes
        require(decoded_bytes <= 32 << 20 and value.dtype != object, 'Decoded input32MiB/no object')
        return value

    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START < 10, 'Current owner registration')
            time.sleep(.02)
        attach = json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid'] == me.pid and attach['nonce'] == plan['nonce'], 'Current monitor identity')
        check()
        resource = dict(available_RAM_bytes=psutil.virtual_memory().available, available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json', resource)
        require(resource['available_RAM_bytes'] >= 4 << 30 and resource['available_disk_bytes'] >= 16 << 30, 'CPU RAM4GiB/disk16GiB')
        require(sum(e['bytes'] for e in plan['input_bindings']) <= 32 << 20, 'Bound input32MiB')
        for e in plan['input_bindings']:
            check()
            p = Path(e['path'])
            require(p.resolve() == p and not p.is_symlink() and p.stat().st_size == e['bytes'] and sha(p) == e['sha256'], 'Input SHA/size/path: '+str(p))
        import numpy as numpy
        np = numpy
        host = (random.getstate(), np.random.get_state())
        flags = np.geterr()
        hns = {'__name__':'current_material_assembly'}
        exec(compile(Path(plan['helper_source']).read_text(encoding='utf-8'),'<material-assembly>','exec'),hns)
        def read_json(e):
            require(e['bytes']<=1<<20,'Bounded metadata JSON')
            return json.loads(Path(e['path']).read_text(encoding='utf-8'))
        features_e, labels_e = plan['features'], plan['labels']
        packages=[]
        for e in (features_e,labels_e):
            with np.load(e['path'],allow_pickle=False) as z:
                packages.append({name:decode(z,name,e['path']) for name in z.files})
        features,labels=packages
        complete=read_json(plan['generation_complete'])
        require(len(complete['receipts'])==30,'Original completed all30')
        material=dict(status='COMPLETE_MATCHED_EXPOSURE_BANK_AND_BASELINE_IDENTITIES',
                      banks={},baseline=dict(captures=[],jobs=[],metrics=[],risk_parts=[]),new_model_calls=0,new_measurements=0)
        for arm,indices in [('Expose88',[0,1,2,3]),('Expose99',[1000,1001,1002,1003])]:
            check()
            bank,details=hns['assemble'](np,features,labels,indices)
            matches=[r for r in complete['receipts'] if r['track']=='E9' and r['case_id'].startswith('val_chain_%05d_seed_'%indices[0])]
            require(len(matches)==2 and all(r['conditions_sha256']==details['conditions_sha256'] for r in matches),'Exact original four-window conditions')
            path=RUN/(arm+'.npz')
            with path.open('xb') as f:np.savez(f,**bank)
            PRODUCED.add(path.resolve())
            with np.load(path,allow_pickle=False) as z:
                require(set(z.files)==set(bank),'Exact restricted bank members')
                require(all(np.array_equal(z[k],v) and z[k].dtype==v.dtype for k,v in bank.items()),'Bank on-disk exact readback')
            binding=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
            require(binding['bytes']<=1<<20,'Single four-window bank1MiB')
            material['banks'][arm]=dict(binding=binding,identity=details,scientific_arm=arm,allowed_training_role_only=arm)
            rows.append(arm)
        del packages,features,labels,bank
        def copy_bound(e,relative):
            check()
            source=Path(e['path']);raw=source.read_bytes()
            require(len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'],'Exact opaque baseline source')
            target=RUN/relative;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:f.write(raw)
            PRODUCED.add(target.resolve())
            require(sha(target)==e['sha256'],'Exact baseline disk copy')
            return dict(path=str(target),bytes=len(raw),sha256=e['sha256'])
        jobs=read_json(plan['scoring_jobs'])['jobs']
        origin={e['path']:e for e in plan['baseline_files']}
        for row in complete['receipts']:
            if row['track']!='E9':continue
            require(row['status']=='GENERATION_COMPLETE' and row['frames']==60 and row['mode']=='cold_self_history'
                    and row['label_payload_reads']==0,'Original E9 generation policy')
            case=row['case_id'];name=case+'_E9'
            old=row['file'];require(old==origin[old['path']],'Capture proof')
            copied=copy_bound(old,'baseline/captures/'+name+'.npz')
            receipt=dict(row,file=copied,carried_current_task=True,original_file=old)
            material['baseline']['captures'].append(receipt)
            job=[j for j in jobs if j['case_id']==case and j['track']=='E9']
            require(len(job)==1,'Unique original baseline score job');job=job[0]
            bundle=copy_bound(origin[job['bundle']['path']],'baseline/scoring_inputs/'+name+'.npz')
            meta=copy_bound(origin[job['metadata']['path']],'baseline/scoring_inputs/'+name+'.json')
            metric_e=next(e for e in plan['baseline_files'] if Path(e['path']).parent.name=='metrics' and Path(e['path']).stem==name)
            packet=read_json(metric_e)
            require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'
                    and packet['input_bundle_sha256']==bundle['sha256'] and packet['metadata_sha256']==meta['sha256'],'Existing E9 metric lineage')
            metric=copy_bound(metric_e,'baseline/metrics/'+name+'.json')
            material['baseline']['jobs'].append(dict(case_id=case,track='E9',bundle=bundle,metadata=meta))
            material['baseline']['metrics'].append(dict(case_id=case,track='E9',binding=metric))
        require(len(material['baseline']['captures'])==len(material['baseline']['metrics'])==10,'All ten unchanged E9 baselines')
        risk_index=read_json(plan['risk_index']);risk_completion=read_json(plan['risk_completion'])
        require(risk_index['rows']==11136 and risk_completion['risk_root_calls']==768 and risk_completion['rows']==11136
                and risk_completion['phase_RNG_restored'] is True and risk_completion['optimizer_constructed'] is False,'Complete existing fixed-risk proof')
        state=[x for x in risk_completion['model_states'] if x['track']=='E9']
        require(len(state)==1 and state[0]['root_calls']==256
                and state[0]['before_sha256']==state[0]['after_sha256']==plan['parent_model_sha256'],'Original E9 risk model identity')
        risk_rows=[];parsed=0
        for e in plan['risk_parts']:
            require(e in risk_index['parts'],'Risk part bound by authenticated original index')
            values=read_json(e);parsed+=len(values)
            risk_rows.extend(row for row in values if row['track']=='E9')
        require(len(risk_rows)==3712,'Exactly current E9 risk rows only')
        for part in range(0,len(risk_rows),256):
            relative='baseline/fixed_risk/E9_rows_%03d.json'%(part//256)
            raw=json.dumps(risk_rows[part:part+256],indent=2,allow_nan=False).encode()
            target=RUN/relative;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:f.write(raw)
            PRODUCED.add(target.resolve())
            material['baseline']['risk_parts'].append(dict(path=str(target),bytes=len(raw),sha256=sha(target)))
        material['baseline'].update(carried_generation_root_calls=8000,carried_risk_root_calls=256,carried_risk_rows=3712,
            E9_model_state=state[0],risk_rows_digest=hns['digest'](risk_rows),original_risk_index=plan['risk_index'],
            original_risk_completion=plan['risk_completion'],original_index_row_digest=risk_index['row_canonical_sha256'],
            risk_json_rows_parsed=parsed,new_risk_forwards=0,old_neural_final_RNG_flags='UNKNOWN_PRESERVED')
        save('material_index.json',material)
        check()
    except BaseException as exc:
        error = repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host[0]); np.random.set_state(host[1]); np.seterr(**flags)
                restoration = dict(RNG=random.getstate() == host[0] and pickle.dumps(np.random.get_state(), protocol=4) == pickle.dumps(host[1], protocol=4), numpy_error_flags=np.geterr() == flags)
                require(all(restoration.values()), 'CPU state restoration')
            except BaseException as exc:
                error = (error or '') + ' RESTORATION '+repr(exc)
        try:
            for e in plan['input_bindings']:
                final_hashes.append(dict(path=e['path'], match=Path(e['path']).stat().st_size == e['bytes'] and sha(e['path']) == e['sha256']))
            require(all(e['match'] for e in final_hashes), 'Final input SHA unchanged')
            save('input_final_SHA.json', dict(files=final_hashes, match=True))
        except BaseException as exc:
            error = (error or '') + ' FINAL_SHA '+repr(exc)
        gc.collect()
        elapsed = time.monotonic()-START
        if elapsed >= 150 and error is None:
            error = 'Worker150 terminal deadline'
        report = dict(status='COMPLETE_MATCHED_EXPOSURE_MATERIALS_NOT_RESEARCH' if error is None else 'STOP_NO_AUTOMATIC_RETRY', error=error,
            identity=identity, nonce=plan['nonce'], decoded_members=reads, decoded_bytes=decoded_bytes, banks_completed=len(rows), groups_completed=len(rows), preparation_only=True,
            state_restoration=restoration, max_RSS_bytes=peak, elapsed_seconds=elapsed, model_calls=0, GPU_calls=0, VJP=0, updates=0,
            generation=0, quality_scores=0, historical_neural_RNG_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json', report)
    if error:
        raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'], identity=identity, groups=len(rows))), flush=True)


if __name__ == '__main__':
    main()
