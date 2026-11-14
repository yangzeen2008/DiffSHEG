"""Score the three new v2 captures after the owned generation worker has exited."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from contextlib import closing

import psutil

from assets import c010_e9_tail_order_local as pair
from assets import c010_e9_tail_order_local_v2 as v2
from utils.c010_es_owned_process import Identity, WindowsJob


OUT = pair.ROOT / 'logs/c010_fm_e9_tail_order_score_recovery_LOCAL_20261112_v1'
SOURCE = v2.OUT
BOUND = {
    'claim.json': '6c23fba2acffd704aefc4ffe1fa235888b7d1817759cbaeb19c465e3a117c86a',
    'worker_exit.json': 'c5fe16bb03c4e8443d017bade1c0703983bbdaf870465e9f8eb5f3c0d62d199a',
    'generate_lifecycle.json': '3d016fbfb06a42e54d3dd675b398d58a9084938e0847e27b01b60b74587913ff',
    'STOP.json': 'e19b81f9b9e67837caed054c07bfba94f98c7d197a7eee7ab05a743357281e51',
    'generate.log': '075474c3637ebf51e9f0c2d511632fcc2f2c87b18e6b02ebbe472c8fde7cbc09',
    'resources.jsonl': '10845a6fb462cdeaf244b5351452f623ab107f5bc188691db380f4b0df752711',
}


def read(path):
    return json.loads(path.read_text('utf8'))


def freeze(info):
    import numpy as np

    for name, sha in BOUND.items():
        pair.require(pair.file_hash(SOURCE/name) == sha, f'Frozen v2 {name}')
    claim, worker, life = (read(SOURCE/name) for name in ('claim.json', 'worker_exit.json', 'generate_lifecycle.json'))
    pair.require(claim['runner_sha256'] == pair.file_hash(v2.__file__) and claim['admission_sha256'] == pair.ADMISSION_SHA,
                 'Frozen generation source')
    pair.require(worker['fields'] == 2400 and worker['failure'] is None and worker['label_reads'] == 0
                 and worker['rng_restored'] and worker['flags_restored'], 'Exact completed generation counters')
    pair.require(worker['allocated'] == worker['reserved'] == 33554432 and life['exit_code'] == 1
                 and (SOURCE/'generate.log').read_text('utf8').rstrip().endswith('ValueError: CUDA allocator not released'),
                 'Exact v2 STOP was the extra allocator-zero assertion')
    pair.require(life['observed_identities_gone'] and life['kernel_members'] == [] and not any(
        Identity(**row).alive() for row in [claim['owner'], *life['identities']]), 'Independent native process exit')
    limits = info['proposed_contract']['limits']
    pair.require(not (SOURCE/'score.start').exists() and life['seconds'] + limits['cpu_score_seconds'] <= limits['owner_seconds'],
                 'Remaining score-only budget and original label barrier')
    resources = [json.loads(line) for line in (SOURCE/'resources.jsonl').read_text('utf8').splitlines()]
    pair.require(resources[-1]['fields'] == 2400 and all(r['available'] >= r['available_floor']
                 and r['rss'] <= limits['rss_cap_bytes'] for r in resources), 'All sampled RAM bounds')
    receipts = [read(SOURCE/f'{arm}.json') for arm in pair.ARMS]
    for row in receipts:
        pair.require(row['conditions_sha256'] == info['proposed_contract']['conditions']['conditions_sha256']
                     and row['peak_allocated'] <= limits['gpu_allocated_cap_bytes']
                     and row['peak_reserved'] <= limits['gpu_reserved_cap_bytes'], 'Bound conditions and CUDA caps')
        pair.require(len(row['draws']) == 4, 'Four window noise receipts')
        for index, (a, b) in enumerate(row['draws']):
            base_a, base_b = receipts[0]['draws'][index]
            changed = index == 0 and row['arm'] != 'baseline'
            pair.require(a[0] == 'A' and b[0] == 'B' and b[1] == b[2] and b == base_b
                         and a[1] == base_a[1] and (a[1] != a[2]) == changed, 'Paired noise invariants')
    record = dict(fields=2400, label_reads=0, receipts=receipts)
    pair.barrier(record, SOURCE, np)
    OUT.mkdir(exist_ok=False)
    for arm in pair.ARMS:
        source = SOURCE/f'{arm}.npy'
        with (OUT/source.name).open('xb') as stream:
            stream.write(source.read_bytes())
    pair.barrier(record, OUT, np)
    pair.save(OUT/'generation_complete.json', record)
    return life['seconds']


def owner(info):
    started = time.monotonic()
    limits = info['proposed_contract']['limits']
    pair.require(Path.cwd().resolve() == pair.ROOT and psutil.virtual_memory().available >= limits['free_host_floor_bytes'],
                 'Local scorer RAM admission')
    generation_seconds = freeze(info)
    pair.save(OUT/'claim.json', dict(owner=vars(Identity.observe(os.getpid())), source=SOURCE.as_posix(), source_sha256=BOUND,
              cpu_only=True, model_calls=0, retry=False, score_seconds=limits['cpu_score_seconds'],
              script_sha256=pair.file_hash(__file__), preparation_seconds=time.monotonic()-started))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', NUMBA_CACHE_DIR=str(OUT/'numba'), OMP_NUM_THREADS='1')
    observed = {}
    error = None
    score_started = time.monotonic()
    with closing(WindowsJob('Local\\C010ES_' + secrets.token_hex(24))) as job, (OUT/'score.log').open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', '-m', 'assets.c010_e9_tail_order_score_recovery', 'worker'],
                                 cwd=pair.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            job.attach(child)
            (OUT/'start').touch(exist_ok=False)
            while child.poll() is None:
                for pid in job.members() - observed.keys():
                    try:
                        observed[pid] = Identity.observe(pid)
                    except OSError:
                        pair.require(pid not in job.members(), 'Owned identity unavailable')
                for item in observed.values():
                    try:
                        if item.alive():
                            pair.require(psutil.Process(item.pid).memory_info().rss <= limits['rss_cap_bytes'], 'CPU scorer RSS cap')
                    except psutil.NoSuchProcess:
                        pass
                pair.require(time.monotonic()-score_started < limits['cpu_score_seconds'], 'CPU score deadline')
                time.sleep(.25)
        except Exception as exc:
            error = str(exc)
        finally:
            if job.members():
                job.terminate()
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
        gone = not job.members() and not any(i.alive() for i in observed.values())
    score_seconds = time.monotonic()-score_started
    pair.save(OUT/'lifecycle.json', dict(exit_code=child.returncode, gone=gone, identities=[vars(i) for i in observed.values()],
              score_seconds=score_seconds, generation_seconds=generation_seconds, failure=error))
    pair.require(gone and error is None and child.returncode == 0, 'Scoring process failed; no retry')
    pair.require(sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= limits['output_cap_bytes'], 'Scorer output cap')


if __name__ == '__main__':
    info = pair.admission()
    if sys.argv[1:] == ['owner']:
        owner(info)
    else:
        pair.require(sys.argv[1:] == ['worker'], 'Explicit recovery process role')
        end = time.monotonic() + 10
        while not (OUT/'start').is_file():
            pair.require(time.monotonic() < end, 'Recovery owner gate timed out')
            time.sleep(.05)
        claim = read(OUT/'claim.json')
        pair.require(Identity(**claim['owner']).alive() and pair.file_hash(__file__) == claim['script_sha256'], 'Bound CPU recovery worker')
        pair.OUT = OUT
        pair.score(info)
