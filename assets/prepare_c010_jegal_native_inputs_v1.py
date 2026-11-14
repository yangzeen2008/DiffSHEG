"""Acquire only pinned public samples/reference source and official weights.

No dependency installation, import of third-party models, deserialization,
inference or scientific score occurs in this acquisition phase.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/c010_jegal_condition_candidate_CPU_20261102'
OUT = ROOT / 'logs/c010_jegal_native_inputs_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1 << 20), b''):
            h.update(b)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def write(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def acquire(item):
    start = time.monotonic()
    target = OUT / 'downloads' / item['name']
    assert not target.exists()
    partial = target.with_name(target.name + '.part')
    count = 0
    try:
        request = urllib.request.Request(item['url'], headers={'User-Agent': 'DiffSHEG-public-native-input-review/1'})
        with urllib.request.urlopen(request, timeout=12) as response:
            assert response.status == 200
            assert 'html' not in response.headers.get('Content-Type', '').lower()
            length = response.headers.get('Content-Length')
            if length is not None:
                assert int(length) <= item['max_bytes']
            with partial.open('xb') as f:
                while True:
                    assert time.monotonic() - start < 180, 'Per-file wall deadline'
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    count += len(chunk)
                    assert count <= item['max_bytes'], 'Per-file byte cap'
                    f.write(chunk)
        if item.get('git_blob_sha'):
            raw = partial.read_bytes()
            actual = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            assert actual == item['git_blob_sha'] and count == item['expected_bytes']
        partial.rename(target)
        receipt = dict(name=item['name'], url=item['url'], status='ACQUIRED', file=binding(target),
                       seconds=time.monotonic() - start,
                       git_blob_verified=bool(item.get('git_blob_sha')), neural_calls=0)
    except Exception as e:
        receipt = dict(name=item['name'], url=item['url'], status='ACQUISITION_FAILED',
                       error_type=type(e).__name__, error=str(e),
                       partial_file=binding(partial) if partial.exists() else None,
                       received_bytes=count, seconds=time.monotonic() - start, neural_calls=0)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return receipt


def main():
    assert not (OUT / 'acquisition_plan_v1.json').exists(), 'Single acquisition, no automatic retry'
    started = time.monotonic()
    bundle = read(SOURCE / 'primary_source_bundle_v1.json')
    protocol = read(SOURCE / 'native_falsification_science_protocol_v1.json')
    supplemental = read(OUT / 'supplemental_sources_v1.json')
    items = [dict(name=x['name'], url=x['download_url'], git_blob_sha=x['sha'],
                  expected_bytes=x['size'], max_bytes=1 << 20) for x in protocol['official_samples']]
    items += [dict(name=name, url='https://www.robots.ox.ac.uk/~vgg/research/jegal/checkpoints/' + name,
                   max_bytes=1536 << 20) for name in ('gestsync.pth', 'jegal.pth')]
    write('acquisition_plan_v1.json', dict(status='FROZEN_BEFORE_BOUNDED_PUBLIC_INPUT_ACQUISITION',
        inputs=[binding(Path(__file__)), binding(SOURCE / 'primary_source_bundle_v1.json'),
                binding(SOURCE / 'native_falsification_science_protocol_v1.json'), binding(OUT / 'supplemental_sources_v1.json')],
        repository_commit=bundle['head_sha'], items=items, max_parallel_downloads=4,
        connection_read_timeout_seconds=12, per_file_wall_seconds=180, phase_wall_seconds=240,
        total_weight_byte_cap=3 << 30, retry_count=0, old_code_or_environment_changed=False,
        preplan_connectivity_observations=[
            'Official www.robots Oxford HTTPS HEAD via Python and curl IPv4 timed out',
            'Same official robots.ox.ac.uk hostname HTTPS HEAD timed out; HTTP HEAD timed out',
            'HF model-name API searches jegal and gestsync returned empty lists; not exhaustive absence evidence',
            'No weight bytes saved or model calls performed by these connectivity probes'],
        scientific_panel_not_started=True, no_model_or_label_reads=True, no_parameter_updates=True))
    (OUT / 'downloads').mkdir()
    vendor = OUT / 'reference_source'
    sources = bundle['files'] + supplemental['files']
    source_bindings = []
    for entry in sources:
        target = vendor / entry['path']
        assert target.resolve().is_relative_to(vendor.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', encoding='utf8', newline='\n') as f:
            f.write(entry['content'])
        source_bindings.append(binding(target))
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        results = list(executor.map(acquire, items))
    assert time.monotonic() - started < 240
    weights = [r for r in results if r['name'].endswith('.pth')]
    samples = [r for r in results if not r['name'].endswith('.pth')]
    ready = all(r['status'] == 'ACQUIRED' for r in results)
    outcome = dict(status='OFFICIAL_INPUTS_ACQUIRED_NOT_RUNTIME_ADMISSION' if ready else 'INPUT_ACQUISITION_BLOCKED_NATIVE_PANEL_NOT_RUN',
        all_samples_acquired=all(r['status'] == 'ACQUIRED' for r in samples),
        all_weights_acquired=all(r['status'] == 'ACQUIRED' for r in weights), results=results,
        reference_source=source_bindings, actual=dict(neural_calls=0, parameter_updates=0, new_sampling=0,
            local_DiffSHEG_motion_or_label_reads=0, scientific_scores=0, dependency_installs=0),
        seconds=time.monotonic() - started, native_panel_started=False, quality='NOT_EVALUATED',
        next_information='Require reachable original weight bytes or an author-linked mirror; no random initialization, substitute scorer or environment installation while missing weights.',
        old_quality_STOP=True, queued_actions=[])
    write('acquisition_result_v1.json', outcome)
    print(json.dumps({k: outcome[k] for k in ('status', 'all_samples_acquired', 'all_weights_acquired', 'actual', 'seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
