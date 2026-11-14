"""Attribute existing current I/AT derivative errors, without model/array work.

Only the 30 metric JSONs already bound by the completed original consumer are
retrieved. This is descriptive postanalysis, not a new quality gate or a repair.
"""
import base64
import csv
import hashlib
import importlib.util
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_i_at_derivative_attribution_JSON_20261108_v1'
EVIDENCE = ROOT / 'logs/c010_current_complete_metrics_decision_CPU_20261108_v1/decision_evidence/consumer_status.json'
PREFIX = 'F:/study/DiffSHEG/logs/c010_completed_generation_scoring_real_LAN_20261108_once_v1/evaluation/metrics/'


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    (OUT / 'metrics').mkdir()
    raw = EVIDENCE.read_bytes()
    bindings = json.loads(raw)['input_bindings']
    rows = [x for x in bindings if x['path'].replace('\\', '/').startswith(PREFIX)]
    assert len(rows) == 30 and len({x['path'] for x in rows}) == 30
    assert sum(x['bytes'] for x in rows) < 2 * 1024 * 1024
    plan = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                question='Do lower self-jerk endpoints show a uniform derivative-energy contraction, or heterogeneous scale/alignment errors?',
                novelty='All current E9/I/AT endpoints and 72 original derivative cells; not a rerun of old centered-output or restoration experiments.',
                input_consumer_status_sha256=hashlib.sha256(raw).hexdigest(),
                metric_packets=30, derivative_cells_expected=2160,
                model_calls=0, updates=0, array_reads=0, new_metric_producers=0,
                bounds=dict(wall_seconds=60, input_bytes=2*1024*1024),
                formula='P,T,D from matched existing fields; C=(P+T-D)/2; D=(sqrt(P)-sqrt(T))^2 + 2*(sqrt(P*T)-C).',
                interpretation='Coordinate energy/alignment is descriptive; not causal mediation, SO3 amplitude sign, naturalness or crossmodal coordination.',
                original_quality_gate_unchanged=True)
    save(OUT / 'plan.json', plan)
    receipts = []
    try:
        import paramiko
        spec = importlib.util.spec_from_file_location('pinned_host', ROOT/'tools/lan-training-setup/Verify-Remote.py')
        pin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pin)
        blob = base64.b64decode(pin.SCANNED_KEY)
        assert 'SHA256:'+base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip('=') == pin.EXPECTED
        client = paramiko.SSHClient()
        client.get_host_keys().add(pin.HOST, 'ssh-ed25519', paramiko.Ed25519Key(data=blob))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect(pin.HOST, username='Administrator', key_filename=str(pin.KEY_PATH),
                       look_for_keys=False, allow_agent=False, timeout=10)
        try:
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(10)
                for binding in rows:
                    assert time.monotonic()-started < 60
                    path = binding['path'].replace('\\', '/')
                    name = path[len(PREFIX):]
                    assert re.fullmatch(r'val_chain_\d{5}_seed_\d+_(E9|A_nine|B_four)\.json', name)
                    assert sftp.stat(path).st_size == binding['bytes']
                    with sftp.open(path, 'rb') as f:
                        data = f.read(binding['bytes']+1)
                    assert len(data) == binding['bytes']
                    assert hashlib.sha256(data).hexdigest() == binding['sha256']
                    with (OUT/'metrics'/name).open('xb') as f:
                        f.write(data)
                    receipts.append(binding)
        finally:
            client.close()
        save(OUT/'retrieval_receipt.json', dict(status='30_CURRENT_METRIC_JSON_SHA_MATCH',
             remote_commands=0, remote_mutations=0, bytes=sum(x['bytes'] for x in receipts),
             bindings=receipts, elapsed_seconds=time.monotonic()-started))
        sample = json.loads(next((OUT/'metrics').glob('*.json')).read_text(encoding='utf-8'))
        print(json.dumps(dict(status='RETRIEVED', keys=list(sample),
                             nested_keys={k:list(v)[:5] for k,v in sample.items() if isinstance(v,dict)})))
    except Exception as exc:
        save(OUT/'STOP.json', dict(error=repr(exc), elapsed_seconds=time.monotonic()-started,
                                  retrieved=len(receipts), model_calls=0, updates=0))
        raise


if __name__ == '__main__':
    main()
