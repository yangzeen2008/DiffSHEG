"""CPU-only regression for the observed archived-source newline mismatch."""
import hashlib
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets.c010_antithetic_probe_source_v4 import ClosedSourceV4Factory
from assets.c010_antithetic_learning_backend_v1 import compile_original_clip
from assets.c010_antithetic_nine_term_adapter_v1 import _original_methods


def main():
    root = ROOT/'logs/c010_antithetic_probe_source_CPU_20261107_v4'
    root.mkdir(exist_ok=False)
    prep = ROOT/'logs/c010_antithetic_probe_second_stop_readback_CPU_20261107_v1'
    definition = json.loads((prep/'definition_v3_prepared.json').read_text(encoding='utf-8'))
    protocol = json.loads(Path(definition['backend_spec']['original_protocol']['path']).read_text(encoding='utf-8'))
    cold = ROOT/'logs/c010_antithetic_zero_update_real_20261107_once_v3/PROBE_I/cold/bound_sources'
    paths = {n: cold/n for n in ('trainers/ddpm_beat_trainer.py', 'models/flow_matching.py')}
    # Invoke the actual dict-comprehension code object in the patched factory,
    # without running its model/dataset/optimizer/restore operations.
    codes = [c for c in ClosedSourceV4Factory._open_body.__wrapped__.__code__.co_consts
             if isinstance(c, types.CodeType) and 'read_bytes' in c.co_names and 'decode' in c.co_names]
    assert len(codes) == 1
    texts = types.FunctionType(codes[0], {})(iter(paths.items()))
    rows = []
    for name, path in paths.items():
        raw = path.read_bytes()
        expected = protocol['source_hashes'][name]
        assert hashlib.sha256(raw).hexdigest() == expected
        assert texts[name].encode('utf-8') == raw
        assert hashlib.sha256(texts[name].encode('utf-8')).hexdigest() == expected
        rows.append(dict(name=name, bytes=len(raw), sha256=expected,
                         CRLF=raw.count(b'\r\n'), LF=raw.count(b'\n'), exact_roundtrip=True,
                         normalized_read_matches=hashlib.sha256(path.read_text(encoding='utf-8').encode()).hexdigest() == expected))
    trainer = 'trainers/ddpm_beat_trainer.py'
    assert not rows[0]['normalized_read_matches'] and rows[1]['normalized_read_matches']
    methods = _original_methods(texts[trainer], protocol['source_hashes'][trainer], {})
    clip = compile_original_clip(texts[trainer], protocol['source_hashes'][trainer], {})
    assert set(methods) == {'forward', 'backward_G'} and callable(clip)
    rejected = 0
    for compiler in (_original_methods, compile_original_clip):
        try: compiler(texts[trainer]+' ', protocol['source_hashes'][trainer], {})
        except Exception: rejected += 1
        else: raise AssertionError('Changed byte accepted')
    assert rejected == 2 and 'torch' not in sys.modules
    result = dict(status='PASS_BYTE_PRESERVING_SOURCE_SEAM_CPU_ONLY', sources=rows,
                  actual_patched_comprehension_used=True, original_forward_backward_clip_compiled_not_called=True,
                  changed_source_rejected_by_both_original_checks=True, Torch_imported=False,
                  model_calls=0, VJPs=0, updates=0, generation=0, quality_scores=0,
                  research_roles=0, automatic_retry=False, queue=[])
    with (root/'result_v1.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(dict(status=result['status'], source_count=len(rows), changed_byte_rejections=rejected,
                         Torch_imported=False, numerical_methods_called=False)))


if __name__ == '__main__': main()
