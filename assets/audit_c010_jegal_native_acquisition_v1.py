"""Read back public input bytes and media timing; no learned model imports."""
import hashlib
import json
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_jegal_native_inputs_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=h.hexdigest())


def main():
    target = OUT / 'independent_input_readback_v1.json'
    assert not target.exists()
    plan = read(OUT / 'acquisition_plan_v1.json')
    outcome = read(OUT / 'acquisition_result_v1.json')
    assert outcome['status'] == 'INPUT_ACQUISITION_BLOCKED_NATIVE_PANEL_NOT_RUN'
    for b in plan['inputs']:
        assert binding(b['path']) == b
    checks = 0
    for item in outcome['results']:
        if item['status'] == 'ACQUIRED':
            actual = binding(item['file']['path'])
            assert actual == item['file']
            record = next(i for i in plan['items'] if i['name'] == item['name'])
            raw = Path(actual['path']).read_bytes()
            blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            assert blob == record['git_blob_sha'] and len(raw) == record['expected_bytes']
            checks += 1
        else:
            assert item['name'] in ('gestsync.pth', 'jegal.pth')
            assert item['received_bytes'] == 0 and item['partial_file'] is None
    for b in outcome['reference_source']:
        assert binding(b['path']) == b
        checks += 1
    import cv2
    inventory = []
    for name in ('sample1', 'sample2'):
        cap = cv2.VideoCapture(str(OUT / 'downloads' / (name + '.avi')))
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS)
        header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (height, width, 3)
            frames += 1
        cap.release()
        assert fps == 25 and frames == header_frames and 25 <= frames <= 128
        with wave.open(str(OUT / 'downloads' / (name + '.wav')), 'rb') as f:
            audio = dict(rate=f.getframerate(), channels=f.getnchannels(), sample_width=f.getsampwidth(), frames=f.getnframes())
        assert audio['rate'] == 16000 and audio['channels'] == 1
        lines = (OUT / 'downloads' / (name + '.txt')).read_text('utf8').splitlines()
        assert lines[0].startswith('Text: ') and lines[1].startswith('Lang: ') and lines[3] == 'WORD, START, END, SCORE'
        words = []
        for line in lines[4:]:
            if not line.strip():
                continue
            word, start, end, score = line.split(', ')
            start, end, score = float(start), float(end), float(score)
            assert 0 <= start <= end <= frames / fps + .04
            words.append(dict(word=word, start_seconds=start, end_seconds=end, confidence=score))
        inventory.append(dict(sample=name, fps=fps, frames=frames, width=width, height=height,
                              video_duration_seconds=frames/fps, audio=audio,
                              audio_duration_seconds=audio['frames']/audio['rate'], words=words,
                              neural_detection_or_masking_performed=False))
    result = dict(status='PUBLIC_INPUT_BYTE_AND_TIMING_READBACK_PASS_WEIGHTS_MISSING_PANEL_NOT_RUN',
                  byte_bindings_checked=checks, media_inventory=inventory, source_bindings_rechecked=plan['inputs'],
                  model_weights_acquired=0, model_weights_loaded=0, scientific_scores=0,
                  model_calls=0, parameter_updates=0, local_DiffSHEG_motion_or_label_reads=0,
                  environment_packages_installed=0, original_quality_STOP=True)
    with target.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(status=result['status'], byte_bindings_checked=checks,
                         samples=[dict(sample=x['sample'], frames=x['frames'], fps=x['fps'], words=len(x['words'])) for x in inventory],
                         model_calls=0, scores=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
