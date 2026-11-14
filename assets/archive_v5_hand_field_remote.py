"""Archive only completed E140 receipts/known outputs with a transfer manifest."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REL=Path('bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1')


def main():
    out=ROOT/REL
    completed=json.loads((out/'process_completion.json').read_text())
    assert completed['training_exit_code']==completed['analysis_exit_code']==0
    assert json.loads((out/'verification.json').read_text())['status']=='PASS'
    assert json.loads((out/'status.json').read_text())['stage']=='COMPLETE_VERIFIED_NOT_PRODUCTION'
    files=sorted(p for p in out.rglob('*') if p.is_file())
    files += [ROOT/'remote_input_verification.json', ROOT/'admission.log', ROOT/'remote_run.log']
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    archive=ROOT/'e140_completed_evidence.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('e140_transfer_manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':len(files)}))


if __name__=='__main__':main()
