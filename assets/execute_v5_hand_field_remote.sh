#!/usr/bin/env bash
set -u
cd /root/autodl-tmp/diffsheg_e140_20260926 || exit 90
PY=/root/miniconda3/envs/diffsheg/bin/python
timeout --signal=TERM --kill-after=30 4350 "$PY" -u assets/run_v5_hand_field_preservation_remote_v1.py run
train_exit=$?
analysis_exit=-1
if [ "$train_exit" -eq 0 ]; then
  timeout --signal=TERM --kill-after=30 300 "$PY" -u assets/analyze_v5_hand_field_preservation_remote_v1.py
  analysis_exit=$?
fi
"$PY" - "$train_exit" "$analysis_exit" <<'PY'
import json, sys, time
from pathlib import Path
p=Path('bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1')
receipt={'training_exit_code':int(sys.argv[1]),'analysis_exit_code':int(sys.argv[2]),'utc_finished':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'active_training_or_sampling':False}
(p/'process_completion.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
PY
exit "$train_exit"
