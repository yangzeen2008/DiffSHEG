"""Dormant metric-to-decision connector; inherited real run remains disabled.

Kept in assets so it does not contaminate the archived neural utils namespace.
The JSON-only decision consumer is a separate CPU child after the original
metric producer, sharing its existing deadline and owner resource accounting.
No existing backend, zero-update entry or training specification is modified.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_real_backend_v1 as B


class QualityBackend(B.RealBackend):
    def _score_cpu(self, jobs):
        # Original metric producer and label barrier are unchanged. This call
        # sets the score stage deadline; do not renew it for the decision child.
        metric_result = super()._score_cpu(jobs)
        self._check()
        consumer = B.read_bound(self.spec['quality_consumer'])
        B.read_bound(self.spec['quality_evaluator'])
        self._save_json('metric_only_result.json', metric_result)
        manifest = dict(schema='c010_auxiliary_bundle_quality_consumer_manifest_v1',
            origin='prospective_capture', parent_checkpoint_sha256=self.spec['parent']['sha256'],
            motion_cache_id=C.VAL_CACHE_ID, precision='float32',
            source_registry_binding=self.spec['source_registry'],
            generation_binding=self._file_binding(self.out/'generation_complete.json'),
            jobs_binding=self._file_binding(self.out/'scoring_jobs.json'),
            metrics_binding=self._file_binding(self.out/'metric_only_result.json'))
        self._save_json('quality_consumer_manifest.json', manifest)
        command = [sys.executable, '-B', '-X', 'utf8', str(consumer), '--root', str(self.out)]
        with (self.out/'quality_consumer_output.txt').open('x', encoding='utf-8') as stream:
            self.child = subprocess.Popen(command, cwd=self.spec['workspace'],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            while self.child.poll() is None:
                self._check()
                time.sleep(.1)
            B.require(self.child.returncode == 0, 'Quality JSON consumer stopped; no retry')
            self.child = None
        self._check()
        directory = self.out/'quality_decision'
        status_path, index_path = directory/'consumer_status.json', directory/'index.json'
        B.require(status_path.stat().st_size <= 1 << 20 and index_path.stat().st_size <= 1 << 20,
                  'Bounded decision receipts')
        status = json.loads(status_path.read_text('utf-8'))
        index = json.loads(index_path.read_text('utf-8'))
        B.require(status['status'] == 'JSON_DECISION_CONSUMER_COMPLETED' and status['error'] is None
                  and status['model_calls'] == status['optimizer_updates'] == status['new_measurements'] == 0,
                  'Completed JSON decision only')
        B.require(index['schema'] == 'c010_auxiliary_bundle_full_network_quality_decision_v1'
                  and index['evidence_origin'] == 'prospective_capture'
                  and index['decision'] != 'INCOMPLETE_EVIDENCE_STOP'
                  and set(index['comparisons']) == {'A_vs_E9', 'B_vs_E9', 'B_vs_A'}
                  and index['source_count'] == 5 and index['seed_cases'] == 10
                  and index['default_promotion'] is False and index['runtime_admission'] == 'NOT_EVALUATED',
                  'Complete fixed-panel numerical decision, never whole-run admission')
        return dict(status='METRICS_AND_NUMERICAL_DECISION_COMPLETE_NOT_RUNTIME_ADMISSION',
                    numerical_decision=index['decision'], quality_admission='NUMERICAL_DEVELOPMENT_SCREEN_ONLY',
                    runtime_admission='NOT_EVALUATED', default_promotion=False,
                    decision_index=self._file_binding(index_path),
                    consumer_status=self._file_binding(status_path), metric_result=metric_result)

    @staticmethod
    def _file_binding(path):
        path = Path(path).resolve()
        return dict(path=str(path), bytes=path.stat().st_size, sha256=B.file_hash(path))
