"""Dormant risk+quality connection; no new run, admission, launcher or flags."""
import json
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from assets.c010_auxiliary_bundle_quality_backend_v1 import QualityBackend
from assets.c010_auxiliary_bundle_fixed_risk_v1 import FixedRiskAdapter


class RiskQualityBackend(QualityBackend):
    def _scoring_bundles(self, receipts, captures):
        definition = json.loads(B.read_bound(self.spec['fixed_risk_definition']).read_text('utf-8'))
        endpoints_path = self.out/'endpoints.json'
        B.require(endpoints_path.stat().st_size<=1<<20, 'Bounded newly written endpoint manifest')
        endpoints = json.loads(endpoints_path.read_text('utf-8'))
        self.fixed_risk_result = FixedRiskAdapter(self,definition,endpoints,receipts).run()
        return super()._scoring_bundles(receipts,captures)

    def _score_cpu(self, jobs):
        result = super()._score_cpu(jobs)
        risk = self.fixed_risk_result
        B.require(risk['status']=='FIXED_RISK_NEW_ENDPOINTS_COMPLETE' and risk['root_calls']==768
                  and risk['rows']==11136 and self.model_calls==27778, 'Complete newly measured fixed risk')
        for name in ('row_index','summary','completion'):
            B.read_bound(risk[name])
        result.update(status='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION',
                      fixed_risk=risk,training_sufficiency_proven=False,objective_bias_proven=False)
        return result
