"""The discarded no-update probe must restore BN, including on failure."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch


class ProbeBufferTest(unittest.TestCase):
    def test_restore_on_success_and_failure(self):
        path=Path(__file__).resolve().parents[2]/'assets/run_v5_hand_field_preservation_v4.py'
        node=next(x for x in ast.parse(path.read_text(encoding='utf-8')).body
                  if isinstance(x,ast.FunctionDef) and x.name=='audit_preservation_after_update')
        for fail in (False,True):
            with self.subTest(fail=fail):
                encoder=torch.nn.BatchNorm1d(3)
                before={k:v.clone() for k,v in encoder.state_dict().items()}
                def probe(trainer,batch):
                    trainer.encoder(batch)
                    if fail:raise RuntimeError('diagnostic failed')
                    return {'ok':True}
                namespace={'torch':torch,'_audit_preservation_after_update':probe}
                exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),namespace)
                call=lambda:namespace['audit_preservation_after_update'](SimpleNamespace(encoder=encoder),torch.ones(4,3))
                if fail:
                    with self.assertRaises(RuntimeError):call()
                else:self.assertEqual(call(),{'ok':True})
                for k,v in encoder.state_dict().items():self.assertTrue(torch.equal(v,before[k]))


if __name__=='__main__':unittest.main()
