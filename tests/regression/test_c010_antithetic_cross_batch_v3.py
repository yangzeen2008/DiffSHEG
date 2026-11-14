"""New row selector and index contract only; no torch, model or old suite."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
import numpy as np

from assets import c010_antithetic_cross_batch_v3 as V
from assets.c010_antithetic_components_v1 import AdamReadout


class SelectionTests(unittest.TestCase):
    def test_next_sixteen_rows_are_selected_without_relabeling_old_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bank.npz'
            motion=np.broadcast_to(np.arange(32,dtype=np.float32)[:,None,None],(32,34,192)).copy()
            data=dict(motion=motion,aud_feat=motion[:,:,:2].copy(),pretrain_aud_feat=motion[:,:,:3].copy(),
                id=np.zeros((32,1),np.int32),sem=motion[:,:,0].copy(),
                indices=np.r_[np.arange(664,680),np.arange(1605,1621)])
            def write():
                np.savez(path,**data)
                return dict(path=str(path),bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            cls=V._bank_reader_type()
            reader=cls({'training_bank':write()},lambda:None)
            got=reader.read_bank(np)
            self.assertEqual(got['indices'].tolist(),list(V.INDICES))
            for key in V.P.FIELDS:np.testing.assert_array_equal(got[key],data[key][16:32])
            data['indices'][16]=1606
            with self.assertRaises(V.O.ObservationStop):cls({'training_bank':write()},lambda:None).read_bank(np)

    def test_only_contract_and_adapter_batch_indices_change(self):
        old=V.O.disabled_contract();new=V.numerical_contract()
        self.assertEqual(new['train_indices'],list(V.INDICES))
        projected=copy.deepcopy(new);projected['train_indices']=old['train_indices']
        self.assertEqual(projected,old)
        batch=dict(motion=np.zeros((16,34,192),np.float32),sem=np.zeros((16,34),np.float32),
            aud_feat=np.zeros((16,34,2),np.float32),pretrain_aud_feat=np.zeros((16,34,3),np.float32),
            id=np.zeros((16,1),np.int32),indices=np.asarray(V.INDICES))
        parameter=types.SimpleNamespace(shape=(1,),requires_grad=True,dtype=np.dtype('float32'),grad=None)
        model=types.SimpleNamespace(named_parameters=lambda:[('p',parameter)])
        backend=types.SimpleNamespace(trainer=types.SimpleNamespace(encoder=model),torch=types.SimpleNamespace(float32=np.dtype('float32')))
        text='class DDPMTrainer_beat:\n def forward(self): pass\n def backward_G(self): pass\n'
        args=dict(backend=backend,trainer_source=text,trainer_sha256=hashlib.sha256(text.encode()).hexdigest(),
            trainer_namespace={},flow_source='',flow_sha256='',flow_namespace={},batch=batch,branch_rng={},
            branch_rng_seed=V.O.SEEDS['other_randomness'],guard_type=None,parent_moment_reader=None,
            adam=AdamReadout(2e-5,.9,.999,1e-8,1510),authenticate_parent=lambda:None,synthetic_only=True)
        self.assertEqual(V.CrossBatchAdapter(**args).batch['indices'].tolist(),list(V.INDICES))
        batch['indices']=np.arange(664,680)
        with self.assertRaises(V.O.ObservationStop):V.CrossBatchAdapter(**args)
        self.assertNotIn('torch',sys.modules)


if __name__=='__main__':unittest.main()
