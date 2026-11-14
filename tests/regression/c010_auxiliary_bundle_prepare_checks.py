"""New CPU selector/assembly tests, not old model/head/quality tests."""
import copy
import os
from pathlib import Path
import sys
import unittest

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from utils import c010_auxiliary_bundle_prepare_v1 as C

SYNTHETIC_SCALAR_VJPS = 0

def loss_fixture():
    weights = (1000,1000,250,500,100,1000,500,100,100)
    leaves = {n:torch.tensor(float(i+1), requires_grad=True) for i,n in enumerate(C.ORIGINAL_TERMS)}
    terms = {n:leaves[n].square()*w for n,w in zip(C.ORIGINAL_TERMS,weights)}
    total = terms[C.ORIGINAL_TERMS[0]].clone()
    for n in C.ORIGINAL_TERMS[1:]:total = total + terms[n]
    return leaves,terms,total,weights

def pair_fixture():
    x = {k:C.digest('SYNTHETIC_TEST_ONLY/'+k) for k in C.MATCH_FIELDS}
    x.update(scope='FULL_ORIGINAL_ENCODER_PARAMETERS', train_cache_id=C.TRAIN_CACHE_ID,
             adam_step=1510, origin='SYNTHETIC_TEST_ONLY')
    return x,dict(x,arm='A_nine'),dict(x,arm='B_four')

def generation_fixture():
    rows=[]
    for case in C.cases():
        for track in C.TRACKS:
            rows.append(dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',
                frames=60,split='val',cache_id=C.VAL_CACHE_ID,mode='cold_self_history',label_payload_reads=0,
                conditions_sha256=C.digest(case['source_key']),noise_sha256=C.digest(case['id']),
                committed_sha256=C.digest(case['id']+'/'+track),origin='SYNTHETIC_TEST_ONLY'))
    return rows

def labels_fixture():
    targets=[]
    for source in range(5):
        sequence=np.arange(224*192,dtype=np.float32).reshape(224,192)+np.float32(source*100000)
        for i in range(20):targets.append(sequence[i*10:i*10+34])
    return dict(indices=np.array(C.OPENED_INDICES,dtype=np.int64),target=np.stack(targets),
                sem=np.zeros((100,34),np.float32),aa_mean=np.zeros(141,np.float32),
                aa_std=np.ones(141,np.float32),face_mean=np.zeros(51,np.float32),
                face_std=np.ones(51,np.float32))

def source_fixture(key):
    return dict(cache_id=C.VAL_CACHE_ID,source_key=key,source_binding_sha256=C.digest('SYNTHETIC/'+key),
                source=dict(offset_unit='centimeter',root_policy='fixed_zero_unmodeled_identity',
                            origin='SYNTHETIC_PLACEHOLDER_NOT_VALIDATED_SKELETON'))

class PreparationChecks(unittest.TestCase):
    def test_disabled_template_rejects_activation_and_scope_changes(self):
        C.check_disabled_contract(C.disabled_contract())
        for field,value in [('execution_enabled',True),('training_authorized',True),
                            ('execution_ready',True),('val_skeleton_source_bindings',{}),('queue',['train'])]:
            with self.subTest(field=field):
                x=C.disabled_contract();x[field]=value
                with self.assertRaises(ValueError):C.check_disabled_contract(x)

    def test_original_total_identity_and_four_term_signal(self):
        global SYNTHETIC_SCALAR_VJPS
        leaves,terms,total,weights=loss_fixture();before=[float(v) for v in leaves.values()]
        a=C.select_backward_scalar(terms,total,'A_nine');self.assertIs(a,total)
        b=C.select_backward_scalar(terms,total,'B_four')
        ga=torch.autograd.grad(a,tuple(leaves.values()),retain_graph=True);SYNTHETIC_SCALAR_VJPS+=1
        gb=torch.autograd.grad(b,tuple(leaves.values()),allow_unused=True);SYNTHETIC_SCALAR_VJPS+=1
        for i,(name,w) in enumerate(zip(C.ORIGINAL_TERMS,weights)):
            self.assertEqual(float(ga[i]),2*w*(i+1))
            if name in C.SELECTED_TERMS:self.assertEqual(float(gb[i]),2*w*(i+1))
            else:self.assertIsNone(gb[i])
        self.assertEqual(before,[float(v) for v in leaves.values()])
        self.assertTrue(all(v.grad is None for v in leaves.values()))
        self.assertEqual(set(terms),set(C.ORIGINAL_TERMS))

    def test_selector_rejects_detachment_omissions_and_wrong_total(self):
        _,terms,total,_=loss_fixture()
        bad=copy.copy(terms);bad.pop('loss_x0_rec')
        with self.assertRaises(ValueError):C.select_backward_scalar(bad,total,'B_four')
        bad=copy.copy(terms);bad['loss_vel_rec']=bad['loss_vel_rec'].detach()
        with self.assertRaises(ValueError):C.select_backward_scalar(bad,total,'B_four')
        with self.assertRaises(ValueError):C.select_backward_scalar(terms,terms['loss_model_pred'],'A_nine')
        with self.assertRaises(ValueError):C.select_backward_scalar(terms,total,'FM_only')

    def test_excluded_nonfinite_term_still_rejected(self):
        _,terms,total,_=loss_fixture();terms['loss_x0_rec']=torch.tensor(float('nan'),requires_grad=True)
        with self.assertRaises(ValueError):C.select_backward_scalar(terms,total,'B_four')

    def test_pair_match_does_not_claim_state_authentication(self):
        r,a,b=pair_fixture();result=C.check_pair_metadata(r,a,b)
        self.assertFalse(result['real_state_authenticated']);self.assertFalse(result['actual_RNG_restore_verified'])
        self.assertFalse(result['training_admitted'])

    def test_pair_rejects_each_state_rng_or_data_mismatch(self):
        for field in C.MATCH_FIELDS+('scope','train_cache_id','adam_step'):
            with self.subTest(field=field):
                r,a,b=pair_fixture();b[field]=C.digest('different') if field in C.MATCH_FIELDS else 'different'
                with self.assertRaises(ValueError):C.check_pair_metadata(r,a,b)

    def test_condition_mapping_uses_indices_and_copies_only_features(self):
        indices=np.array(C.OPENED_INDICES[::-1],dtype=np.int64)
        package=dict(indices=indices,aud_feat=np.zeros((100,34,128),np.float32),
                     pretrain_aud_feat=np.zeros((100,34,1024),np.float32),id=np.zeros((100,1),np.int32))
        for i,index in enumerate(indices):package['aud_feat'][i].fill(index)
        selected=C.select_conditions(package,'val_chain_03000_seed_4321')
        self.assertEqual(selected['indices'].tolist(),[3000,3001,3002,3003])
        self.assertEqual(selected['aud_feat'][:,0,0].tolist(),[3000.,3001.,3002.,3003.])
        self.assertTrue(all(not a.flags.writeable for a in selected.values()))
        self.assertTrue(package['aud_feat'].flags.writeable)
        for key in ['sem','target']:
            bad=dict(package,**{key:None})
            with self.assertRaises(ValueError):C.select_conditions(bad,C.cases()[0]['id'])
        bad=dict(package);bad['indices']=indices.copy();bad['indices'][0]=bad['indices'][1]
        with self.assertRaises(ValueError):C.select_conditions(bad,C.cases()[0]['id'])

    def test_barrier_rejects_partial_duplicate_and_mismatched_outputs(self):
        valid=generation_fixture();C.check_generation_barrier(valid)
        variants=[valid[:-1],valid[:-1]+[valid[0]]]
        for field,value in [('frames',59),('split','train'),('label_payload_reads',1),
                            ('mode','teacher_history'),('conditions_sha256',C.digest('other')),
                            ('noise_sha256',C.digest('other'))]:
            bad=copy.deepcopy(valid);bad[1][field]=value;variants.append(bad)
        for rows in variants:
            with self.subTest(size=len(rows)):
                with self.assertRaises(ValueError):C.check_generation_barrier(rows)

    def test_no_label_provider_call_before_all30_or_without_val_source(self):
        invoked=[]
        def loader():invoked.append('labels');return labels_fixture()
        d=C.DeferredScoringLabels(loader,source_fixture)
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],generation_fixture()[:-1])
        self.assertEqual(invoked,[]);self.assertEqual(d.source_provider_calls,0)
        d=C.DeferredScoringLabels(loader,lambda key:None)
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],generation_fixture())
        self.assertEqual(invoked,[])
        def wrong_source(key):
            x=source_fixture(key);x['cache_id']=C.TRAIN_CACHE_ID;return x
        d=C.DeferredScoringLabels(loader,wrong_source)
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],generation_fixture())
        self.assertEqual(invoked,[])

    def test_cold60_assembly_includes_first20_and_never_lookahead(self):
        labels=labels_fixture();d=C.DeferredScoringLabels(lambda:labels,source_fixture);receipts=generation_fixture()
        result=d.assemble('val_chain_04000_seed_1234',receipts)
        expected=np.arange(60*192,dtype=np.float32).reshape(60,192)+np.float32(400000)
        self.assertTrue(np.array_equal(result['target'],expected))
        self.assertEqual(result['target'].shape,(60,192));self.assertFalse(result['target'].flags.writeable)
        self.assertFalse(result['real_source_skeleton_validated'])
        labels['target'].fill(-999)
        second=d.assemble('val_chain_04000_seed_4321',receipts)
        self.assertTrue(np.array_equal(second['target'],expected));self.assertEqual(d.label_provider_calls,1)
        changed=copy.deepcopy(receipts);changed[0]['committed_sha256']=C.digest('changed')
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],changed)

    def test_source_provider_exception_is_counted_without_label_read(self):
        def unavailable(key):raise RuntimeError('SYNTHETIC source unavailable')
        d=C.DeferredScoringLabels(labels_fixture,unavailable)
        with self.assertRaises(RuntimeError):d.assemble(C.cases()[0]['id'],generation_fixture())
        self.assertEqual(d.source_provider_calls,1)
        self.assertEqual(d.label_provider_calls,0)

    def test_discontinuous_label_or_bad_statistics_rejected(self):
        bad=labels_fixture();bad['target'][1,0,0]+=1
        d=C.DeferredScoringLabels(lambda:bad,source_fixture)
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],generation_fixture())
        bad=labels_fixture();bad['aa_std'].fill(0)
        d=C.DeferredScoringLabels(lambda:bad,source_fixture)
        with self.assertRaises(ValueError):d.assemble(C.cases()[0]['id'],generation_fixture())

if __name__=='__main__':
    unittest.main()
