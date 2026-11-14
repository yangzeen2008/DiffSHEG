"""E185 complete-window backend preparation. No actual capability is issued.

Default import is standard-library only. The real factory refuses before any
framework, checkpoint, array or device work while full-job admission is absent.
"""
from pathlib import Path
import importlib

ROOT=Path(__file__).resolve().parents[1]
SHAPE=(4,34,192)
SEEDS=(144123,244123)
EXPECTED_ENCODER='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
STEPS=(50,25)
REAL_EXECUTION_CONNECTED=False

class BackendError(RuntimeError):pass

def require(ok,message):
    if not ok:raise BackendError(message)

def prepare_arrays(bank,wi,prefix,*,fixture_only):
    """Explicit array preparation; GT arrays are never read as conditions."""
    require(type(fixture_only) is bool,'Typed array preparation scope')
    require(type(wi) is int and 0<=wi<16,'Window index0..15')
    require((wi==0)==(prefix is None),'Cold first, own generated prefix thereafter')
    import numpy as np
    for key,shape,dtype in [('mel',(4,16,34,128),np.float32),('hubert',(4,16,34,1024),np.float32),('speaker',(4,16,1),np.int32)]:
        value=bank[key]
        require(type(value) is np.ndarray and value.shape==shape and value.dtype==dtype and np.isfinite(value).all(),'Finite source-bound condition '+key)
    speakers=bank['speaker'][:,wi].reshape(4)
    require(np.array_equal(speakers,np.arange(4,dtype=np.int32)),'All four current source speaker slots')
    context=np.zeros(SHAPE,dtype=np.float32);mask=np.zeros(SHAPE,dtype=np.bool_)
    if prefix is not None:
        require(type(prefix) is np.ndarray and prefix.shape==(4,20,192) and prefix.dtype==np.float32 and np.isfinite(prefix).all(),'Finite float32 own history')
        context[:,:20]=prefix;mask[:,:20]=True
    return dict(context=context,mask=mask,mel=bank['mel'][:,wi].copy(),hubert=bank['hubert'][:,wi].copy(),
                speaker=speakers.copy(),window_index=wi,fixture_only=fixture_only,gt_used=False)

def validate_seed(seed,wi):
    require(type(seed) is int and type(wi) is int and 0<=wi<16 and seed in tuple(base+wi for base in SEEDS),'Prescribed seed_base+window_index')

class _FullTorchBackend:
    """Connected only through the fail-closed reviewed real factory below.

    Frozen cold initialization retains device/software/material and full encoder
    checks. All-window condition selection and solver choice are new here.
    """
    fixture_only=False
    def __init__(self,core,permission,bank,monitor,*,root):
        self.core=core;self.monitor=monitor;self.bank=bank;self.wi=None;self.closed=False
        core.initialize(permission,bank,monitor,root=root)
        monitor.bind_registered_model_hook(core.model,core.hook)
        self.torch=core.torch

    def prepare(self,wi,prefix):
        self.monitor.check('full_condition:before')
        arrays=prepare_arrays(self.bank,wi,prefix,fixture_only=False)
        self.monitor.check('full_condition:arrays')
        torch=self.torch;device=self.core.device
        def move(value):
            return self.monitor.action('full_condition:tensor_transfer',lambda:torch.from_numpy(value).to(device))
        context,mask=move(arrays['context']),move(arrays['mask'])
        speaker=move(arrays['speaker']).long()
        person=self.monitor.action('full_condition:one_hot',lambda:torch.nn.functional.one_hot(speaker,num_classes=self.core.opt.speaker_dim).float())
        length=self.monitor.action('full_condition:length',lambda:torch.full((4,),34,dtype=torch.long,device=device))
        condition=dict(gt=context,outpainting_mask=mask)
        kwargs=dict(audio_emb=move(arrays['mel']),length=length,person_id=person,
            add_cond=dict(pretrain_aud_feat=move(arrays['hubert'])),y=condition,pe_type=self.core.opt.PE)
        self.wi=wi
        self.monitor.check('full_condition:complete')
        return dict(condition=condition,kwargs=kwargs)

    def seed(self,value):
        validate_seed(value,self.wi)
        random=self.monitor.action('full_seed:random_import',lambda:importlib.import_module('random'))
        np=self.monitor.action('full_seed:numpy_import',lambda:importlib.import_module('numpy'))
        self.monitor.action('full_seed:python',lambda:random.seed(value))
        self.monitor.action('full_seed:numpy',lambda:np.random.seed(value))
        self.monitor.action('full_seed:torch',lambda:self.torch.manual_seed(value))
        self.monitor.action('full_seed:cuda',lambda:self.torch.cuda.manual_seed_all(value))

    def sample(self,steps,prepared):
        require(type(steps) is int and steps in STEPS,'Only prescribed RK4/50 or RK4/25')
        diffusion=self.core.diffusion
        require(diffusion.solver=='rk4' and diffusion.transition_blend==0 and diffusion.rotation_speed_limit_deg==0
                and diffusion.rotation_smoothing_strength==0,'Pure-model solver/postprocessing contract')
        diffusion.sample_steps=steps
        require(diffusion.sample_steps==steps,'Actual solver step count')
        self.assert_readonly()
        with self.torch.no_grad():
            return diffusion.sample_with_inpaint(self.core.model,SHAPE,model_kwargs=prepared['kwargs'],
                inpaint_dict=prepared['condition'],progress=False,device=self.core.device)

    def to_numpy(self,value):
        self.core.validate_output(value)
        return self.monitor.action('full_output:D2H',lambda:value.detach().cpu().numpy().copy())
    def synchronize(self):return self.core.synchronize()
    def state_hash(self):return self.core.state_hash()
    def assert_readonly(self):return self.core.assert_readonly()
    def close(self):
        if self.closed:return
        self.closed=True
        try:self.core.close()
        finally:self.bank=None

def build_real_backend(capability,bank,monitor,*,root=ROOT):
    # Current refusal must precede imports, material reads and NVIDIA query.
    from assets import development_sampling_job_admission_v1 as admission
    permission=admission.require_job_capability(capability)
    require(REAL_EXECUTION_CONNECTED,'Fresh full native supervisor/source closure not connected')
    require(monitor.fixture_only is False,'Real backend cannot use fixture monitor')
    from assets import probe_development_sampling_source_cost_v7 as cold
    cold.verify_model_material(permission['material'],root=Path(root),check=lambda:monitor.check('full_material:before'))
    core=cold.TorchColdBackend()
    try:
        backend=_FullTorchBackend(core,permission,bank,monitor,root=Path(root))
        cold.verify_model_material(permission['material'],root=Path(root),check=lambda:monitor.check('full_material:after'))
        return backend
    except BaseException as failure:
        try:core.close()
        except BaseException as secondary:failure.full_backend_cleanup_failure=repr(secondary)
        raise

def describe():
    return dict(schema='development_sampling_full_backend_v1',status='CPU_PREPARED_REAL_FACTORY_FAIL_CLOSED',
        execution_ready=False,real_execution_connected=False,windows_per_chain=16,steps=list(STEPS),
        default_numpy_import=False,default_torch_import=False,model_calls=0,optimizer_updates=0,
        full_native_supervisor_pending=True,fresh_source_closure_pending=True)

if __name__=='__main__':
    import json
    print(json.dumps(describe(),sort_keys=True))
