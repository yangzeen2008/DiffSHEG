"""Isolated original decoder blocks only; outer sampler/state/history guards stay.

Independent inference experiment, no precision change, optimization, compilation
or training. Each block owns separate input/output buffers and a graph pool.
Failed graph construction rejects the attempt, with no eager fallback.
"""
import time
import types
import torch
from utils.c010_es_owned_process import require


def signature(value):
    if torch.is_tensor(value):return ('tensor',tuple(value.shape),tuple(value.stride()),value.dtype,value.device,value.requires_grad)
    if isinstance(value,dict):return ('dict',tuple((k,signature(v)) for k,v in value.items()))
    if isinstance(value,tuple):return ('tuple',tuple(signature(v) for v in value))
    require(value is None or type(value) in (str,int,float,bool),'Explicit graph input tree')
    return (type(value),value)


def clone_tree(value):
    if torch.is_tensor(value):
        require(value.device.type=='cuda' and not value.requires_grad,'Frozen CUDA decoder inputs only')
        return value.detach().clone()
    if isinstance(value,dict):return {k:clone_tree(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(clone_tree(v) for v in value)
    return value


def copy_tree(dst,src):
    if torch.is_tensor(dst):dst.copy_(src)
    elif isinstance(dst,dict):
        for k in dst:copy_tree(dst[k],src[k])
    elif isinstance(dst,tuple):
        for a,b in zip(dst,src):copy_tree(a,b)


class _Block:
    def __init__(self,owner,path,module):
        self.owner,self.path,self.module=owner,path,module
        self.original=module.forward;self.had_forward='forward' in module.__dict__
        self.old_forward_attribute=module.__dict__.get('forward');self.graph=None;self.output=None;self.spec=None
        self.inputs=None;self.calls=0;self.capture_seconds=None

    def run(self,*args,**kwargs):
        o=self.owner;o.check()
        require(o.active and not torch.is_grad_enabled() and not self.module.training,'Live inference-only graph session')
        value=(args,kwargs);spec=signature(value)
        require(self.calls<800 and o.replays<27200,'Fixed per-block/full-case replay caps')
        if self.graph is None:
            require(o.captures<34,'One graph per declared decoder block')
            self.spec=spec;self.inputs=clone_tree(value);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            started=time.perf_counter()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    o.check();require(o.warmups<102,'Fixed warmup cap');o.warmups+=1;self.original(*self.inputs[0],**self.inputs[1])
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();o.check()
            o.captures+=1;self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream,capture_error_mode='global'):
                self.output=self.original(*self.inputs[0],**self.inputs[1])
            torch.cuda.synchronize();o.check();self.capture_seconds=time.perf_counter()-started
            require(torch.is_tensor(self.output) and self.output.dtype==torch.float32,'Original FP32 decoder tensor output')
        else:
            require(spec==self.spec,'Decoder input structure/shape/type/device changed')
            copy_tree(self.inputs,value)
        self.graph.replay();self.calls+=1;o.replays+=1
        # No returned tensor aliases a graph's reusable output storage.
        return self.output.clone()

    def restore(self):
        if self.had_forward:self.module.forward=self.old_forward_attribute
        else:delattr(self.module,'forward')
        if self.graph is not None:self.graph.reset()
        self.graph=None;self.output=None;self.inputs=None


class DecoderGraphInference:
    def __init__(self,executor,check):
        from models.transformer import LinearTemporalDiffusionTransformerLayer
        self.executor,self.check=executor,check;self.blocks=[];self.active=False
        self.captures=self.warmups=self.replays=0
        for role,model in (('reference',executor.reference),('candidate',executor.candidate)):
            for name,module in model.named_modules():
                if type(module) is LinearTemporalDiffusionTransformerLayer:
                    require('forward' not in module.__dict__,'Original unwrapped decoder forward required')
                    require(all(not m._forward_hooks and not m._forward_pre_hooks for m in module.modules()),'No decoder-local hooks inside graph capture')
                    require(all(not p.requires_grad and p.grad is None for p in module.parameters()) and not any(m.training for m in module.modules()),'Frozen original decoder subtree')
                    self.blocks.append(_Block(self,role+'.'+name,module))
        require(len(self.blocks)==34,'Exact two-parent17-decoder architecture')

    def install(self):
        require(not self.active,'One graph wrapper install');self.active=True
        try:
            for block in self.blocks:
                def forward(module,*a,_block=block,**kw):return _block.run(*a,**kw)
                block.module.forward=types.MethodType(forward,block.module)
        except BaseException:
            self.close();raise

    def close(self):
        # Restore every installed method even when a single graph reset fails.
        errors=[]
        for b in self.blocks:
            if 'forward' not in b.module.__dict__:continue
            try:b.restore()
            except BaseException as exc:errors.append(str(exc))
        self.active=False
        require(not errors,'Graph cleanup failed: '+str(errors))

    def receipt(self):
        return dict(schema='c010_decoder_graph_inference_receipt_v1',active=self.active,captures=self.captures,warmup_block_forwards=self.warmups,
            graph_replay_requests=self.replays,block_count=len(self.blocks),block_rows=[dict(path=b.path,replays=b.calls,capture_seconds=b.capture_seconds) for b in self.blocks],
            all_forward_methods_restored=all(('forward' in b.module.__dict__)==b.had_forward and b.module.forward==b.original for b in self.blocks),
            original_outer_guards=True,reference_candidate_buffers_separate=True,outputs_cloned=True,precision_changed=False,eager_fallback=False)
