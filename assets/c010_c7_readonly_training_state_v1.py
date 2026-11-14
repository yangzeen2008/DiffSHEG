"""Diagnostic-only train-mode buffer transaction; no forward, step or model IO.

Preserve the original train-mode computation. Account for BatchNorm running
statistics, verify parameters separately, then restore buffers after the VJP.
Unknown changes remain failures; this is never applied to actual training.
"""


class ReadonlyTrainingState:
    def __init__(self, model, torch, hash_value, *, expected_batch_norm_names):
        self.model,self.torch,self.hash_value=model,torch,hash_value
        self.parameters={name:hash_value(value) for name,value in model.named_parameters()}
        self.buffers={name:value.detach().clone() for name,value in model.named_buffers()}
        self.state_hash=hash_value(model.state_dict())
        self.modules=dict(model.named_modules())
        self.modes={name:module.training for name,module in self.modules.items()}
        self.allowed=set();self.calls={};self.handles=[];self.closed=False;self.receipt=None
        batch_norm={name:module for name,module in self.modules.items()
                    if isinstance(module,torch.nn.modules.batchnorm._BatchNorm)}
        if set(batch_norm)!=set(expected_batch_norm_names):
            raise RuntimeError('Unexpected BatchNorm module layout')
        for name,module in batch_norm.items():
            if not (module.training and module.track_running_stats):
                raise RuntimeError('Expected original training-mode tracked BatchNorm')
            for field in ('running_mean','running_var','num_batches_tracked'):
                key=name+'.'+field if name else field
                if key not in self.buffers: raise RuntimeError('Missing BatchNorm buffer: '+key)
                self.allowed.add(key)
            self.calls[name]=0
        # Register only after all validation, so a rejected layout leaks no hooks.
        for name,module in batch_norm.items():
            def count(module,args,name=name): self.calls[name]+=1
            self.handles.append(module.register_forward_pre_hook(count))

    def finish(self):
        if self.closed: raise RuntimeError('State transaction already consumed')
        errors=[];changed_parameters=[];changed_buffers=[];counter_deltas={}
        try:
            parameters=dict(self.model.named_parameters());buffers=dict(self.model.named_buffers())
            if set(parameters)!=set(self.parameters): errors.append('Parameter layout changed')
            if set(buffers)!=set(self.buffers): errors.append('Buffer layout changed')
            changed_parameters=[name for name,value in parameters.items()
                                if name not in self.parameters or self.hash_value(value)!=self.parameters[name]]
            if changed_parameters: errors.append('Parameter values changed')
            for name,value in buffers.items():
                saved=self.buffers.get(name)
                if saved is None or value.shape!=saved.shape or value.dtype!=saved.dtype:
                    errors.append('Buffer layout/type changed: '+name);continue
                if not self.torch.equal(value,saved): changed_buffers.append(name)
            unapproved=sorted(set(changed_buffers)-self.allowed)
            if unapproved: errors.append('Unapproved buffer changes: '+','.join(unapproved))
            for name,calls in self.calls.items():
                key=name+'.num_batches_tracked' if name else 'num_batches_tracked'
                delta=int(buffers[key])-int(self.buffers[key]);counter_deltas[name]=delta
                if delta!=calls: errors.append('BatchNorm counter/call mismatch: '+name)
            if any(module.training!=self.modes[name] for name,module in self.modules.items()):
                errors.append('Module training mode changed')
        finally:
            # Restore diagnostic buffers even on a validation failure. Parameter
            # changes cannot be hidden: they are not restored and remain STOP.
            current=dict(self.model.named_buffers())
            with self.torch.no_grad():
                for name,saved in self.buffers.items():
                    if name in current and current[name].shape==saved.shape and current[name].dtype==saved.dtype:
                        current[name].copy_(saved)
            for name,module in self.modules.items(): module.training=self.modes[name]
            for handle in self.handles: handle.remove()
            self.closed=True
        restored=self.hash_value(self.model.state_dict())==self.state_hash
        if not restored: errors.append('Full model state not restored')
        self.receipt=dict(schema='C7_readonly_training_state_transaction_v1',
            parameter_values_unchanged=not changed_parameters,changed_parameters=changed_parameters,
            changed_buffers_before_restore=changed_buffers,allowed_batch_norm_buffers=sorted(self.allowed),
            batch_norm_calls=dict(self.calls),batch_norm_counter_deltas=counter_deltas,
            full_model_state_restored=restored,original_train_mode_preserved=True,
            temporary_hooks_removed=True,errors=errors)
        if errors: raise RuntimeError('; '.join(errors))
        return self.receipt
