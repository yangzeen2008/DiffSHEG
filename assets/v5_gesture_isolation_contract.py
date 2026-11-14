"""E138 optimizer isolation; forward, losses and global clipping stay unchanged."""
from __future__ import annotations

import copy
import torch


def is_gesture(name):
    return name.startswith('encoder_ges.')


def install(trainer):
    model, optimizer = trainer.encoder, trainer.opt_encoder
    frozen = {name: value.detach().cpu().clone()
              for name, value in model.state_dict().items() if not is_gesture(name)}
    parameters = dict(model.named_parameters())
    frozen_adam = {
        name: {key: value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
               for key, value in optimizer.state[parameter].items()}
        for name, parameter in parameters.items() if not is_gesture(name)
    }
    assert frozen and any(is_gesture(name) for name in parameters)
    original_step = optimizer.step

    def isolated_step(*args, **kwargs):
        # The caller has already computed and globally clipped ALL gradients.
        # None prevents Adam moments, step counters and weight decay from moving.
        for name, parameter in parameters.items():
            if not is_gesture(name):
                parameter.grad = None
        result = original_step(*args, **kwargs)
        with torch.no_grad():
            for name, buffer in model.named_buffers():
                if name in frozen:
                    buffer.copy_(frozen[name].to(buffer.device))
        return result

    optimizer.step = isolated_step
    trainer._e138_frozen = frozen
    trainer._e138_frozen_adam = frozen_adam


def verify(trainer, gesture_step):
    for name, expected in trainer._e138_frozen.items():
        assert torch.equal(trainer.encoder.state_dict()[name].detach().cpu(), expected), name
    counts = {'gesture': 0, 'frozen': 0}
    for name, parameter in trainer.encoder.named_parameters():
        state = trainer.opt_encoder.state[parameter]
        if is_gesture(name):
            assert int(state['step']) == gesture_step, (name, int(state['step']))
            counts['gesture'] += 1
        else:
            expected = trainer._e138_frozen_adam[name]
            assert state.keys() == expected.keys(), name
            for key, value in expected.items():
                actual = state[key]
                assert (torch.equal(actual.detach().cpu(), value) if torch.is_tensor(value)
                        else actual == value), (name, key)
            counts['frozen'] += 1
    actual_params = [p for group in trainer.opt_encoder.param_groups for p in group['params']]
    named_params = list(trainer.encoder.named_parameters())
    assert all(a is b for a, (_, b) in zip(actual_params, named_params))
    ids = [i for group in trainer.opt_encoder.state_dict()['param_groups'] for i in group['params']]
    assert len(ids) == len(named_params) == len(actual_params)
    return {'status': 'PASS_EXACT', 'gesture_adam_step': gesture_step,
            'parameter_tensor_counts': counts, 'frozen_parameters_buffers_and_adam_exact': True,
            'optimizer_parameter_names': {str(i): n for i, (n, _) in zip(ids, named_params)}}
