"""Bounded per-loss parameter-gradient diagnostics without optimizer/RNG mutation."""
import math
import torch


def loss_gradient_report(losses, named_parameters):
    parameters = [(name,p) for name,p in named_parameters if p.requires_grad]
    if not parameters or not losses:
        raise ValueError('Gradient diagnostics require parameters and losses')
    reference = None
    reference_norm = None
    report = {}
    for name,loss in losses.items():
        if loss.numel() != 1 or not torch.isfinite(loss).all():
            raise FloatingPointError('Cannot profile nonfinite or nonscalar loss')
        grads = (torch.autograd.grad(loss,[p for _,p in parameters],
                                    retain_graph=True,allow_unused=True)
                 if loss.requires_grad else [None]*len(parameters))
        energy, dot, groups = 0.,0.,{}
        for index,((param_name,_),grad) in enumerate(zip(parameters,grads)):
            if grad is None:
                continue
            if not torch.isfinite(grad).all():
                raise FloatingPointError('Nonfinite gradient during diagnostic; no optimizer update')
            squared = float(grad.detach().float().square().sum())
            energy += squared
            group = param_name.removeprefix('module.').split('.')[0]
            groups[group] = groups.get(group,0.) + squared
            if reference is not None and reference[index] is not None:
                dot += float((grad.detach().float()*reference[index].float()).sum())
        norm = math.sqrt(energy)
        if reference is None:
            reference = [g.detach() if g is not None else None for g in grads]
            reference_norm = norm
            cosine = 1. if norm else None
        else:
            cosine = max(-1.,min(1.,dot/(norm*reference_norm))) if norm and reference_norm else None
        report[name] = {'weighted_loss':float(loss.detach()),'gradient_l2':norm,
                        'cosine_to_first_loss':cosine,
                        'gradient_l2_by_module':{k:math.sqrt(v) for k,v in groups.items()}}
    return report
