"""Experiment-only E140 hand/wrist field preservation at common FM inputs.

The frozen teacher is GPU-resident only during its no-gradient forward, then
returns to CPU before the student gesture forward. No sampler change. Frozen E9 gesture teacher uses the SAME input, conditions,
train-mode batch statistics and dropout as the student. RNG and buffers are
restored after the teacher call. Teacher is not registered on the student.
"""
import copy
import torch
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils.prefix_conditioning import prediction_frame_mask

JOINTS = tuple(i for i,n in enumerate(CANONICAL_SPINE_NECK_141_JOINTS)
               if n.startswith(('RHand','LHand')))
COLUMNS = tuple(3*j+k for j in JOINTS for k in range(3))
COEFFICIENT = 1000.0
DENOMINATOR = 192


def field_penalty(prediction, reference, frame_mask):
    errors = (prediction[...,list(COLUMNS)]-reference[...,list(COLUMNS)].detach()).square().sum(-1)/DENOMINATOR
    # Same per-sample valid/free-frame mean as the production trainer.
    count = frame_mask.sum(dim=1).clamp(min=1)
    return COEFFICIENT*((errors*frame_mask).sum(dim=1)/count).mean()


def install(trainer):
    student=trainer.encoder.encoder_ges
    teacher=copy.deepcopy(student).cpu()
    teacher.requires_grad_(False)
    buffers={name:value.detach().clone() for name,value in teacher.named_buffers()}
    trainer._hand_teacher=teacher
    trainer._hand_teacher_calls=0
    trainer._hand_teacher_reference=None

    def reference_call(module, args, kwargs):
        if not module.training or not torch.is_grad_enabled():
            return
        teacher.train(module.training)
        # UniDiffuser temporarily switches its shared options around this call.
        for key in ('expression_only','expCondition_gesture_only','gesture_only','gesCondition_expression_only'):
            setattr(teacher.opt,key,getattr(module.opt,key))
        x=args[0]
        devices=[x.device.index] if x.is_cuda else []
        teacher.to(x.device)
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            try:
                reference=teacher(*args,**kwargs)
            finally:
                for name,value in teacher.named_buffers():value.copy_(buffers[name].to(value.device))
                teacher.cpu()
        trainer._hand_teacher_reference=reference.detach()
        trainer._hand_teacher_calls+=1

    trainer._hand_teacher_hook=student.register_forward_pre_hook(reference_call,with_kwargs=True)
    original=trainer.backward_G

    def backward_with_preservation():
        logs=original()
        reference=trainer._hand_teacher_reference
        assert reference is not None and reference.shape==trainer.fake_noise[...,:141].shape
        mask=prediction_frame_mask(trainer.src_mask,trainer.fm_prefix_condition,free_only=True)
        loss=field_penalty(trainer.fake_noise,reference,mask)
        trainer.loss_hand_field_preservation=loss
        trainer.final_loss=trainer.final_loss+loss
        trainer.loss_terms['loss_hand_field_preservation']=loss
        logs['loss_hand_field_preservation']=float(loss.detach())
        logs['final_loss']=float(trainer.final_loss.detach())
        return logs

    trainer.backward_G=backward_with_preservation
    return teacher
