import numpy as np
import torch
import torch.nn.functional as F
import random
import time
from models.transformer import MotionTransformer
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from collections import OrderedDict
from utils.utils import print_current_loss
from os.path import join as pjoin
import codecs as cs
import torch.distributed as dist
from tqdm import tqdm
import os
from enum import Enum
from models.respace import SpacedDiffusion, space_timesteps


from datasets import data_tools

import wandb
import json
import librosa

from mmcv.runner import get_dist_info
from models.gaussian_diffusion import (
    GaussianDiffusion,
    get_named_beta_schedule,
    create_named_schedule_sampler,
    ModelMeanType,
    ModelVarType,
    LossType
)

import datasets.rotation_converter as rot_cvt
from datasets.beat_bvh_layout import SYNC_V1_141_CHANNELS
from utils.motion_metrics import (
    linear_pck_mse,
    normalized_axis_angle,
    rotation_pck_mse,
    select_axis_angle_stats,
)
from utils.test_selection import safe_result_tag
from utils.evaluation_runtime import preserved_evaluation_state
from utils.training_safety import (
    weighted_prediction_mse, require_finite_loss,
    validate_validation_metrics, isolated_validation_rng,
    accumulation_batch_plan, validate_accumulation_checkpoint,
)
from .loss_factory import get_loss_func

import soundfile as sf
import math
from models.flow_matching import FlowMatching
from utils.window_stitching import (
    audio_windows_are_consecutive, make_prefix_inpaint,
    make_inference_windows, inference_commit_end,
)
from utils.temporal_training import (
    expression_temporal_errors,
    validate_auxiliary_options,
    ARM_CHAIN_NAMES,
    gesture_joint_names,
    temporal_frame_weights,
    temporal_joint_weights,
    topk_temporal_tail_loss,
    weighted_vector_mse,
)
from utils.prefix_conditioning import (
    anchor_known_prefix,
    future_derivative_mask,
    known_frame_mask,
    make_training_prefix_condition,
    make_ground_truth_prefix_condition,
    normalize_prefix_condition,
    prediction_frame_mask,
)


def _cuda_synchronize(device):
    device = torch.device(device)
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize(device)

class DDPMTrainer_beat(object):

    def __init__(self, args, encoder, eval_model=None):
        if args.mode == 'train':
            validate_auxiliary_options(args)
        self.opt = args
        self.device = args.device
        self.encoder = encoder
        self.epoch = 0
        self.eval_model = eval_model
        if eval_model is not None and 'test' not in self.opt.mode:
            self.load_fid_net(args.e_path)
            self.eval_model.eval()
            
        self.diffusion_steps = args.diffusion_steps
        sampler = 'uniform'
        beta_scheduler = 'linear'
        betas = get_named_beta_schedule(beta_scheduler, self.diffusion_steps)
        model_mean_type = {
            "epsilon": ModelMeanType.EPSILON,
            "start_x": ModelMeanType.START_X,
            "previous_x": ModelMeanType.PREVIOUS_X
        }

        if args.flow_matching:
            self.diffusion = FlowMatching(args)
            # Flow matching doesn't use the same sampler schedule
            self.sampler = None 
        else:
            self.diffusion = GaussianDiffusion(
                opt=args,
                betas=betas,
                model_mean_type=model_mean_type[args.model_mean_type],
                model_var_type=ModelVarType.FIXED_SMALL,
                loss_type=LossType.MSE
            )
            self.sampler = create_named_schedule_sampler(sampler, self.diffusion)
        
        if self.opt.ddim and not args.flow_matching:
            self.diffusion_ddim_val = SpacedDiffusion(
                use_timesteps=space_timesteps(self.diffusion_steps, 'ddim25'),
                opt=args,
                betas=betas,
                model_mean_type=model_mean_type[args.model_mean_type],
                model_var_type=ModelVarType.FIXED_SMALL,
                loss_type=LossType.MSE,
                rescale_timesteps=False,
            )

        self.sampler_name = sampler
        self.sampler_name = sampler

        self.huber_loss = get_loss_func("huber_loss")

        if args.is_train:
            self.mse_criterion = torch.nn.MSELoss(reduction='none')
        self.to(self.device)

        if self.opt.mode == 'train' and not self.opt.debug:
            import os as _os
            _os.environ["WANDB_MODE"] = "offline"   # 本地记录，不需要 API key
            if self.opt.multiprocessing_distributed:
                wandb.init(project=f"Diffusion_{self.opt.dataset_name}", group=f"DDP_{self.opt.name}")
            else:
                wandb.init(project=f"Diffusion_{self.opt.dataset_name}")
            wandb.run.name = f"{self.opt.name}"



        if self.opt.dataset_name == 'beat' and (self.opt.expression_only or self.opt.net_dim_pose in (192, 333) or self.opt.unidiffuser):
            from pathlib import Path
            from utils.deployment_contract import FACIAL_CHANNELS, facial_stats_identity
            stats_directory = Path(self.opt.mean_pose_path) / self.opt.facial_rep
            self.opt.facial_stats_id = facial_stats_identity(stats_directory)['facial_stats_id']
            self.face_mean = np.load(stats_directory / 'json_mean.npy', allow_pickle=False)
            self.face_std = np.load(stats_directory / 'json_std.npy', allow_pickle=False)
            self.facial_list = list(FACIAL_CHANNELS)
        

    @staticmethod
    def zero_grad(opt_list):
        for opt in opt_list:
            opt.zero_grad()

    @staticmethod
    def clip_norm(network_list):
        for network in network_list:
            clip_grad_norm_(network.parameters(), 0.5, error_if_nonfinite=True)

    @staticmethod
    def step(opt_list):
        for opt in opt_list:
            opt.step()

    def forward(self, batch_data, eval_mode=False, add_cond={}, inpaint_dict=None):
        audio_emb, motions, p_id = batch_data
        if self.opt.use_single_style:
            p_id = torch.zeros_like(p_id)
            p_id[:, :1] = 1
        

        audio_emb = audio_emb.detach().to(self.device).float()
        motions = motions.detach().to(self.device).float()
        p_id = p_id.detach().to(self.device).float()
        
        self.audio_emb = audio_emb
        self.motions = motions
        x_start = motions
        B, T = x_start.shape[:2]
        
        cur_len = torch.LongTensor([T for ii in range(B)]).to(self.device)
        
        if self.opt.flow_matching:
            t = None
        else:
            t, _ = self.sampler.sample(B, x_start.device)

        model_y = inpaint_dict
        if self.opt.flow_matching:
            if bool(getattr(self.opt, 'fm_prefix_condition', False)):
                if not model_y:
                    model_y = make_training_prefix_condition(
                        motions,
                        prefix_frames=int(
                            getattr(self.opt, 'fm_prefix_frames', 24)
                        ),
                        unconditional_probability=float(
                            getattr(self.opt, 'fm_prefix_unconditional_prob', 0.0)
                        ),
                        context_noise_std=float(
                            getattr(self.opt, 'fm_prefix_context_noise_std', 0.0)
                        ),
                    )
                else:
                    model_y = normalize_prefix_condition(motions, model_y)
            else:
                model_y = None
        self.fm_prefix_condition = model_y if self.opt.flow_matching else None

        output = self.diffusion.training_losses(
            model=self.encoder,
            x_start=x_start,
            t=t,
            model_kwargs={
                "audio_emb": audio_emb,
                "length": cur_len,
                "person_id": p_id,
                "add_cond": add_cond,
                "y": model_y,
                "pe_type": self.opt.PE
            }
        )

        self.real_noise = output['target']
        self.fm_training_times = output.get('flow_time')
        self.fake_noise = output['pred']

        self.real_vel = output['target_vel']
        self.fake_vel = output['pred_vel']
        # FM provides acceleration fields; DDPM does not.
        if self.opt.flow_matching:
            self.real_acc = output['target_acc']
            self.fake_acc = output['pred_acc']
        # Always store x0 fields; FM's training_losses() populates them too.
        if self.opt.model_mean_type == 'epsilon' or self.opt.flow_matching:
            self.real_x0 = output['target_x0']
            self.fake_x0 = output['pred_x0']

        try:
            self.src_mask = self.encoder.module.generate_src_mask(T, cur_len).to(x_start.device)
        except:
            self.src_mask = self.encoder.generate_src_mask(T, cur_len).to(x_start.device)
        
        

    def generate_batch(self, audio_emb, p_id, dim_pose, add_cond={}, inpaint_dict=None):
        audio_emb = audio_emb.to(self.device)
        B = len(audio_emb)
        T = audio_emb.shape[1]
        cur_len = torch.LongTensor([T for ii in range(B)]).to(self.device)

        if self.opt.flow_matching:
            # Explicitly conditioned models receive the same clean prefix and
            # mask contract used during training.  Legacy FM checkpoints keep
            # y=None and retain their original behavior.
            fm_model_kwargs = {
                "audio_emb": audio_emb,
                "length": cur_len,
                "person_id": p_id,
                "add_cond": add_cond,
                "y": (
                    inpaint_dict
                    if bool(getattr(self.opt, 'fm_prefix_condition', False))
                    else None
                ),
                "pe_type": self.opt.PE
            }
            has_inpaint = (
                inpaint_dict is not None
                and inpaint_dict.get('outpainting_mask') is not None
            )
            if has_inpaint:
                output = self.diffusion.sample_with_inpaint(
                    self.encoder,
                    (B, T, dim_pose),
                    model_kwargs=fm_model_kwargs,
                    inpaint_dict=inpaint_dict,
                    progress=True,
                    device=self.device
                )
            else:
                output = self.diffusion.sample(
                    self.encoder,
                    (B, T, dim_pose),
                    model_kwargs=fm_model_kwargs,
                    progress=True,
                    device=self.device
                )
        elif self.opt.ddim:
            output = self.diffusion_ddim_val.ddim_sample_loop(
                self.encoder,
                (B, T, dim_pose),
                clip_denoised=False,
                progress=True,
                model_kwargs={
                    "audio_emb": audio_emb, 
                    "length": cur_len, 
                    "person_id": p_id,
                    "add_cond": add_cond,
                    "y": inpaint_dict,
                    "pe_type": self.opt.PE
                })
        else:
            output = self.diffusion.p_sample_loop(
                self.encoder,
                (B, T, dim_pose),
                clip_denoised=False,
                progress=True,
                model_kwargs={
                    "audio_emb": audio_emb, 
                    "length": cur_len, 
                    "person_id": p_id,
                    "add_cond": add_cond,
                    "y": inpaint_dict,
                    "pe_type": self.opt.PE
                })

        return output

    def backward_G(self):
        self.loss_terms = {}
        # ------ Primary prediction loss (vector field in FM, noise in DDPM) ------
        expression_mode = self.opt.expression_only or self.opt.gesCondition_expression_only
        split_pos = min(getattr(self.opt, 'split_pos', self.fake_noise.shape[-1]), self.fake_noise.shape[-1])
        loss_model_pred = weighted_prediction_mse(
            self.fake_noise, self.real_noise, split_pos,
            self.opt.expr_weight, expression_mode,
        )
        prediction_mask = prediction_frame_mask(
            self.src_mask,
            self.fm_prefix_condition,
            free_only=(
                self.opt.flow_matching
                and bool(getattr(self.opt, 'fm_prefix_condition', False))
                and bool(getattr(self.opt, 'fm_prefix_loss_free_only', False))
            ),
        )
        loss_model_pred = self._masked_batch_mean(
            loss_model_pred,
            prediction_mask,
        )
        self.loss_model_pred = 1000 * loss_model_pred
        # Keep individual terms independent for diagnostics; in-place += below
        # must not turn loss_model_pred into the total loss through aliasing.
        self.final_loss = self.loss_model_pred.clone()
        loss_logs = OrderedDict({})
        loss_logs['loss_model_pred'] = self.loss_model_pred.item()

        if self.opt.flow_matching:
            # ------ FM auxiliary losses: Velocity + Acceleration + Huber x0 ------
            if self.opt.add_vel_loss and self.epoch > self.opt.vel_loss_start:
                vel_weight = getattr(self.opt, 'vel_loss_weight', 100.0)
                acc_weight = getattr(self.opt, 'acc_loss_weight', 50.0)
                jerk_weight = getattr(self.opt, 'jerk_loss_weight', 0.0)
                x0_weight  = getattr(self.opt, 'x0_rec_weight', 100.0)

                # Gesture rotations live on SO(3), while expression-only
                # targets are ordinary blendshape scalars.  Keep the two
                # temporal losses in their physically appropriate spaces.
                expression_temporal = (
                    self.opt.expression_only or self.opt.gesCondition_expression_only
                )
                temporal_prediction = anchor_known_prefix(
                    self.fake_x0,
                    self.real_x0,
                    self.fm_prefix_condition,
                )
                if expression_temporal:
                    real_vel, real_acc, real_jerk = self._linear_kinematics(self.real_x0)
                    fake_vel, fake_acc, fake_jerk = self._linear_kinematics(
                        temporal_prediction
                    )
                else:
                    real_vel, real_acc, real_jerk = self._gesture_angular_kinematics(self.real_x0)
                    fake_vel, fake_acc, fake_jerk = self._gesture_angular_kinematics(
                        temporal_prediction
                    )

                velocity_mask = future_derivative_mask(
                    self.src_mask,
                    self.fm_prefix_condition,
                    order=1,
                )

                # 1) 1st-order angular velocity loss
                loss_vel_rec = (
                    self._mean_feature_loss(fake_vel, real_vel)
                    if expression_temporal
                    else self._weighted_gesture_temporal_loss(fake_vel, real_vel)
                )
                loss_vel_rec = self._reduce_temporal_loss(
                    loss_vel_rec,
                    velocity_mask,
                    weighted_frames=not expression_temporal,
                )
                self.loss_vel_rec = vel_weight * loss_vel_rec
                loss_logs['loss_vel_rec'] = self.loss_vel_rec.item()
                self.final_loss += self.loss_vel_rec

                tail_weight = float(getattr(self.opt, 'temporal_tail_loss_weight', 0.0))
                if not expression_temporal and tail_weight > 0:
                    names = gesture_joint_names(
                        self.opt.beat_cache_name, fake_vel.shape[2]
                    )
                    arm_indices = tuple(
                        index for index, name in enumerate(names)
                        if name in ARM_CHAIN_NAMES
                    )
                    tail_loss = topk_temporal_tail_loss(
                        fake_vel,
                        real_vel,
                        arm_indices,
                        fraction=float(getattr(self.opt, 'temporal_tail_fraction', 0.1)),
                        frame_mask=velocity_mask,
                    )
                    self.loss_temporal_tail = tail_weight * tail_loss
                    loss_logs['loss_temporal_tail'] = self.loss_temporal_tail.item()
                    self.final_loss += self.loss_temporal_tail

                # 2) 2nd-order angular acceleration loss
                if acc_weight > 0:
                    acceleration_mask = future_derivative_mask(
                        self.src_mask,
                        self.fm_prefix_condition,
                        order=2,
                    )
                    loss_acc_rec = (
                        self._mean_feature_loss(fake_acc, real_acc)
                        if expression_temporal
                        else self._weighted_gesture_temporal_loss(fake_acc, real_acc)
                    )
                    loss_acc_rec = self._reduce_temporal_loss(
                        loss_acc_rec,
                        acceleration_mask,
                        weighted_frames=not expression_temporal,
                    )
                    self.loss_acc_rec = acc_weight * loss_acc_rec
                    loss_logs['loss_acc_rec'] = self.loss_acc_rec.item()
                    self.final_loss += self.loss_acc_rec

                # 3) 3rd-order jerk loss
                if jerk_weight > 0 and fake_jerk.shape[1] > 0:
                    jerk_mask = future_derivative_mask(
                        self.src_mask,
                        self.fm_prefix_condition,
                        order=3,
                    )
                    loss_jerk_rec = (
                        self._mean_feature_loss(fake_jerk, real_jerk)
                        if expression_temporal
                        else self._weighted_gesture_temporal_loss(fake_jerk, real_jerk)
                    )
                    loss_jerk_rec = self._reduce_temporal_loss(
                        loss_jerk_rec,
                        jerk_mask,
                        weighted_frames=not expression_temporal,
                    )
                    self.loss_jerk_rec = jerk_weight * loss_jerk_rec
                    loss_logs['loss_jerk_rec'] = self.loss_jerk_rec.item()
                    self.final_loss += self.loss_jerk_rec

                # 4) x0 Huber reconstruction loss
                if (not expression_temporal
                        and bool(getattr(self.opt, 'fm_joint_expression_temporal', False))
                        and split_pos < self.fake_x0.shape[-1]):
                    self._joint_expression_temporal_loss(temporal_prediction, loss_logs)

                x0_target = self.real_x0
                x0_prediction = self.fake_x0
                if self.opt.dataset_name == 'beat' and self.opt.sem_rep is not None:
                    semantic_weight = self.in_sem.unsqueeze(2) + 1
                    x0_target = x0_target * semantic_weight
                    x0_prediction = x0_prediction * semantic_weight
                x0_elementwise = F.smooth_l1_loss(
                    x0_target / 0.1,
                    x0_prediction / 0.1,
                    reduction='none',
                ) * 0.1
                x0_per_frame = x0_elementwise.flatten(start_dim=2).mean(dim=-1)
                loss_x0_rec = self._masked_batch_mean(
                    x0_per_frame,
                    prediction_mask,
                )
                self.loss_x0_rec = x0_weight * loss_x0_rec
                loss_logs['loss_x0_rec'] = self.loss_x0_rec.item()
                self.final_loss += self.loss_x0_rec

            # 4) 6D orthogonalization loss (only for rot_6d + FM)
            if getattr(self.opt, 'rot_6d', False) and self.opt.ortho_loss_weight > 0:
                # Extract gesture-only 6D dims (skip expression if concatenated)
                fake_ges_6d = self.fake_x0[..., :self.opt.split_pos]  # [B, T, 282]
                B_o, T_o, D_o = fake_ges_6d.shape
                n_joints = D_o // 6
                pred_6d = fake_ges_6d.reshape(B_o * T_o, n_joints, 6)
                # Gram-Schmidt → back to 6D (the "correct" 6D)
                pred_mat = rot_cvt.rotation_6d_to_matrix(pred_6d)          # [B*T, J, 3, 3]
                pred_6d_ortho = rot_cvt.matrix_to_rotation_6d(pred_mat)    # [B*T, J, 6]
                loss_ortho = F.mse_loss(pred_6d, pred_6d_ortho.detach())
                self.loss_ortho = self.opt.ortho_loss_weight * loss_ortho
                loss_logs['loss_ortho'] = self.loss_ortho.item()
                self.final_loss += self.loss_ortho

            # 5) Diversity loss (prevents mode collapse)
            div_weight = getattr(self.opt, 'diversity_loss_weight', 0.0)
            if div_weight > 0 and self.fake_x0.shape[0] > 1:
                # Encourage pairwise distance between samples in the batch
                B_d = self.fake_x0.shape[0]
                flat = self.fake_x0.reshape(B_d, -1)  # [B, T*D]
                # Negative mean pairwise distance → minimize = maximize diversity
                self.loss_diversity = -div_weight * torch.pdist(flat).mean()
                loss_logs['loss_div'] = self.loss_diversity.item()
                self.final_loss += self.loss_diversity
        else:
            # ------ DDPM auxiliary losses ------
            if self.opt.add_vel_loss and self.epoch > self.opt.vel_loss_start:
                loss_vel_rec = self.mse_criterion(self.fake_vel, self.real_vel).mean(dim=-1)
                loss_vel_rec = (loss_vel_rec * self.src_mask[:, :-1]).sum() / self.src_mask[:, :-1].sum()
                self.loss_vel_rec = 100 * loss_vel_rec
                loss_logs['loss_vel_rec'] = self.loss_vel_rec.item()
                self.final_loss += loss_vel_rec

                if self.opt.model_mean_type == 'epsilon':
                    if self.opt.dataset_name == 'beat' and self.opt.sem_rep is not None:
                        loss_x0_rec = self.huber_loss(
                            self.real_x0 * (self.in_sem.unsqueeze(2) + 1),
                            self.fake_x0 * (self.in_sem.unsqueeze(2) + 1)
                        )
                    else:
                        loss_x0_rec = self.huber_loss(self.real_x0, self.fake_x0)
                    self.loss_x0_rec = 100 * loss_x0_rec
                    loss_logs['loss_x0_rec'] = self.loss_x0_rec.item()
                    self.final_loss += self.loss_x0_rec

        loss_logs['final_loss'] = self.final_loss.item()
        self.loss_terms = {
            name: getattr(self, 'loss_diversity' if name == 'loss_div' else name)
            for name in loss_logs if name != 'final_loss'
        }
        return loss_logs

    def update(self, loss_divisor=1, step_optimizer=True):
        if not math.isfinite(float(loss_divisor)) or loss_divisor <= 0:
            raise ValueError('loss_divisor must be finite and positive')
        loss_logs = self.backward_G()
        require_finite_loss(self.final_loss)
        self._maybe_profile_gradients()
        (self.final_loss / float(loss_divisor)).backward()
        if step_optimizer:
            self.clip_norm([self.encoder])
            self.step([self.opt_encoder])
            self.zero_grad([self.opt_encoder])

        return loss_logs

    def to(self, device):
        if self.opt.is_train:
            self.mse_criterion.to(device)
        self.encoder = self.encoder.to(device)

    def train_mode(self):
        self.encoder.train()

    def eval_mode(self):
        self.encoder.eval()

    def save(self, file_name, ep, total_it, fgd, mse, pck, best_fgd, best_mse, best_pck):
        from utils.cache_versions import TRAINING_LOGIC_VERSION
        from utils.deployment_admission import diagnostic_checkpoint_metadata
        config = {}
        for key, value in vars(self.opt).items():
            if isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
                config[key] = value
            else:
                config[key] = str(value)
        config['training_logic_version'] = TRAINING_LOGIC_VERSION
        config['gradient_accumulation_weighting'] = 'sample_mean_v1'
        state = {
            'opt_encoder': self.opt_encoder.state_dict(),
            'ep': ep,
            'total_it': total_it,
            'FGD': fgd,
            'best_fgd': best_fgd,
            'MSE': mse,
            'best_mse': best_mse,
            'PCK': pck,
            'best_pck': best_pck,
            'config': config,
            'selection': diagnostic_checkpoint_metadata(
                os.path.basename(file_name).removesuffix('.tar')
            ),
        }
        try:
            state['encoder'] = self.encoder.module.state_dict()
        except:
            state['encoder'] = self.encoder.state_dict()
        # Keep the previous checkpoint recoverable until the replacement has
        # been written completely.  This matters for multi-GB optimizer states.
        tmp_name = f"{file_name}.tmp-{os.getpid()}"
        try:
            torch.save(state, tmp_name)
            os.replace(tmp_name, file_name)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        return

    def _save_epoch_checkpoints(self, epoch, it, metrics, best, rank=0):
        """Persist weights and all best scores from the same completed epoch.

        Validation must finish before committing latest/numbered checkpoints.
        A crash during validation therefore resumes from the previous epoch.
        """
        if rank != 0:
            return best
        validate_validation_metrics(metrics)
        best_fgd, best_mse, best_pck = best
        fgd, mse, pck = metrics if metrics is not None else (None, None, None)
        improve_fgd = fgd is not None and fgd < best_fgd
        improve_mse = mse is not None and mse < best_mse
        improve_pck = pck is not None and pck > best_pck
        best = (
            fgd if improve_fgd else best_fgd,
            mse if improve_mse else best_mse,
            pck if improve_pck else best_pck,
        )
        for improved, name in (
            (improve_fgd, 'fgd_best.tar'),
            (improve_mse, 'mse_best.tar'),
            (improve_pck, 'pck_best.tar'),
        ):
            if improved:
                self.save(pjoin(self.opt.model_dir, name), epoch, it, fgd, mse, pck, *best)
        latest_every = max(1, int(getattr(self.opt, 'latest_every_e', 1)))
        if (epoch + 1) % latest_every == 0 or (epoch + 1) == self.opt.num_epochs:
            self.save(pjoin(self.opt.model_dir, 'latest.tar'), epoch, it, fgd, mse, pck, *best)
        if (epoch + 1) % self.opt.save_every_e == 0:
            self.save(pjoin(self.opt.model_dir, 'ckpt_e%03d.tar' % epoch),
                      epoch, it, fgd, mse, pck, *best)
        return best

    def load(self, model_dir, *, restore_optimizer=None):
        checkpoint = torch.load(model_dir, map_location=self.device)
        saved_config = checkpoint.get('config')
        if self.opt.mode == 'train':
            from utils.rotation_contract import validate_training_logic_checkpoint
            validate_training_logic_checkpoint(saved_config)
            validate_accumulation_checkpoint(saved_config,getattr(self.opt,'grad_accum_steps',1))
        from utils.rotation_contract import validate_checkpoint_statistics
        validate_checkpoint_statistics(saved_config, getattr(self.opt, 'axis_angle_stats_id', None))
        saved_facial_id = (saved_config or {}).get('facial_stats_id')
        if saved_facial_id is not None and saved_facial_id != getattr(self.opt, 'facial_stats_id', None):
            raise RuntimeError('Checkpoint facial statistics identity mismatch')

        if (
            self.opt.mode == 'train'
            and self.opt.resume
            and not saved_config
            and not getattr(self.opt, 'allow_legacy_checkpoint', False)
        ):
            raise RuntimeError(
                "Refusing to resume a legacy checkpoint without saved config. "
                "Start a fresh experiment, or pass --allow_legacy_checkpoint "
                "only if legacy behavior is intentional."
            )

        if self.opt.flow_matching and self.opt.fm_expression_condition == 'auto':
            saved_condition = (saved_config or {}).get('fm_expression_condition')
            # Checkpoints predating config snapshots were trained with vector-
            # field conditioning. New checkpoints record x0 explicitly.
            self.opt.fm_expression_condition = (
                saved_condition if saved_condition in ('x0', 'velocity') else 'velocity'
            )
            print(f"FM expression conditioning: {self.opt.fm_expression_condition}")
        elif self.opt.flow_matching and saved_config:
            saved_condition = saved_config.get('fm_expression_condition')
            if (
                saved_condition in ('x0', 'velocity')
                and saved_condition != self.opt.fm_expression_condition
            ):
                raise RuntimeError(
                    "Checkpoint FM conditioning mismatch: "
                    f"checkpoint={saved_condition}, requested={self.opt.fm_expression_condition}"
                )

        if saved_config:
            critical_fields = (
                'dataset_name', 'n_poses', 'net_dim_pose', 'split_pos',
                'axis_angle_convention', 'axis_angle_stats_id',
                'rot_6d', 'axis_angle', 'flow_matching', 'unidiffuser',
                'fm_prefix_condition', 'fm_prefix_frames', 'fm_future_lookahead_frames',
                'addHubert', 'encode_hubert',
            )
            if self.opt.mode == 'train':
                critical_fields += (
                    'motion_cache_ids', 'hubert_cache_bindings',
                    'vel_loss_weight', 'acc_loss_weight', 'jerk_loss_weight', 'x0_rec_weight',
                    'fm_joint_expression_temporal', 'expression_vel_loss_weight',
                    'expression_acc_loss_weight', 'expression_jerk_loss_weight',
                    'temporal_arm_weight', 'temporal_forearm_weight',
                    'temporal_free_tail_frames', 'temporal_free_tail_weight',
                    'temporal_boundary_prefix_frames', 'temporal_boundary_radius',
                    'temporal_boundary_weight', 'temporal_tail_loss_weight', 'temporal_tail_fraction',
                    'fm_prefix_loss_free_only', 'fm_release_mode',
                    'fm_prefix_unconditional_prob', 'fm_prefix_context_noise_std',
                    'expr_weight', 'add_vel_loss', 'vel_loss_start', 'batch_size', 'grad_accum_steps',
                    'diversity_loss_weight', 'ortho_loss_weight',
                    'fm_solver', 'fm_sample_steps', 'validation_seed',
                    'fm_transition_blend', 'fm_rotation_speed_limit_deg', 'fm_rotation_smoothing_strength',
                )
            mismatches = []
            for field in critical_fields:
                if field in saved_config and hasattr(self.opt, field):
                    current = getattr(self.opt, field)
                    if saved_config[field] != current:
                        mismatches.append(
                            f"{field}: checkpoint={saved_config[field]!r}, current={current!r}"
                        )
            if mismatches:
                raise RuntimeError(
                    "Checkpoint configuration mismatch:\n  " + "\n  ".join(mismatches)
                )

        if self.opt.PE == "pe_sinu_repeat":
            mm = checkpoint['encoder']['PE.pe'][:, :self.n_poses, :]
            checkpoint['encoder']['PE.pe'] = torch.cat((mm, mm, mm, mm), -2)
        if restore_optimizer is None:
            restore_optimizer = self.opt.is_train
        if restore_optimizer:
            self.opt_encoder.load_state_dict(checkpoint['opt_encoder'])
        
        target_encoder = self.encoder.module if hasattr(self.encoder, 'module') else self.encoder
        load_result = target_encoder.load_state_dict(checkpoint['encoder'], strict=False)
        missing_keys = list(load_result.missing_keys)
        unexpected_keys = list(load_result.unexpected_keys)
        if missing_keys or unexpected_keys:
            message = (
                f"Checkpoint model keys do not match: missing={missing_keys}, "
                f"unexpected={unexpected_keys}"
            )
            if getattr(self.opt, 'allow_partial_checkpoint', False):
                print("WARNING:", message)
            else:
                raise RuntimeError(message)


        return checkpoint['ep'], checkpoint.get('total_it', 0), \
                checkpoint.get('best_fgd', 99999), checkpoint.get('best_mse', 99999), \
                checkpoint.get('best_pck', 0)
    
    def load_fid_net(self, model_dir):
        checkpoint = torch.load(model_dir, map_location=self.device)
        try:
            state_dict = checkpoint['model_state']
        except:
            state_dict = checkpoint['state_dict']
        try:
            self.eval_model.load_state_dict(state_dict, strict=True)
        except:
            try:
                self.eval_model.load_state_dict({k.replace('module.', ''):v for k,v in state_dict.items()}, strict=True)
            except:
                self.eval_model.module.load_state_dict(state_dict, strict=True)
    

    def one_hot(self, ids, dim):
        flat_ids = ids.long().reshape(-1)
        return F.one_hot(flat_ids, num_classes=dim).float()

    def _gesture_rotation_matrices(self, motion):
        if getattr(self.opt, 'rot_6d', False):
            joint_count = self.opt.split_pos // 6
            gesture = motion[..., :self.opt.split_pos].reshape(
                *motion.shape[:-1], joint_count, 6
            )
            return rot_cvt.rotation_6d_to_matrix(gesture)

        joint_count = self.opt.split_pos // 3
        gesture = motion[..., :self.opt.split_pos]
        mean = self.axis_angle_mean.to(device=gesture.device, dtype=gesture.dtype)
        std = self.axis_angle_std.to(device=gesture.device, dtype=gesture.dtype)
        axis_angle = (gesture * std + mean).reshape(
            *gesture.shape[:-1], joint_count, 3
        )
        return rot_cvt.axis_angle_to_matrix(axis_angle)

    def _gesture_angular_kinematics(self, motion):
        matrices = self._gesture_rotation_matrices(motion)
        relative = matrices[:, :-1].transpose(-1, -2) @ matrices[:, 1:]
        velocity = rot_cvt.matrix_to_axis_angle(relative)
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        jerk = acceleration[:, 1:] - acceleration[:, :-1]
        return velocity, acceleration, jerk

    @staticmethod
    def _linear_kinematics(motion):
        velocity = motion[:, 1:] - motion[:, :-1]
        acceleration = velocity[:, 1:] - velocity[:, :-1]
        jerk = acceleration[:, 1:] - acceleration[:, :-1]
        return velocity, acceleration, jerk

    def _mean_feature_loss(self, prediction, target):
        """Return one loss value per batch item and frame."""
        elementwise = self.mse_criterion(prediction, target)
        return elementwise.flatten(start_dim=2).mean(dim=-1)

    @staticmethod
    def _masked_batch_mean(values, weights):
        """Give each sample equal weight even when it has fewer free frames."""
        weights = weights.to(device=values.device, dtype=values.dtype)
        denominators = weights.sum(dim=1)
        per_sample = (
            (values * weights).sum(dim=1)
            / denominators.clamp_min(1.0)
        )
        valid_samples = (denominators > 0).to(values.dtype)
        return (
            (per_sample * valid_samples).sum()
            / valid_samples.sum().clamp_min(1.0)
        )

    def _validation_motion_metrics(self, outputs, motions, dataset):
        expression_mode = (
            self.opt.expression_only or self.opt.gesCondition_expression_only
        )
        if expression_mode:
            outputs_for_eval = outputs
            motions_for_eval = motions
            pck_value, mse_value, errors = linear_pck_mse(
                outputs_for_eval, motions_for_eval, threshold=0.5
            )
        else:
            metric_kwargs = dict(
                rot_6d=bool(getattr(self.opt, 'rot_6d', False)),
                split_pos=self.opt.split_pos,
                mean_axis_angle=dataset.mean_pose_axis_angle,
                std_axis_angle=dataset.std_pose_axis_angle,
            )
            outputs_for_eval = normalized_axis_angle(outputs, **metric_kwargs)
            motions_for_eval = normalized_axis_angle(motions, **metric_kwargs)
            pck_value, mse_value, errors = rotation_pck_mse(
                outputs, motions, threshold=0.5, **metric_kwargs
            )
        return pck_value, mse_value, errors, outputs_for_eval, motions_for_eval

    def _weighted_gesture_temporal_loss(self, prediction, target):
        joint_weights = temporal_joint_weights(
            self.opt.beat_cache_name,
            prediction.shape[2],
            arm_weight=float(getattr(self.opt, 'temporal_arm_weight', 1.0)),
            forearm_weight=float(getattr(self.opt, 'temporal_forearm_weight', 1.0)),
            device=prediction.device,
            dtype=prediction.dtype,
        )
        return weighted_vector_mse(prediction, target, joint_weights)

    def _joint_expression_temporal_loss(self, prediction, loss_logs):
        weights = [float(getattr(self.opt, 'expression_' + name + '_loss_weight', 0.))
                   for name in ('vel','acc','jerk')]
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError('Expression temporal weights must be finite and nonnegative')
        if not any(weights):
            return
        if not hasattr(self, 'face_std'):
            raise RuntimeError('Joint expression temporal loss requires bound training expression statistics')
        errors = expression_temporal_errors(
            prediction, self.real_x0, self.opt.split_pos, self.face_std)
        for order,(name,weight,values) in enumerate(zip(('vel','acc','jerk'),weights,errors),1):
            if not weight or not values.shape[1]:
                continue
            mask = future_derivative_mask(self.src_mask,self.fm_prefix_condition,order=order)
            term = weight * self._reduce_temporal_loss(values,mask,weighted_frames=False)
            key = 'loss_expression_' + name
            setattr(self,key,term)
            loss_logs[key] = term.item()
            self.final_loss = self.final_loss + term

    def _maybe_profile_gradients(self):
        opt = getattr(self, 'opt', None)
        interval = int(getattr(opt, 'gradient_diagnostics_every', 0))
        maximum = int(getattr(opt, 'gradient_diagnostics_max_batches', 3))
        if interval < 0 or maximum < 0:
            raise ValueError('Gradient diagnostic bounds cannot be negative')
        if not interval or not maximum:
            return
        if (bool(getattr(opt, 'multiprocessing_distributed', False))
                or (dist.is_initialized() and dist.get_world_size() > 1)):
            raise RuntimeError('Gradient diagnostics support only single-process training')
        batch = getattr(self, '_gradient_diagnostic_batches_seen', 0)
        self._gradient_diagnostic_batches_seen = batch + 1
        count = getattr(self, '_gradient_diagnostic_count', 0)
        if count >= maximum or batch % interval:
            return
        from utils.gradient_diagnostics import loss_gradient_report
        report = {'batch_index':batch,'epoch':self.epoch,
                  'before_clipping':True,'before_accumulation_scaling':True,
                  'losses':loss_gradient_report(self.loss_terms,self.encoder.named_parameters())}
        times = getattr(self, 'fm_training_times', None)
        if times is not None:
            report['flow_time_counts_0_25_50_75_100'] = torch.histc(
                times.detach().float(),bins=4,min=0,max=1).cpu().tolist()
        directory = self.opt.model_dir
        os.makedirs(directory,exist_ok=True)
        with open(pjoin(directory,'gradient_diagnostics.jsonl'),'a',encoding='utf-8') as handle:
            handle.write(json.dumps(report,allow_nan=False)+'\n')
        self._gradient_diagnostic_count = count + 1

    def _reduce_temporal_loss(self, values, mask, *, weighted_frames):
        weights = mask.to(device=values.device, dtype=values.dtype)
        if weighted_frames:
            derivative_order = max(1, self.real_x0.shape[1] - values.shape[1])
            frame_weights = temporal_frame_weights(
                values.shape[1],
                free_tail_frames=int(
                    getattr(self.opt, 'temporal_free_tail_frames', 0)
                ),
                free_tail_weight=float(
                    getattr(self.opt, 'temporal_free_tail_weight', 1.0)
                ),
                boundary_prefix_frames=int(
                    getattr(self.opt, 'temporal_boundary_prefix_frames', 0)
                ),
                boundary_radius=int(
                    getattr(self.opt, 'temporal_boundary_radius', 2)
                ),
                boundary_weight=float(
                    getattr(self.opt, 'temporal_boundary_weight', 1.0)
                ),
                derivative_order=derivative_order,
                device=values.device,
                dtype=values.dtype,
            )
            if self.fm_prefix_condition is None:
                weights = weights * frame_weights.unsqueeze(0)
            else:
                has_prefix = known_frame_mask(self.fm_prefix_condition).any(
                    dim=1, keepdim=True
                )
                conditional_weights = torch.where(
                    has_prefix,
                    frame_weights.unsqueeze(0),
                    torch.ones_like(frame_weights).unsqueeze(0),
                )
                weights = weights * conditional_weights
        return self._masked_batch_mean(values, weights)
    

    def _prepare_motion_statistics(self, dataset):
        axis_mean, axis_std = select_axis_angle_stats(
            dataset.mean_pose_axis_angle,
            dataset.std_pose_axis_angle,
            self.opt.split_pos if not getattr(self.opt, 'rot_6d', False) else self.opt.split_pos // 2,
        )
        self.axis_angle_mean = torch.as_tensor(
            axis_mean, device=self.device, dtype=torch.float32
        )
        self.axis_angle_std = torch.as_tensor(
            np.maximum(axis_std, 1e-2),
            device=self.device,
            dtype=torch.float32,
        )

    def _evaluate_loader(self, val_loader, val_dataset, epoch=0, rank=0, log_to_wandb=False):
        """Score the existing validation protocol without updates or saves."""
        non_blocking_transfer = bool(getattr(self.opt, 'non_blocking_transfer', True))

        def move_to_device(tensor):
            return tensor.to(self.device, non_blocking=non_blocking_transfer)

        with preserved_evaluation_state(self.encoder, self.eval_model):
            self.eval_mode()
            count = 0.0
            diversity = AverageMeter('diversity')
            pck = AverageMeter('pck')
            srgr = AverageMeter('srgr')
            mse = AverageMeter('mse')
            fgd = AverageMeter('fgd')
            first_window_pck = AverageMeter('first_window_pck')
            first_window_mse = AverageMeter('first_window_mse')
            progress = ProgressMeter(
                len(val_loader) + (self.opt.distributed and (len(val_loader.sampler) * self.opt.world_size < len(val_loader.dataset))),
                [diversity, pck, srgr, mse],
                prefix='Test: ')
            with isolated_validation_rng(
                int(getattr(self.opt, 'validation_seed', 1234)) + rank, self.device
            ), torch.no_grad():
                for i, batch_data in tqdm(enumerate(val_loader)):
                    if not self.opt.expression_only:
                        if getattr(self.opt, 'rot_6d', False):
                            tar_pose = batch_data["pose_6d"]  # [B, T, 282]
                        elif self.opt.axis_angle:
                            tar_pose = batch_data["pose_axis_angle"]
                            tar_pose_euler = move_to_device(batch_data["pose"])
                        else:
                            tar_pose = batch_data["pose"] # torch.Size([256, 34, 141])
                        if self.opt.remove_hand and not getattr(self.opt, 'rot_6d', False):
                            tar_pose = tar_pose[..., [pp for pp in range(0,21)] + [pp for pp in range(75,87)]]
                        tar_pose = move_to_device(tar_pose)
                    if not self.opt.gesture_only:
                        in_facial = move_to_device(batch_data["facial"]) if self.opt.facial_rep is not None else None  # torch.Size([256, 34, 51])

                    if self.opt.textExpEmoCondition_gesture_only:
                        in_word = move_to_device(batch_data["word"]) if self.opt.word_rep is not None else None # torch.Size([256, 34])
                        in_emo = move_to_device(batch_data["emo"]) if self.opt.emo_rep is not None else None # torch.Size([256, 34])
                        in_facial = torch.cat([in_facial, in_word.unsqueeze(-1), in_emo.unsqueeze(-1)], dim=-1)


                    if self.opt.expression_only or self.opt.gesCondition_expression_only:
                        motions = in_facial
                    elif self.opt.gesture_only or self.opt.expCondition_gesture_only != None or self.opt.textExpEmoCondition_gesture_only:
                        motions = tar_pose
                    else:
                        motions = torch.cat((tar_pose, in_facial), dim=-1)

                    audio_emb = move_to_device(batch_data["aud_feat"]) if self.opt.audio_rep is not None else None

                    if self.opt.expCondition_gesture_only:
                        audio_emb = torch.cat((audio_emb, in_facial), dim=-1)
                    elif self.opt.gesCondition_expression_only:
                        audio_emb = torch.cat((audio_emb, tar_pose), dim=-1)

                    add_cond = {}
                    if self.opt.addTextCond:
                        in_word = move_to_device(batch_data["word"]) if self.opt.word_rep is not None else None # torch.Size([B, 34])
                        add_cond['text'] = in_word
                    if self.opt.addEmoCond:
                        in_emo = move_to_device(batch_data["emo"]) if self.opt.emo_rep is not None else None # torch.Size([B, 34])
                        add_cond['emo'] = in_emo
                    if self.opt.expAddHubert or self.opt.addHubert:
                        add_cond["pretrain_aud_feat"] = move_to_device(batch_data["pretrain_aud_feat"])

                    p_id = batch_data["id"] if self.opt.speaker_id else None # torch.Size([256, 1])
                    p_id = move_to_device(self.one_hot(p_id, self.opt.speaker_dim))

                    if self.opt.remove_audio:
                        audio_emb = torch.zeros_like(audio_emb).to(audio_emb.device)
                    if self.opt.remove_style:
                        p_id = torch.zeros_like(p_id).to(p_id.device)

                    # Save sem for SRGR before batch_data is overwritten
                    in_sem = batch_data["sem"]  # [B, T]

                    batch_data = [audio_emb, motions, p_id]

                    if self.opt.use_single_style:

                        p_id = torch.zeros_like(p_id)
                        p_id[:, :1] = 1

                    audio_emb = audio_emb.detach().float()
                    motions = motions.detach().float()
                    p_id = p_id.detach().float()
                    count += len(motions)

                    prefix_validation = bool(
                        getattr(self.opt, 'fm_prefix_condition', False)
                    )
                    if prefix_validation:
                        validation_condition = make_training_prefix_condition(
                            motions,
                            prefix_frames=int(
                                getattr(self.opt, 'fm_prefix_frames', 24)
                            ),
                            unconditional_probability=0.0,
                        )
                        outputs = self.generate_batch(
                            audio_emb,
                            p_id,
                            self.opt.net_dim_pose,
                            add_cond,
                            validation_condition,
                        )
                        prefix_frames = min(
                            int(getattr(self.opt, 'fm_prefix_frames', 24)),
                            motions.shape[1],
                        )
                        commit_end = min(
                            motions.shape[1], prefix_frames + int(self.opt.stride)
                        )
                        metric_outputs = outputs[:, prefix_frames:commit_end]
                        metric_motions = motions[:, prefix_frames:commit_end]
                        metric_sem = in_sem[:, prefix_frames:commit_end]
                        if not self.opt.no_fgd:
                            raise RuntimeError(
                                'Prefix-future validation requires --no_fgd; '
                                'run FGD on a separate sequential rollout.'
                            )
                    else:
                        outputs = self.generate_batch(
                            audio_emb, p_id, self.opt.net_dim_pose, add_cond, {}
                        )
                        metric_outputs = outputs
                        metric_motions = motions
                        metric_sem = in_sem
                    B, seq, C = outputs.shape

                    (
                        pck_val,
                        mse_val,
                        metric_errors,
                        outputs_for_eval,
                        motions_for_eval,
                    ) = self._validation_motion_metrics(
                        metric_outputs, metric_motions, val_dataset
                    )

                    unconditional_limit = max(
                        0,
                        int(getattr(
                            self.opt, 'fm_eval_unconditional_samples', 0
                        )),
                    )
                    if (
                        prefix_validation
                        and first_window_pck.count < unconditional_limit
                    ):
                        remaining = unconditional_limit - first_window_pck.count
                        sample_count = min(B, remaining)
                        first_add_cond = {
                            key: value[:sample_count]
                            for key, value in add_cond.items()
                        }
                        first_outputs = self.generate_batch(
                            audio_emb[:sample_count],
                            p_id[:sample_count],
                            self.opt.net_dim_pose,
                            first_add_cond,
                            {},
                        )
                        first_pck, first_mse, _, _, _ = (
                            self._validation_motion_metrics(
                                first_outputs,
                                motions[:sample_count],
                                val_dataset,
                            )
                        )
                        first_window_pck.update(first_pck, sample_count)
                        first_window_mse.update(first_mse, sample_count)

                    if not self.opt.no_fgd:
                        latent_out = self.eval_model(outputs_for_eval[:, :34].float())
                        latent_ori = self.eval_model(motions_for_eval[:, :34].float())
                        #print(latent_out,latent_ori)
                        if i == 0:
                            latent_out_all = latent_out.cpu().numpy()
                            latent_ori_all = latent_ori.cpu().numpy()
                        else:
                            latent_out_all = np.concatenate([latent_out_all, latent_out.cpu().numpy()], axis=0)
                            latent_ori_all = np.concatenate([latent_ori_all, latent_ori.cpu().numpy()], axis=0)



                    correct = (metric_errors < 0.5).cpu().numpy()
                    outputs_np = outputs_for_eval.cpu().numpy()
                    outputs, motions = outputs.cpu(), motions.cpu()

                    # SRGR: semantic-weighted PCK (BEAT paper, Liu et al. 2022)
                    # sem: [B, T] with values 0-1 (0.1=beat gesture, 0.2-1.0=semantic)
                    in_sem_np = metric_sem.numpy()
                    # Mean PCK per frame (average over joints): [B, T]
                    pck_per_frame = np.mean(correct, axis=2)  # [B, T]
                    # SRGR = weighted average: sum(sem * pck_per_frame) / sum(sem)
                    sem_sum = np.sum(in_sem_np)
                    if sem_sum > 0:
                        srgr_val = np.sum(in_sem_np * pck_per_frame) / sem_sum
                    else:
                        srgr_val = pck_val  # fallback to PCK if no sem data

                    ### diversity
                    B_div = 50 ## In Ye et al. (ECCV'22), Batch size is 50 when evaluating diversity
                    if B < B_div:
                        B_div = B
                    # out_split = outputs.split(B_div, dim=0)
                    if B_div >= 2:
                        out_split = np.split(outputs_np, np.arange(B_div, B, B_div), axis=0)
                        for idx in range(B // B_div):
                            div_val = 0.0
                            for ii in range(0, B_div):
                                for jj in range(ii+1, B_div):
                                    dif = out_split[idx][ii] - out_split[idx][jj]
                                    div_val += np.mean(np.absolute(dif)) ### TODO: check: np.mean() or np.sum()
                            div_val = div_val * 2 / (B_div * (B_div - 1))
                            diversity.update(div_val, B_div)


                    # update in averagemeter
                    mse.update(mse_val, B)
                    pck.update(pck_val, B)
                    srgr.update(srgr_val, B)

                    if self.opt.debug or (self.opt.max_eval_samples != -1 and pck.count >= self.opt.max_eval_samples):
                        break

            if self.opt.distributed:  #  all_reduce() is for aggreagating results on each rank
                diversity.all_reduce()
                mse.all_reduce()
                pck.all_reduce()
                srgr.all_reduce()
                if int(getattr(
                    self.opt, 'fm_eval_unconditional_samples', 0
                )) > 0:
                    first_window_pck.all_reduce()
                    first_window_mse.all_reduce()

            if pck.count == 0 or mse.count == 0:
                raise RuntimeError('Validation produced no samples; refusing to report metrics')
            if rank == 0:
                if log_to_wandb and not self.opt.debug:
                    wandb.log({"MSE": mse.avg, "PCK": pck.avg, "SRGR": srgr.avg, "Diversity": diversity.avg}, step = epoch)
                print(f"[Validation]: Epoch: {epoch}, MSE: {mse.avg}, PCK: {pck.avg}, SRGR: {srgr.avg}, Diversity: {diversity.avg}")
                if first_window_pck.count > 0:
                    if log_to_wandb and not self.opt.debug:
                        wandb.log({
                            "FirstWindow_MSE": first_window_mse.avg,
                            "FirstWindow_PCK": first_window_pck.avg,
                        }, step=epoch)
                    print(
                        f"[Validation-FirstWindow]: Epoch: {epoch}, "
                        f"MSE: {first_window_mse.avg}, "
                        f"PCK: {first_window_pck.avg}, "
                        f"Samples: {first_window_pck.count}"
                    )

            if not self.opt.no_fgd:
                fgd_val = data_tools.FIDCalculator.frechet_distance(latent_out_all, latent_ori_all)
                fgd.update(fgd_val)
                if self.opt.distributed:
                    fgd.all_reduce()
                if rank == 0:
                    if log_to_wandb and not self.opt.debug:
                        wandb.log({"FGD": fgd.avg}, step = epoch)
                    print(f"[Validation]: Epoch: {epoch}, FGD: {fgd.avg}")

            metrics = {
                'FGD': fgd.avg if not self.opt.no_fgd and self.eval_model is not None else None,
                'MSE': mse.avg, 'PCK': pck.avg, 'SRGR': srgr.avg,
                'Diversity': diversity.avg, 'samples': int(pck.count),
                'first_window_samples': int(first_window_pck.count),
                'first_window_MSE': first_window_mse.avg if first_window_mse.count else None,
                'first_window_PCK': first_window_pck.avg if first_window_pck.count else None,
                'protocol': ('teacher_forced_prefix' if getattr(self.opt, 'fm_prefix_condition', False)
                             else 'independent_windows'),
            }
            validate_validation_metrics((metrics['FGD'], metrics['MSE'], metrics['PCK']))
            return metrics

    def evaluate(self, val_dataset):
        """Load the requested checkpoint and run one read-only BEAT pass.

        These are existing window/GT-prefix diagnostics. They are not the
        multiwindow joint-quality admission report used to promote a model.
        """
        if self.opt.mode != 'eval':
            raise ValueError('Standalone evaluate requires --mode eval')
        if self.opt.distributed:
            raise NotImplementedError(
                'Standalone eval currently requires a single process; '
                'distributed scoring needs an explicit complete-sample aggregation protocol'
            )
        if len(val_dataset) == 0:
            raise RuntimeError('Validation produced no samples; refusing to report metrics')
        self.to(self.device)
        self._prepare_motion_statistics(val_dataset)
        checkpoint_path = pjoin(self.opt.model_dir, self.opt.ckpt)
        saved_epoch, _, _, _, _ = self.load(checkpoint_path, restore_optimizer=False)
        workers = max(0, int(self.opt.workers))
        loader_options = {'num_workers': workers, 'pin_memory': True}
        if workers:
            loader_options.update(
                persistent_workers=False,
                prefetch_factor=max(1, int(getattr(self.opt, 'prefetch_factor', 2))),
            )
        val_loader = DataLoader(
            val_dataset, batch_size=self.opt.batch_size, shuffle=False,
            **loader_options,
        )
        metrics = self._evaluate_loader(val_loader, val_dataset, epoch=saved_epoch)
        metrics.update(
            checkpoint=checkpoint_path, optimizer_updates=0,
            quality_admission='NOT_EVALUATED',
        )
        return metrics

    def train(self, train_dataset, val_dataset):
        validate_auxiliary_options(self.opt)
        rank, world_size = get_dist_info()
        self.to(self.device)
        self.opt_encoder = optim.Adam(self.encoder.parameters(), lr=self.opt.lr)
        self._prepare_motion_statistics(train_dataset)
        it = 0
        cur_epoch = 0
        best_fgd = 99999
        best_mse = 99999
        best_pck = 0
        if self.opt.resume:
            model_dir = pjoin(self.opt.model_dir, self.opt.ckpt)
            saved_epoch, it, best_fgd, best_mse, best_pck = self.load(model_dir)
            cur_epoch = saved_epoch + 1
            if self.opt.reset_lr:
                for i, param_group in enumerate(self.opt_encoder.param_groups):
                    param_group['lr'] = self.opt.lr

        start_time = time.time()

        if self.opt.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=True)
        else:
            train_sampler = None
            val_sampler = None

        loader_workers = max(0, int(self.opt.workers))
        loader_kwargs = {
            'num_workers': loader_workers,
            'pin_memory': True,
        }
        if loader_workers > 0:
            loader_kwargs.update(
                persistent_workers=bool(getattr(self.opt, 'persistent_workers', False)),
                prefetch_factor=max(1, int(getattr(self.opt, 'prefetch_factor', 2))),
            )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.opt.batch_size, shuffle=(train_sampler is None),
            sampler=train_sampler, **loader_kwargs)

        # Validation only runs periodically. Keeping another full worker pool
        # resident after its first pass wastes RAM and file descriptors.
        val_loader_kwargs = dict(loader_kwargs)
        if loader_workers > 0:
            val_loader_kwargs['persistent_workers'] = False
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=self.opt.batch_size, shuffle=False,
            sampler=val_sampler, **val_loader_kwargs)
        non_blocking_transfer = bool(
            getattr(self.opt, 'non_blocking_transfer', True)
        )

        def move_to_device(tensor):
            return tensor.to(
                self.device,
                non_blocking=non_blocking_transfer,
            )
        
        ##################################### Training #####################################
        print("Start training ...")
        logs = OrderedDict()
        
        for epoch in range(cur_epoch, self.opt.num_epochs):
            self.train_mode()
            self.epoch = epoch
            if self.opt.distributed:
                train_sampler.set_epoch(epoch)

            accumulation_steps = max(1, int(getattr(self.opt, 'grad_accum_steps', 1)))
            self.zero_grad([self.opt_encoder])
            for i, batch_data in enumerate(train_loader):
                # tt1 = time.time()
                if not self.opt.expression_only:
                    if getattr(self.opt, 'rot_6d', False):
                        tar_pose = batch_data["pose_6d"]  # [B, T, 282]
                    elif self.opt.axis_angle:
                        tar_pose = batch_data["pose_axis_angle"]
                    else:
                        tar_pose = batch_data["pose"] # torch.Size([B, 34, 141])
                    if self.opt.remove_hand and not getattr(self.opt, 'rot_6d', False):
                        tar_pose = tar_pose[..., [pp for pp in range(0,21)] + [pp for pp in range(75,87)]]
                    tar_pose = move_to_device(tar_pose)
                if not self.opt.gesture_only:
                    in_facial = move_to_device(batch_data["facial"]) if self.opt.facial_rep is not None else None  # torch.Size([B, 34, 51])
                
                self.in_sem = move_to_device(batch_data["sem"]) if self.opt.sem_rep is not None else None # torch.Size([B, 34])

                if self.opt.textExpEmoCondition_gesture_only:
                    in_word = move_to_device(batch_data["word"]) if self.opt.word_rep is not None else None # torch.Size([B, 34])
                    in_emo = move_to_device(batch_data["emo"]) if self.opt.emo_rep is not None else None # torch.Size([B, 34])
                    in_facial = torch.cat([in_facial, in_word.unsqueeze(-1), in_emo.unsqueeze(-1)], dim=-1)

                if self.opt.expression_only or self.opt.gesCondition_expression_only:
                    motions = in_facial
                elif self.opt.gesture_only or self.opt.expCondition_gesture_only != None or \
                                                    self.opt.textExpEmoCondition_gesture_only:
                    motions = tar_pose
                else:
                    motions = torch.cat((tar_pose, in_facial), dim=-1)

                audio_emb = move_to_device(batch_data["aud_feat"]) if self.opt.audio_rep is not None else None

                if self.opt.expCondition_gesture_only:
                    audio_emb = torch.cat((audio_emb, in_facial), dim=-1)
                elif self.opt.gesCondition_expression_only:
                    audio_emb = torch.cat((audio_emb, tar_pose), dim=-1)
                
                add_cond = {}

                if self.opt.addTextCond:
                    in_word = move_to_device(batch_data["word"]) if self.opt.word_rep is not None else None # torch.Size([B, 34])
                    add_cond['text'] = in_word
                if self.opt.addEmoCond:
                    in_emo = move_to_device(batch_data["emo"]) if self.opt.emo_rep is not None else None # torch.Size([B, 34])
                    add_cond['emo'] = in_emo
                if self.opt.expAddHubert or self.opt.addHubert:
                    add_cond["pretrain_aud_feat"] = move_to_device(batch_data["pretrain_aud_feat"])
                


                p_id = batch_data["id"] if self.opt.speaker_id else None # torch.Size([256, 1])
                p_id = move_to_device(self.one_hot(p_id, self.opt.speaker_dim))

                if self.opt.remove_audio:
                    audio_emb = torch.zeros_like(audio_emb).to(audio_emb.device)
                if self.opt.remove_style:
                    p_id = torch.zeros_like(p_id).to(p_id.device)
                


                batch_data = [audio_emb, motions, p_id]

                
                
                inpaint_dict = {}
                if self.opt.overlap_len > 0:
                    inpaint_dict['gt'] = motions
                    inpaint_dict['outpainting_mask'] = torch.zeros_like(motions, dtype=torch.bool,
                                                    device=motions.device)  # Do inpainting/generation in those frames
                    inpaint_dict['outpainting_mask'][..., :self.opt.overlap_len, :] = True  # True means use gt motion 
                self.forward(batch_data, add_cond=add_cond, inpaint_dict=inpaint_dict)
                # Last microbatch may contain fewer samples. Equal weighting
                # of microbatch means would over-weight that short batch.
                loss_divisor, should_step = accumulation_batch_plan(
                    i, len(train_loader.sampler), self.opt.batch_size,
                    accumulation_steps, motions.shape[0],
                )
                log_dict = self.update(
                    loss_divisor=loss_divisor,
                    step_optimizer=should_step,
                )
                for k, v in log_dict.items():
                    if k not in logs:
                        logs[k] = v
                    else:
                        logs[k] += v
                it += 1
                if it % self.opt.log_every == 0:
                    mean_loss = OrderedDict({})
                    for tag, value in logs.items():
                        mean_loss[tag] = value / self.opt.log_every
                    logs = OrderedDict()
                    
                    if rank == 0:
                        print_current_loss(start_time, it, mean_loss, epoch, inner_iter=i)

                    if not self.opt.debug:
                        wandb.log(mean_loss, step=epoch)

                if self.opt.debug:
                    break

            epoch_metrics = None
            
            ################################## Evaluation ####################################
            
            
            # embed_space_evaluator = EmbeddingSpaceEvaluator(self.opt.embed_net_path, self.device)
            # if (epoch+1) % self.opt.eval_every_e == 0 and rank == 0:
            if (epoch+1) % self.opt.eval_every_e == 0:
                metrics = self._evaluate_loader(
                    val_loader, val_dataset, epoch=epoch, rank=rank,
                    log_to_wandb=True,
                )
                epoch_metrics = (metrics['FGD'], metrics['MSE'], metrics['PCK'])

            best_fgd, best_mse, best_pck = self._save_epoch_checkpoints(
                epoch, it, epoch_metrics, (best_fgd, best_mse, best_pck), rank,
            )


    def test(self, test_dataset):
        rank, world_size = get_dist_info()
        self.to(self.device)
        self.opt.is_train = False
        cur_epoch = 0

        model_dir = pjoin(self.opt.model_dir, self.opt.ckpt)
        cur_epoch, it, _, _, _ = self.load(model_dir)

        if self.opt.distributed:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False, drop_last=False)
        else:
            test_sampler = None
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=self.opt.batch_size, shuffle=False,
            num_workers=self.opt.workers, pin_memory=True, sampler=test_sampler)

        logs = OrderedDict()

        self.encoder.eval()
        ckpt_epoch = f"ckpt_e{cur_epoch}"
        if 'fgd_best' in model_dir:
            ckpt_epoch = f"BestFGD_e{cur_epoch}"
        elif 'mse_best' in model_dir:
            ckpt_epoch = f"BestMSE_e{cur_epoch}"
        elif 'pck_best' in model_dir:
            ckpt_epoch = f"BestPCK_e{cur_epoch}"
        if self.opt.ddim:
            ckpt_epoch = ckpt_epoch + f"_{self.opt.timestep_respacing}" 

        results_dir = pjoin("results", f"{self.opt.dataset_name}_{self.opt.n_poses}", self.opt.mode, self.opt.name, ckpt_epoch)

        if self.opt.fix_very_first:
            results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}_fix_very_first")
        else:
            results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}")

        if self.opt.classifier_free:
            results_dir = results_dir + f"_ClsFreeCondScale{self.opt.cond_scale}"
            
            
        if not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        
        middle_name = self.opt.mode
        if self.opt.test_on_trainset:
            results_dir = results_dir.replace(self.opt.mode, "test_on_trainset")
            middle_name = "test_on_trainset"
        elif self.opt.test_on_val:
            results_dir = results_dir.replace(self.opt.mode, "test_on_val")
            middle_name = "test_on_val"

        if self.opt.usePredExpr:
            results_dir = results_dir.replace(middle_name, middle_name + "_usePredExpr")
        if self.opt.output_gt:
            results_dir = results_dir.replace(middle_name, middle_name + "_GT")
        if getattr(self.opt, 'sequential_test_windows', False):
            results_dir = results_dir + f"_sequential_overlap{self.opt.overlap_len}"
        result_tag = safe_result_tag(getattr(self.opt, 'test_result_tag', None))
        if result_tag:
            results_dir = results_dir + f"_{result_tag}"

        
        if not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        if self.opt.expression_only:
            json_dir = os.path.join(results_dir, "face_json")
            os.makedirs(json_dir, exist_ok=True)

        if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
            ori_results_dir = results_dir
            results_dir = os.path.join(ori_results_dir, "gesture")
            results_dir_expr = os.path.join(ori_results_dir, "expression")
            results_dir_aud = os.path.join(ori_results_dir, "audio")

            json_dir = os.path.join(results_dir_expr, "face_json")
            os.makedirs(json_dir, exist_ok=True)

            os.makedirs(results_dir, exist_ok=True)
            os.makedirs(results_dir_expr, exist_ok=True)
            os.makedirs(results_dir_aud, exist_ok=True)

            if self.opt.visualize_unify_x0_step:
                self.opt.unify_x0_step_path = os.path.join(results_dir_expr, "visualization_unify_x0")
                os.makedirs(self.opt.unify_x0_step_path, exist_ok=True)


        count = 0
        previous_sequential_output = None
        previous_sequential_audio = None
        previous_sequential_person = None
        for i, batch_data in enumerate(test_loader):
            if not self.opt.expression_only:
                if getattr(self.opt, 'rot_6d', False):
                    tar_pose = batch_data["pose_6d"]  # [B, T, 282]
                elif self.opt.axis_angle:
                    tar_pose = batch_data["pose_axis_angle"]
                else:
                    tar_pose = batch_data["pose"] # torch.Size([256, 34, 141])
                if self.opt.remove_hand and not getattr(self.opt, 'rot_6d', False):
                    tar_pose = tar_pose[..., [pp for pp in range(0,21)] + [pp for pp in range(75,87)]]
                tar_pose = tar_pose.to(self.device)
            if not self.opt.gesture_only:
                in_facial = batch_data["facial"].detach().to(self.device) if self.opt.facial_rep is not None else None  # torch.Size([256, 34, 51])
            
            
            if self.opt.textExpEmoCondition_gesture_only:
                in_word = batch_data["word"].to(self.device) if self.opt.word_rep is not None else None # torch.Size([256, 34])
                in_emo = batch_data["emo"].to(self.device) if self.opt.emo_rep is not None else None # torch.Size([256, 34])
                in_facial = torch.cat([in_facial, in_word.unsqueeze(-1), in_emo.unsqueeze(-1)], dim=-1)
            # in_sem = batch_data["sem"].detach().to(self.device) if self.opt.sem_rep is not None else None # torch.Size([256, 34])
            if self.opt.expression_only or self.opt.gesCondition_expression_only:
                motions = in_facial
            elif self.opt.gesture_only or self.opt.expCondition_gesture_only != None or self.opt.textExpEmoCondition_gesture_only:
                motions = tar_pose
            else:
                motions = torch.cat((tar_pose, in_facial), dim=-1)
            audio_emb = batch_data["aud_feat"].detach().to(self.device) if self.opt.audio_rep is not None else None # 
            audio_raw = batch_data["audio"].detach().to(self.device)
            if self.opt.expCondition_gesture_only:
                audio_emb = torch.cat((audio_emb, in_facial), dim=-1)
            elif self.opt.gesCondition_expression_only:
                audio_emb = torch.cat((audio_emb, tar_pose), dim=-1)

            add_cond = {}
            if self.opt.expAddHubert or self.opt.addHubert:
                add_cond["pretrain_aud_feat"] = batch_data["pretrain_aud_feat"].to(self.device)


            p_id = batch_data["id"] if self.opt.speaker_id else None # torch.Size([256, 1])
            p_id = self.one_hot(p_id, self.opt.speaker_dim).detach().to(self.device)

            if self.opt.remove_audio:
                audio_emb = torch.zeros_like(audio_emb).to(audio_emb.device)
            if self.opt.remove_style:
                p_id = torch.zeros_like(p_id).to(p_id.device)
            
            # if self.opt.visualize_unify_x0_step:
            #     self.x0_save_path = os.path.join(result_dir, "unify_x0_step")

            batch_data = [audio_emb, motions, p_id]

            if not self.opt.output_gt:
                ###### debug
                if self.opt.use_single_style:
                    p_id = torch.zeros_like(p_id)
                    p_id[:, :1] = 1
                ###### debug end

                # A standalone test clip must be generated without copying a
                # ground-truth prefix into the result.
                if getattr(self.opt, 'sequential_test_windows', False):
                    sequential_outputs = []
                    for sample_index in range(audio_emb.shape[0]):
                        sample_audio_emb = audio_emb[sample_index:sample_index + 1]
                        sample_motion = motions[sample_index:sample_index + 1]
                        sample_person = p_id[sample_index:sample_index + 1]
                        sample_audio_raw = audio_raw[sample_index:sample_index + 1]
                        sample_add_cond = {
                            key: value[sample_index:sample_index + 1]
                            for key, value in add_cond.items()
                        }

                        same_person = (
                            previous_sequential_person is not None
                            and torch.equal(
                                previous_sequential_person.detach().cpu(),
                                sample_person.detach().cpu(),
                            )
                        )
                        consecutive_audio = audio_windows_are_consecutive(
                            previous_sequential_audio,
                            sample_audio_raw,
                            pose_stride=self.opt.stride,
                            pose_fps=self.opt.pose_fps,
                            audio_fps=16000,
                        )
                        chain_window = same_person and consecutive_audio
                        prefix_source = getattr(
                            self.opt, 'sequential_prefix_source', 'predicted'
                        )
                        if chain_window and prefix_source == 'ground_truth':
                            inpaint_dict = make_ground_truth_prefix_condition(
                                sample_motion,
                                prefix_frames=self.opt.overlap_len,
                            )
                        else:
                            inpaint_dict = make_prefix_inpaint(
                                sample_motion,
                                previous_sequential_output if chain_window else None,
                                self.opt.overlap_len,
                                lookahead_frames=int(getattr(
                                    self.opt, 'fm_future_lookahead_frames', 0
                                )),
                            )
                        sample_output = self.generate_batch(
                            sample_audio_emb,
                            sample_person,
                            self.opt.net_dim_pose,
                            sample_add_cond,
                            inpaint_dict,
                        )
                        sequential_outputs.append(sample_output)
                        previous_sequential_output = sample_output.detach()
                        previous_sequential_audio = sample_audio_raw.detach()
                        previous_sequential_person = sample_person.detach()

                    outputs = torch.cat(sequential_outputs, dim=0)
                else:
                    outputs = self.generate_batch(
                        audio_emb, p_id, self.opt.net_dim_pose, add_cond, {}
                    )
                
                outputs = outputs.cpu().numpy()

            else:
                outputs = motions.cpu().numpy()
            
            if getattr(self.opt, 'rot_6d', False):
                # 6D outputs → Gram-Schmidt → axis_angle → euler degrees → normalize with euler stats
                outputs = torch.from_numpy(outputs)
                B, T, D = outputs.shape
                n_j = self.opt.split_pos // 6  # 47 joints
                ges_6d = outputs[..., :self.opt.split_pos]  # [B, T, 282]
                mat = rot_cvt.rotation_6d_to_matrix(ges_6d.reshape(B * T, n_j, 6))  # [B*T, J, 3, 3]
                aa = rot_cvt.matrix_to_axis_angle(mat).reshape(B, T, n_j * 3)       # [B, T, 141]
                euler_out = rot_cvt.axis_angle_to_euler_angles(aa.reshape(B, T, n_j, 3)).reshape(B, T, n_j * 3)
                euler_deg = euler_out * (180 / np.pi)
                outputs_euler = (euler_deg - test_dataset.mean_pose) / test_dataset.std_pose
                # If expression dims exist, keep them as-is (already in correct space)
                if D > self.opt.split_pos:
                    expr_part = outputs[..., self.opt.split_pos:]
                    outputs = torch.cat([outputs_euler, expr_part], dim=-1).numpy()
                else:
                    outputs = outputs_euler.numpy()
            elif self.opt.axis_angle:
                outputs = torch.from_numpy(outputs)
                denorm_out = outputs * test_dataset.motion_std + test_dataset.motion_mean
                B, T, C = denorm_out.shape
                euler_out = rot_cvt.axis_angle_to_euler_angles(denorm_out[..., :self.opt.split_pos].reshape(B, T, self.opt.split_pos//3, 3)).reshape(B,T,self.opt.split_pos)
                euler_out = euler_out * (180 / np.pi)
                euler_norm = (euler_out - test_dataset.mean_pose) / test_dataset.std_pose
                # If expression dims exist, keep them
                if C > self.opt.split_pos:
                    expr_part = denorm_out[..., self.opt.split_pos:]
                    outputs = torch.cat([euler_norm, expr_part], dim=-1).numpy()
                else:
                    outputs = euler_norm.numpy()

            if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                outputs, out_expression = np.split(outputs, [self.opt.split_pos], axis=-1)

            for idx, out in enumerate(outputs):
                if self.opt.distributed:
                    np.save(pjoin(results_dir,  "%05d" % count + f"_rank{rank}.npy"), out)
                    if self.opt.expression_only:
                        self.write_face_json(out, pjoin(json_dir, "%05d" % count + f"_rank{rank}.json"))
                    if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                        np.save(pjoin(results_dir_expr,  "%05d" % count + f"_rank{rank}.npy"), out_expression[idx])
                        sf.write(pjoin(results_dir_aud,  "%05d" % count + f"_rank{rank}.wav"), audio_raw[idx].cpu().numpy(), 16000)
                        self.write_face_json(out_expression[idx], pjoin(json_dir, "%05d" % count + f"_rank{rank}.json"))
                else:
                    np.save(pjoin(results_dir, "%05d.npy" % count), out)
                    if self.opt.expression_only:
                        self.write_face_json(out, pjoin(json_dir, "%05d.json" % count))
                    if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                        np.save(pjoin(results_dir_expr, "%05d.npy" % count), out_expression[idx])
                        sf.write(pjoin(results_dir_aud,  "%05d.wav" % count), audio_raw[idx].cpu().numpy(), 16000)
                        self.write_face_json(out_expression[idx], pjoin(json_dir, "%05d" % count + f"_rank{rank}.json"))
                        

                count += 1
            if self.opt.debug:
                break
        
        return results_dir


    def test_arbitrary_len(self, test_dataset):
        rank, world_size = get_dist_info()
        self.to(self.device)
        self.opt.is_train = False
        cur_epoch = 0

        model_dir = pjoin(self.opt.model_dir, self.opt.ckpt)
        cur_epoch, it, _, _, _ = self.load(model_dir)

        if self.opt.distributed:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False, drop_last=False)
        else:
            test_sampler = None
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=self.opt.batch_size, shuffle=False,
            num_workers=self.opt.workers, pin_memory=True, sampler=test_sampler)

        logs = OrderedDict()

        self.encoder.eval()
        ckpt_epoch = f"ckpt_e{cur_epoch}"
        if 'fgd_best' in model_dir:
            ckpt_epoch = f"BestFGD_e{cur_epoch}"
        elif 'mse_best' in model_dir:
            ckpt_epoch = f"BestMSE_e{cur_epoch}"
        elif 'pck_best' in model_dir:
            ckpt_epoch = f"BestPCK_e{cur_epoch}"
        if self.opt.ddim:
            ckpt_epoch = ckpt_epoch + f"_{self.opt.timestep_respacing}"
            if self.opt.addBlend:
                ckpt_epoch = ckpt_epoch + f"_lastStepInterp"

        results_dir = pjoin("results", f"{self.opt.dataset_name}_{self.opt.n_poses}", self.opt.mode, self.opt.name, ckpt_epoch)

        if self.opt.rename:
            results_dir = pjoin("results", f"{self.opt.dataset_name}_{self.opt.n_poses}", self.opt.mode, self.opt.rename, ckpt_epoch)

        middle_name = self.opt.mode
        # if self.opt.overlap_len > 0:
        if self.opt.fix_very_first:
            results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}_fix_very_first")
            middle_name = f"{self.opt.name}/fixStart{self.opt.overlap_len}_fix_very_first"
        else:
            results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}")
            middle_name = f"{self.opt.name}/fixStart{self.opt.overlap_len}"
        

        if self.opt.usePredExpr:
            results_dir = results_dir.replace(middle_name, middle_name + "_usePredExpr")

        if self.opt.output_gt:
            results_dir = results_dir.replace(middle_name, middle_name + "_GT")
        

        if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
            ori_results_dir = results_dir
            if os.path.exists(ori_results_dir):
                for nn in range(1,999):
                    ori_results_dir = results_dir + "_" + f"{nn:03d}"
                    if not os.path.exists(ori_results_dir):
                        break
            results_dir = os.path.join(ori_results_dir, "gesture")
            results_dir_expr = os.path.join(ori_results_dir, "expression")

            torch.distributed.barrier()
            os.makedirs(results_dir, exist_ok=True)
            os.makedirs(results_dir_expr, exist_ok=True)
            os.makedirs(os.path.join(results_dir_expr, "face_json"), exist_ok=True)
        else:
            ori_results_dir = results_dir
            if os.path.exists(ori_results_dir):
                for nn in range(1,999):
                    ori_results_dir = results_dir + "_" + f"{nn:03d}"
                    if not os.path.exists(ori_results_dir):
                        break
            results_dir = ori_results_dir
            torch.distributed.barrier()
            os.makedirs(results_dir, exist_ok=True)
        if not self.opt.expression_only:
            os.makedirs(os.path.join(results_dir, "bvh"), exist_ok=True)
        
        
        def get_windows(x, size, step):
            return make_inference_windows(
                x, size, step, int(getattr(self.opt, 'fm_future_lookahead_frames', 0))
            )
                
        count = 0
        for i, batch_data in enumerate(test_loader):
            if not self.opt.expression_only:
                if self.opt.axis_angle:
                    tar_pose = batch_data["pose_axis_angle"]
                else:
                    tar_pose = batch_data["pose"] # torch.Size([256, 34, 141])
                if self.opt.remove_hand:
                    tar_pose = tar_pose[..., [pp for pp in range(0,21)] + [pp for pp in range(75,87)]]
                tar_pose = tar_pose.to(self.device)
            if not self.opt.gesture_only:
                in_facial = batch_data["facial"].detach().to(self.device) if self.opt.facial_rep is not None else None  # torch.Size([256, 34, 51])
            if self.opt.expression_only or self.opt.gesCondition_expression_only:
                motions = in_facial
            elif self.opt.gesture_only or self.opt.expCondition_gesture_only != None or self.opt.textExpEmoCondition_gesture_only:
                motions = tar_pose
            else:
                motions = torch.cat((tar_pose, in_facial), dim=-1)
            audio_emb = batch_data["aud_feat"].detach().to(self.device) if self.opt.audio_rep is not None else None # 
            if self.opt.expCondition_gesture_only:
                audio_emb = torch.cat((audio_emb, in_facial), dim=-1)
            elif self.opt.gesCondition_expression_only:
                audio_emb = torch.cat((audio_emb, tar_pose), dim=-1)
            
            add_cond = {}
            if self.opt.expAddHubert or self.opt.addHubert:
                add_cond["pretrain_aud_feat"] = batch_data["pretrain_aud_feat"].to(self.device)

            p_id = batch_data["id"] if self.opt.speaker_id else None # torch.Size([256, 1])
            p_id = self.one_hot(p_id, self.opt.speaker_dim).detach().to(self.device)

            if self.opt.remove_audio:
                audio_emb = torch.zeros_like(audio_emb).to(audio_emb.device)
            if self.opt.remove_style:
                p_id = torch.zeros_like(p_id).to(p_id.device)

            
            batch_data = [audio_emb, motions, p_id]
            

            if not self.opt.output_gt:
                lookahead_frames = int(getattr(
                    self.opt, 'fm_future_lookahead_frames', 0
                ))
                window_step = (
                    int(self.opt.stride)
                    if lookahead_frames > 0
                    else self.opt.n_poses - self.opt.overlap_len
                )
                real_frame_count = motions.shape[1]
                audio_emb_list = get_windows(audio_emb, self.opt.n_poses, window_step)
                motions_list = get_windows(motions, self.opt.n_poses, window_step)
                if add_cond not in [None, {}]:
                    add_cond_list = get_windows(add_cond, self.opt.n_poses, window_step)
                    
                
                out_motions = []
                for ii, [audio_emb, motions] in enumerate(zip(audio_emb_list, motions_list)):
                    print(f"Rank {rank}: Video {i+1} / {len(test_loader)}, Clip {ii+1} / {len(audio_emb_list)} ")
                    if add_cond not in [None, {}]:
                        add_cond = add_cond_list[ii]
                    inpaint_dict = {}
                    inpaint_dict['clip_idx'] = ii
                    if self.opt.overlap_len > 0:
                        inpaint_dict['gt'] = torch.zeros_like(motions)
                        inpaint_dict['outpainting_mask'] = torch.zeros_like(motions, dtype=torch.bool,
                                                        device=motions.device)  # Do inpainting/generation in those frames
                        # m_lens[0] = motions.shape[1]
                        
                        if ii == 0:
                            if self.opt.fix_very_first:
                                inpaint_dict['outpainting_mask'][..., :self.opt.overlap_len, :] = True  # True means use gt motion 
                                inpaint_dict['gt'][:, :self.opt.overlap_len, ...] = motions[:, :self.opt.overlap_len, ...]
                            else:
                                pass
                        elif ii > 0:
                            continued = make_prefix_inpaint(
                                motions,
                                outputs,
                                self.opt.overlap_len,
                                lookahead_frames=lookahead_frames,
                            )
                            inpaint_dict.update(continued)
                            if self.opt.same_overlap_noisy and not self.opt.flow_matching:
                                inpaint_dict['previous_noisy_tail'] = previous_noisy_tail
                    
                    outputs = self.generate_batch(audio_emb, p_id, self.opt.net_dim_pose, add_cond, inpaint_dict)
                    if self.opt.same_overlap_noisy and not self.opt.flow_matching:
                        previous_noisy_tail = outputs["saved_noisy_tail"]
                        outputs = outputs["sample"]

                    outputs_np = outputs.cpu().numpy()
                    commit_end = inference_commit_end(
                        outputs_np.shape[1], window_step, lookahead_frames,
                        final=ii == len(motions_list) - 1,
                    )
                    out_motions.append(outputs_np[:, :commit_end])
                    
                    if self.opt.debug:
                        break

                out_motions = np.concatenate(out_motions, 1)[:, :real_frame_count]

            else:
                out_motions = motions.cpu().numpy()
            
            if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                out_motions, out_expression = np.split(out_motions, [self.opt.split_pos], axis=-1)

            if self.opt.axis_angle:
                axis_angle_out_path = os.path.join(results_dir, "axis_angle")
                os.makedirs(axis_angle_out_path, exist_ok=True)
                if self.opt.distributed:
                    np.save(pjoin(axis_angle_out_path,  "%05d" % count + f"_rank{rank}.npy"), out_motions)
                else:
                    np.save(pjoin(axis_angle_out_path, "%05d.npy" % count), out_motions)

                out_motions = torch.from_numpy(out_motions)
                denorm_out = out_motions * test_dataset.axis_angle_std_for_cache + test_dataset.mean_pose_axis_angle
                B, T, C = denorm_out.shape
                euler_out = rot_cvt.axis_angle_to_euler_angles(denorm_out.reshape(B, T, C//3, 3)).reshape(B,T,C)
                euler_out = euler_out * (180 / np.pi)
                out_motions = (euler_out - test_dataset.mean_pose) / test_dataset.std_pose
                out_motions = out_motions.numpy()
            

            if self.opt.ablation == "reverse_ges2exp":
                self.opt.expression_dim, self.opt.dim_pose = self.opt.dim_pose, self.opt.expression_dim
                
            if self.opt.distributed:
                if self.opt.expression_only:
                    np.save(pjoin(results_dir,  "%05d" % count + f"_rank{rank}.npy"), out_motions)
                else:
                    np.save(pjoin(results_dir,  "%05d" % count + f"_rank{rank}.npy"), out_motions)
                    out_denorm_euler = euler_out.reshape(-1, self.opt.dim_pose).numpy()
                    self.result2target_vis(out_denorm_euler, os.path.join(results_dir, 'bvh'), "%05d" % count + f"_rank{rank}.bvh")
                    if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                        np.save(pjoin(results_dir_expr,  "%05d" % count + f"_rank{rank}.npy"), out_expression)
                        self.write_face_json(out_expression, pjoin(results_dir_expr, 'face_json', "%05d" % count + f"_rank{rank}.json"))
            else:
                if self.opt.expression_only:
                    np.save(pjoin(results_dir, "%05d.npy" % count), out_motions)
                else:
                    np.save(pjoin(results_dir, "%05d.npy" % count), out_motions)
                    out_denorm_euler = euler_out.reshape(-1, self.opt.dim_pose).numpy()
                    self.result2target_vis(out_denorm_euler, os.path.join(results_dir, 'bvh'), "%05d.bvh" % count)
                    if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                        np.save(pjoin(results_dir_expr, "%05d.npy" % count), out_expression)
                        self.write_face_json(out_expression, pjoin(results_dir_expr, 'face_json', "%05d.json" % count))
            count += 1

            if self.opt.ablation == "reverse_ges2exp":
                self.opt.expression_dim, self.opt.dim_pose = self.opt.dim_pose, self.opt.expression_dim



        torch.distributed.barrier()
        if rank == 0:
            results_dir = os.path.join(os.getcwd(), results_dir)
            if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                results_dir_expr = os.path.join(os.getcwd(), results_dir_expr)

            if self.opt.expression_only or self.opt.net_dim_pose == 192:
                pred_filename_list = os.listdir(results_dir_expr); pred_filename_list.sort()
                self.gen_face_testset(results_dir_expr, pred_filename_list)
                gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES")
                try: 
                    print("Running face test")
                    os.chdir("0_BEAT_ori/codes/audio2pose/")
                    os.system(f"CUDA_VISIBLE_DEVICES={gpu_ids} python test_face_ddpm_cjm.py --config configs/ddpm_beat_4english_15_141_test_face.yaml --ddpm_result_path {results_dir_expr} --port 34253 --stride 34")
                    os.chdir("../../../")
                except:
                    print("Failed to run face test")
                    
            print("Running pose test")
            os.chdir("0_BEAT_ori/codes/audio2pose/")
            os.system(f"CUDA_VISIBLE_DEVICES={gpu_ids} python test_ddpm_cjm.py --config configs/ddpm_beat_4english_15_141_test.yaml --ddpm_result_path {results_dir} --port 12734 --stride 34")
            if self.opt.net_dim_pose == self.opt.dim_pose + self.opt.expression_dim:
                print("Running GesExpr test")
                os.system(f"CUDA_VISIBLE_DEVICES={gpu_ids} python test_ddpm_cjm_GesExpr.py --config configs/ddpm_beat_4english_15_141_test_GesExpr.yaml --gesture_face_path {os.path.join(results_dir, 'axis_angle')} {results_dir_expr} --port 45263 --stride 34")
                
            os.chdir("../../../")
            print("Finished")
        return results_dir
    
    def test_custom_aud(self, test_audio_path, test_dataset):
        from utils.custom_audio_runtime import validate_custom_audio_request
        from utils.audio_conditioning import build_legacy_windowed_conditions, load_audio_16k
        from utils.window_stitching import inference_window_starts

        model_dir = pjoin(self.opt.model_dir, self.opt.ckpt)
        input_contract = getattr(self, 'custom_input_contract', None) or validate_custom_audio_request(self.opt, model_dir)
        recipe = self.opt.custom_audio_recipe
        rank, world_size = get_dist_info()
        self.to(self.device)
        self.opt.is_train = False
        cur_epoch = 0

        cur_epoch, it, _, _, _ = self.load(model_dir)

        if self.opt.expAddHubert or self.opt.addHubert:
            from utils.hubert import load_hubert_components
            wav2vec2_processor, hubert_model = load_hubert_components(
                model_name=input_contract['hubert_directory'], device=self.device
            )
        else:
            wav2vec2_processor, hubert_model = None, None

        if os.path.isdir(test_audio_path):
            aud_list = os.listdir(test_audio_path)
            aud_list = [aud for aud in aud_list if aud.endswith(".wav") or aud.endswith(".mp3")]
            aud_list.sort()
        else:
            aud_list = [os.path.basename(test_audio_path)]
            test_audio_path = os.path.dirname(test_audio_path)
        
        def get_windows(x, size, step):
            return make_inference_windows(
                x, size, step, int(getattr(self.opt, 'fm_future_lookahead_frames', 0))
            )
                

        # p_id = 2 # [2, 4, 6, 8]
        

        logs = OrderedDict()
        self.encoder.eval()


        ckpt_epoch = f"ckpt_e{cur_epoch}"
        if 'fgd_best' in model_dir:
            ckpt_epoch = f"BestFGD_e{cur_epoch}"
        elif 'mse_best' in model_dir:
            ckpt_epoch = f"BestMSE_e{cur_epoch}"
        elif 'pck_best' in model_dir:
            ckpt_epoch = f"BestPCK_e{cur_epoch}"
        if self.opt.ddim:
            ckpt_epoch = ckpt_epoch + f"_{self.opt.timestep_respacing}"
            if self.opt.addBlend:
                ckpt_epoch = ckpt_epoch + f"_lastStepInterp"
        


        # Keep changed conditioning and explicit historical reproduction separate.
        ckpt_epoch += f"_{recipe}_{input_contract['contract_id'][:12]}"
        for p_id_ori in input_contract['speaker_ids']:
            results_dir = pjoin("results", f"{self.opt.dataset_name}_{self.opt.n_poses}", self.opt.mode, self.opt.name, ckpt_epoch, f"pid_{p_id_ori}")

            if self.opt.rename:
                results_dir = pjoin("results", f"{self.opt.dataset_name}_{self.opt.n_poses}", self.opt.mode, self.opt.rename, ckpt_epoch, f"pid_{p_id_ori}")

            middle_name = self.opt.mode
            # if self.opt.overlap_len > 0:
            if self.opt.fix_very_first:
                results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}_fix_very_first")
                middle_name = f"{self.opt.name}/fixStart{self.opt.overlap_len}_fix_very_first"
            else:
                results_dir = results_dir.replace(self.opt.name, f"{self.opt.name}/fixStart{self.opt.overlap_len}")
                middle_name = f"{self.opt.name}/fixStart{self.opt.overlap_len}"
            

            if self.opt.usePredExpr:
                results_dir = results_dir.replace(middle_name, middle_name + "_usePredExpr")

            if self.opt.output_gt:
                results_dir = results_dir.replace(middle_name, middle_name + "_GT")
            
                
            if not os.path.exists(results_dir):
                os.makedirs(results_dir, exist_ok=True)

            if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                ori_results_dir = results_dir
                results_dir = os.path.join(ori_results_dir, "gesture")
                results_dir_expr = os.path.join(ori_results_dir, "expression")

                os.makedirs(pjoin(results_dir_expr, 'face_json'), exist_ok=True)
                os.makedirs(pjoin(results_dir, 'bvh'), exist_ok=True)
                os.makedirs(results_dir, exist_ok=True)
                os.makedirs(results_dir_expr, exist_ok=True)
        

            p_id = p_id_ori - 1
            p_id = torch.ones((1, 1)) * p_id  # One audio is generated per iteration.
            p_id = self.one_hot(p_id, self.opt.speaker_dim).detach().to(self.device)
            
            sr = 16000
            
            for i, name in enumerate(aud_list):
                preprocessing_time = 0.0
                generation_time = 0.0
                aud_path = os.path.join(test_audio_path, name)
                if name.endswith((".wav", ".mp3")):
                    # HuBERT expects real 16 kHz samples. librosa.load() would
                    # otherwise silently resample to its 22.05 kHz default.
                    if recipe == 'legacy_windowed':
                        aud_ori, sr = load_audio_16k(aud_path), 16000
                    else:
                        aud_ori, sr = librosa.load(aud_path, sr=16000, mono=True)
                elif name.endswith(".npy"):
                    aud_ori = np.load(aud_path)
                    sr = 16000
                
                if aud_ori.ndim != 1 or len(aud_ori) == 0:
                    raise ValueError('Custom audio must contain nonempty mono samples')
                target_frames = max(1, len(aud_ori) * 15 // sr)
                lookahead_frames = int(getattr(self.opt, 'fm_future_lookahead_frames', 0))
                window_step = (int(self.opt.stride) if lookahead_frames > 0
                               else self.opt.n_poses - self.opt.overlap_len)
                real_frame_count = target_frames
                starts = inference_window_starts(
                    target_frames, self.opt.n_poses, window_step, lookahead_frames
                )
                _cuda_synchronize(self.device)
                time_start = time.perf_counter()
                if recipe == 'legacy_windowed':
                    conditions = build_legacy_windowed_conditions(
                        aud_ori, starts, wav2vec2_processor, hubert_model, self.device
                    )
                    audio_emb_list = [torch.from_numpy(mel).unsqueeze(0).to(self.device)
                                      for mel in conditions['mel']]
                    add_cond_list = [
                        {'pretrain_aud_feat': feat.unsqueeze(0).to(self.device)}
                        for feat in conditions['hubert']
                    ] if conditions['hubert'] is not None else [{} for _ in starts]
                    window_metadata = conditions['windows']
                else:
                    # Named historical path: full-clip normalization/context differs
                    # from training windows. Retained as a context diagnostic;
                    # complete historical experiments use their frozen scripts.
                    aud = librosa.resample(aud_ori, orig_sr=sr, target_sr=18000)
                    mel = librosa.feature.melspectrogram(
                        y=aud, sr=18000, hop_length=1200, n_mels=128
                    )[..., :target_frames]
                    audio_emb = torch.from_numpy(mel.T).unsqueeze(0).to(self.device)
                    audio_emb_list = get_windows(audio_emb, self.opt.n_poses, window_step)
                    add_cond = {}
                    if hubert_model is not None:
                        feat = get_hubert_from_16k_speech_long(
                            hubert_model, wav2vec2_processor,
                            torch.from_numpy(aud_ori).unsqueeze(0).to(self.device),
                            device=self.device,
                        )
                        add_cond['pretrain_aud_feat'] = F.interpolate(
                            feat.swapaxes(-1, -2).unsqueeze(0), size=target_frames,
                            mode='linear', align_corners=True,
                        ).swapaxes(-1, -2).to(self.device)
                    add_cond_list = (get_windows(add_cond, self.opt.n_poses, window_step)
                                     if add_cond else [{} for _ in starts])
                    window_metadata = {'source_frames': starts, 'context': 'historical_full_clip'}
                motions_list = [torch.zeros((1, self.opt.n_poses, self.opt.net_dim_pose),
                                             device=self.device) for _ in starts]
                if not (len(audio_emb_list) == len(add_cond_list) == len(motions_list)):
                    raise RuntimeError('Audio and motion window timelines differ')
                _cuda_synchronize(self.device)
                preprocessing_time += time.perf_counter() - time_start
                from utils.deployment_contract import hash_file
                with open(pjoin(results_dir, f"{os.path.splitext(name)[0]}.conditioning.json"),
                          'w', encoding='utf-8') as metadata_file:
                    json.dump({
                        'input_contract': input_contract, 'effective_audio_recipe': recipe,
                        'quality_admission': 'NOT_EVALUATED',
                        'source_audio_sha256': hash_file(aud_path),
                        'decoded_sample_count': len(aud_ori), 'sample_rate': sr,
                        'real_frame_count': real_frame_count, 'windows': window_metadata,
                    }, metadata_file, indent=2)

                out_motions = []
                for ii, [audio_emb, motions] in enumerate(zip(audio_emb_list, motions_list)):
                    print(f"Rank {rank}, Style: pid_{p_id_ori}: Name: {os.path.basename(aud_path)}, Video {i+1} / {len(aud_list)}, Clip {ii+1} / {len(audio_emb_list)} ")
                    add_cond = add_cond_list[ii]
                    inpaint_dict = {}
                    if self.opt.overlap_len > 0:
                        inpaint_dict['gt'] = torch.zeros_like(motions)
                        inpaint_dict['outpainting_mask'] = torch.zeros_like(motions, dtype=torch.bool,
                                                        device=motions.device)  # Do outpainting/generation in those frames
                        
                        if ii == 0:
                            if self.opt.fix_very_first:
                                inpaint_dict['outpainting_mask'][..., :self.opt.overlap_len, :] = True  # True means use gt motion 
                                inpaint_dict['gt'][:, :self.opt.overlap_len, ...] = motions[:, :self.opt.overlap_len, ...]
                            else:
                                pass
                        elif ii > 0:
                            continued = make_prefix_inpaint(
                                motions,
                                outputs,
                                self.opt.overlap_len,
                                lookahead_frames=lookahead_frames,
                            )
                            inpaint_dict.update(continued)

                    
                    _cuda_synchronize(self.device)
                    time_4 = time.perf_counter()
                    outputs = self.generate_batch(audio_emb, p_id, self.opt.net_dim_pose, add_cond, inpaint_dict)
                    _cuda_synchronize(self.device)
                    time_end = time.perf_counter()
                    generation_time += time_end - time_4

                    outputs_np = outputs.cpu().numpy()
                    commit_end = inference_commit_end(
                        outputs_np.shape[1], window_step, lookahead_frames,
                        final=ii == len(motions_list) - 1,
                    )
                    out_motions.append(outputs_np[:, :commit_end])
                    
                    if self.opt.debug:
                        break

                out_motions = np.concatenate(out_motions, 1)[:, :real_frame_count]
                total_time = preprocessing_time + generation_time
                frame_count = out_motions.shape[1]
                print(
                    f"End-to-end time: {total_time:.3f}s; frames: {frame_count}; "
                    f"FPS: {frame_count / max(total_time, 1e-9):.2f}"
                )
                print(
                    f"Generation time: {generation_time:.3f}s; "
                    f"sampling FPS: {frame_count / max(generation_time, 1e-9):.2f}; "
                    f"audio preprocessing: {preprocessing_time:.3f}s"
                )
                if self.opt.flow_matching:
                    nfe = self.diffusion.sample_steps * self.diffusion.nfe_per_step
                    print(f"FM solver: {self.diffusion.solver}; steps: {self.diffusion.sample_steps}; NFE/window: {nfe}")
                    
                
                if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                    out_motions, out_expression = np.split(out_motions, [self.opt.split_pos], axis=-1)


                if getattr(self.opt, 'rot_6d', False):
                    B, T, C = out_motions.shape
                    n_j = C // 6
                    mat_o = rot_cvt.rotation_6d_to_matrix(torch.from_numpy(out_motions).reshape(B * T, n_j, 6))
                    aa_o = rot_cvt.matrix_to_axis_angle(mat_o).reshape(B, T, n_j * 3)
                    
                    # For FGD metric saving, save normalized axis-angle
                    std_safe = np.maximum(test_dataset.std_pose_axis_angle, 1e-2)
                    mean_t = torch.from_numpy(test_dataset.mean_pose_axis_angle)
                    std_t = torch.from_numpy(std_safe)
                    aa_norm_o = (aa_o - mean_t) / std_t
                    axis_angle_out_path = os.path.join(results_dir, "axis_angle")
                    os.makedirs(axis_angle_out_path, exist_ok=True)
                    np.save(pjoin(axis_angle_out_path, f"{name.split('.')[0]}.npy"), aa_norm_o.numpy())
                    
                    # Use raw axis-angle directly to convert to Euler angles without any scale distortion
                    euler_out = rot_cvt.axis_angle_to_euler_angles(aa_o.reshape(B, T, n_j, 3)).reshape(B, T, n_j * 3)
                    euler_out = euler_out * (180 / np.pi)
                    out_motions = (euler_out - test_dataset.mean_pose) / test_dataset.std_pose
                    out_motions = out_motions.numpy()
                elif self.opt.axis_angle:
                    axis_angle_out_path = os.path.join(results_dir, "axis_angle")
                    os.makedirs(axis_angle_out_path, exist_ok=True)
                    np.save(pjoin(axis_angle_out_path, f"{name.split('.')[0]}.npy"), out_motions)

                    out_motions = torch.from_numpy(out_motions)
                    denorm_out = out_motions * test_dataset.axis_angle_std_for_cache + test_dataset.mean_pose_axis_angle
                    B, T, C = denorm_out.shape
                    euler_out = rot_cvt.axis_angle_to_euler_angles(denorm_out.reshape(B, T, C//3, 3)).reshape(B,T,C)
                    euler_out = euler_out * (180 / np.pi)
                    out_motions = (euler_out - test_dataset.mean_pose) / test_dataset.std_pose
                    out_motions = out_motions.numpy()
                

                np.save(pjoin(results_dir, f"{name.split('.')[0]}.npy"), out_motions)
                dim_pose_eval = 141 if getattr(self.opt, 'rot_6d', False) else self.opt.dim_pose
                out_denorm_euler = euler_out.reshape(-1, dim_pose_eval).numpy()
                if getattr(self.opt, 'custom_bvh_template', None):
                    self.result2target_vis(
                        out_denorm_euler, os.path.join(results_dir, 'bvh'),
                        f"{name.split('.')[0]}.bvh", template_path=self.opt.custom_bvh_template,
                    )
                if self.opt.unidiffuser or self.opt.net_dim_pose == 192:
                    np.save(pjoin(results_dir_expr, f"{name.split('.')[0]}.npy"), out_expression)
                    self.write_face_json(out_expression, pjoin(results_dir_expr, 'face_json', f"{name.split('.')[0]}.json"))



        print("Finished")
        return results_dir
    
    def gen_face_testset(self, results_dir, pred_filename_list):
        filename_list = os.listdir(f"data/BEAT/beat_cache/{self.opt.beat_cache_name}/test/facial52")
        filename_list.sort()
        pred_filename_list = [name for name in pred_filename_list if name.endswith(".npy")]
        
        json_dir = os.path.join(results_dir, "face_json_test")
        os.makedirs(json_dir, exist_ok=True)
        
        for filename, pred_filename in tqdm(zip(filename_list, pred_filename_list)):
            out_dict = {}
            out_dict["names"] = self.facial_list
            out_dict["frames"] = []
            
            pred = np.load(os.path.join(results_dir, pred_filename)).squeeze()
            for jj, ff in enumerate(pred):
                frame_dict = {}
                ff = ff * self.face_std + self.face_mean
                frame_dict["weights"] = ff.tolist()
                frame_dict["time"] = jj * (1/15)
                frame_dict["rotation"] = []
                out_dict["frames"].append(frame_dict)
            with open(os.path.join(json_dir, filename), "w") as f:
                json.dump(out_dict, f, indent=4)

    def write_face_json(self, pred, out_path):
        out_dict = {}
        out_dict["names"] = self.facial_list
        out_dict["frames"] = []
        pred = np.asarray(pred)
        if pred.ndim not in (2, 3) or pred.shape[-1] != len(self.facial_list):
            raise ValueError('Face output must have shape [T,51] or [1,T,51]')
        if pred.ndim == 3 and pred.shape[0] != 1:
            raise ValueError('One face JSON file represents one sequence')
        for jj, ff in enumerate(pred.reshape(-1, len(self.facial_list))):
            frame_dict = {}
            ff = ff * self.face_std + self.face_mean
            frame_dict["weights"] = ff.tolist()
            frame_dict["time"] = jj * (1/15)
            frame_dict["rotation"] = []
            out_dict["frames"].append(frame_dict)
        with open(out_path, "w") as f:
            json.dump(out_dict, f, indent=4)

    def result2target_vis(self, denorm_rot_euler, save_dir, bvh_name, template_path=None):
        gt_bvh_path = template_path or f'data/BEAT/beat_cache/{self.opt.beat_cache_name}/test/bvh_rot_vis/2_scott_0_1_1.bvh'
        ori_list = data_tools.joints_list["beat_joints"]
        target_list = data_tools.joints_list["spine_neck_141"]
        sync_v1_layout = str(self.opt.beat_cache_name).endswith("_sync_v1")
        file_content_length = 431
            
        #print(short_name)
        wirte_file =  open(os.path.join(save_dir, bvh_name),'w+')
        with open(gt_bvh_path,'r') as pose_data_pre:
            pose_data_pre_file = pose_data_pre.readlines()
            for j, line in enumerate(pose_data_pre_file[0:file_content_length]):
                    wirte_file.write(line)
            offset_data = pose_data_pre_file[file_content_length]
            offset_data = np.fromstring(offset_data, dtype=float, sep=' ')
        wirte_file.close()

        wirte_file = open(os.path.join(save_dir, bvh_name),'r')
        ori_lines = wirte_file.readlines()
        ori_lines[file_content_length-2] = 'Frames: ' + str(len(denorm_rot_euler)) + '\n'
        wirte_file.close() 



        wirte_file = open(os.path.join(save_dir, bvh_name),'w+')
        wirte_file.writelines(i for i in ori_lines[:file_content_length])    
        wirte_file.close() 

        # Preserve equivalent continuous Euler branches for BVH consumers.
        denorm_rot_euler = np.rad2deg(
            np.unwrap(np.deg2rad(denorm_rot_euler), axis=0)
        )

        with open(os.path.join(save_dir, bvh_name),'a+') as wirte_file: 
            data_each_file = []
            for j, data in enumerate(denorm_rot_euler):
                data_rotation = offset_data.copy()
                if sync_v1_layout:
                    data_rotation[np.asarray(SYNC_V1_141_CHANNELS)] = data
                else:
                    for iii, (k, v) in enumerate(target_list.items()):
                        data_rotation[ori_list[k][1]-v:ori_list[k][1]] = data[iii*3:iii*3+3]
                data_each_file.append(data_rotation)
        
            for line_data in data_each_file:
                line_data = np.array2string(line_data, max_line_width=np.inf, precision=6, suppress_small=False, separator=' ')
                wirte_file.write(line_data[1:-2]+'\n')

@torch.no_grad()
def get_hubert_from_16k_speech_long(hubert_model, wav2vec2_processor, speech, device="cuda:0"):
    hubert_model = hubert_model.to(device)
    # if speech.ndim ==2:
    #     speech = speech[:, 0] # [T, 2] ==> [T,]
    input_values_all = wav2vec2_processor(speech, return_tensors="pt", sampling_rate=16000).input_values.squeeze(0) # [1, T]
    input_values_all = input_values_all.to(device)
    if input_values_all.shape[-1] == 0:
        raise ValueError('HuBERT requires nonempty audio')
    if input_values_all.shape[-1] < 400:
        input_values_all = F.pad(input_values_all, (0, 400 - input_values_all.shape[-1]))
    # For long audio sequence, due to the memory limitation, we cannot process them in one run
    # HuBERT process the wav with a CNN of stride [5,2,2,2,2,2], making a stride of 320
    # Besides, the kernel is [10,3,3,3,3,2,2], making 400 a fundamental unit to get 1 time step.
    # So the CNN is euqal to a big Conv1D with kernel k=400 and stride s=320
    # We have the equation to calculate out time step: T = floor((t-k)/s)
    # To prevent overlap, we set each clip length of (K+S*(N-1)), where N is the expected length T of this clip
    # The start point of next clip should roll back with a length of (kernel-stride) so it is stride * N
    kernel = 400
    stride = 320
    clip_length = stride * 1000
    num_iter = input_values_all.shape[1] // clip_length
    expected_T = (input_values_all.shape[1] - (kernel-stride)) // stride
    res_lst = []
    for i in range(num_iter):
        if i == 0:
            start_idx = 0
            end_idx = clip_length - stride + kernel
        else:
            start_idx = clip_length * i
            end_idx = start_idx + (clip_length - stride + kernel)
        input_values = input_values_all[:, start_idx: end_idx]
        hidden_states = hubert_model.forward(input_values).last_hidden_state # [B=1, T=pts//320, hid=1024]
        res_lst.append(hidden_states[0])
    if num_iter > 0:
        input_values = input_values_all[:, clip_length * num_iter:]
    else:
        input_values = input_values_all
    # if input_values.shape[1] != 0:
    if input_values.shape[1] >= kernel: # if the last batch is shorter than kernel_size, skip it            
        hidden_states = hubert_model(input_values).last_hidden_state # [B=1, T=pts//320, hid=1024]
        res_lst.append(hidden_states[0])
    
    ret = torch.cat(res_lst, dim=0).cpu() # [T, 1024]
    # assert ret.shape[0] == expected_T
    assert abs(ret.shape[0] - expected_T) <= 1
    if ret.shape[0] < expected_T:
        ret = torch.nn.functional.pad(ret, (0,0,0,expected_T-ret.shape[0]))
    else:
        ret = ret[:expected_T]
    return ret


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3
    
class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'
