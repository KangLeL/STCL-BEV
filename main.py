import os.path as osp
import copy
import sys

import torch
import lightning as pl
import matplotlib.pyplot as plt
import numpy as np
import json
from kornia.geometry.transform.imgwarp import warp_perspective
from pytorch_metric_learning.losses import SupConLoss
from torchvision.utils import make_grid
from evaluation.mAP_nuscenes import NuscenesDetectionEvaluator
from models import MVDet
from models.loss import FocalLoss, compute_rot_loss
from tracking.multitracker import JDETracker
from tracking.motion_tracker import JDETracker as MotionTracker
from utils import vox, basic, decode
from utils.reidtool import IDManager
from evaluation.mod import modMetricsCalculator
from evaluation.mot_bev import mot_metrics, mot_metrics_pedestrian
from evaluation.plot_heatmap import plot_heatmap
from nuscenes.eval.common.config import config_factory
import time


def _log_dir_from_cli_args():
    args = sys.argv[1:]
    for option in ('--ckpt_path', '--ckpt', '--config', '-c'):
        option_prefix = f'{option}='
        for idx, arg in enumerate(args):
            path = None
            if arg == option and idx + 1 < len(args):
                path = args[idx + 1]
            elif arg.startswith(option_prefix):
                path = arg[len(option_prefix):]
            if path is None:
                continue

            path = osp.normpath(path)
            if osp.basename(path) == 'last.ckpt':
                path = osp.dirname(path)
            if osp.basename(path) == 'checkpoints':
                path = osp.dirname(path)
            if osp.basename(path) == 'config.yaml':
                path = osp.dirname(path)
            if osp.basename(path).startswith('version_'):
                return path

    return None


_PRINTED_LOG_DIRS = set()


def _print_log_dir_name(trainer=None, logger=None, log_dir=None):
    candidates = []

    if log_dir is None:
        log_dir = _log_dir_from_cli_args()
    candidates.append(log_dir)

    if trainer is not None:
        candidates.append(getattr(trainer, 'log_dir', None))
        candidates.append(getattr(trainer, 'logger', None))
        candidates.extend(getattr(trainer, 'loggers', []))

    candidates.append(logger)

    for candidate in candidates:
        if candidate is None:
            continue

        if isinstance(candidate, str) or hasattr(candidate, '__fspath__'):
            candidate_log_dir = candidate
        else:
            candidate_log_dir = getattr(candidate, 'log_dir', None)
        if candidate_log_dir is None:
            continue

        candidate_log_dir = osp.normpath(str(candidate_log_dir))
        if candidate_log_dir in _PRINTED_LOG_DIRS:
            return

        _PRINTED_LOG_DIRS.add(candidate_log_dir)
        print(f"Log folder: {osp.basename(candidate_log_dir)}", flush=True)
        return


class LogDirNamePrinter(pl.Callback):
    def __init__(self):
        super().__init__()
        self._printed_log_dirs = set()

    def _print_log_dir_name(self, trainer=None, log_dir=None):
        _print_log_dir_name(trainer=trainer, log_dir=log_dir)

    def setup(self, trainer, pl_module, stage=None):
        self._print_log_dir_name(trainer)

    def on_fit_start(self, trainer, pl_module):
        self._print_log_dir_name(trainer)

    def on_validation_start(self, trainer, pl_module):
        self._print_log_dir_name(trainer)

    def on_test_start(self, trainer, pl_module):
        self._print_log_dir_name(trainer)

    def on_predict_start(self, trainer, pl_module):
        self._print_log_dir_name(trainer)


class WorldTrackModel(pl.LightningModule):
    def __init__(
            self,
            model_name='mvdet',
            encoder_name='res18',
            learning_rate=1e-3,
            resolution=(200, 4, 200),
            bounds=(-75, 75, -75, 75, -1, 5),
            num_cameras=None,
            num_ids=None,
            num_classes=None,
            bev_offset_dim=2,
            task='pedestrian',
            depth=(100, 2.0, 25),
            scene_centroid=(0.0, 0.0, 0.0),
            max_detections=60,
            conf_threshold=0.4,
            gating_threshold=60,
            useGCD=False,
            use_GTE=False,
            fusion_type=None,
            gnn_type=None,
            gnn_layers=0,
            use_deformable=False,
            deformable_dim=128,
            use_Temporal=False,
            use_new_deformable=False,
            use_pre_id_feat=False,
            pretrained_weights=None,
            strict_load=False,
            max_history=0,
            freeze_backbone=False,
            use_early_fusion=False,
    ):
        super().__init__()
        self.model_name = model_name
        self.encoder_name = encoder_name
        self.learning_rate = learning_rate
        self.resolution = resolution
        self.Y, self.Z, self.X = self.resolution
        self.bounds = bounds
        self.max_detections = max_detections
        self.D, self.DMIN, self.DMAX = depth
        self.conf_threshold = conf_threshold
        self.gating_threshold = gating_threshold
        self.freeze_backbone = freeze_backbone
        self._training_freeze_applied = False
        self.task = task
        self.is_vehicle_task = task == 'vehicle'
        if self.is_vehicle_task:
            num_classes = 3 if num_classes is None else num_classes
            bev_offset_dim = 4
            num_ids = 2 if num_ids is None else num_ids

        # Loss
        self.center_loss_fn = FocalLoss()
        self.classification_loss = torch.nn.CrossEntropyLoss()
        self.contrastive_loss = SupConLoss()
        self.use_pre_id_feat = use_pre_id_feat
        self.id_manager = IDManager(history_size=0, momentum=0.7)

        # Test
        self.moda_gt_list, self.moda_pred_list = [], []
        self.mota_gt_list, self.mota_pred_list = [], []
        self.mota_frame_gt_list, self.mota_frame_pred_list = [], []
        self.mAP_gt_dict, self.mAP_pred_dict = {}, {}
        self.mAP_results_gt, self.mAP_results_pred = {}, {}
        self.test_tracker = None
        self._last_test_sequence_num = None
        self._reset_test_tracker()

        # Model
        if model_name == 'mvdet':
            self.model = MVDet(self.Y, self.Z, self.X, encoder_type=self.encoder_name,
                               num_cameras=num_cameras, num_ids=num_ids, num_classes=num_classes,
                               bev_offset_dim=bev_offset_dim, useGCD=useGCD, fusion_type=fusion_type,
                               use_GTE=use_GTE, gnn_type=gnn_type, gnn_layers=gnn_layers, use_deformable=use_deformable,
                               deformable_dim=deformable_dim, use_Temporal=use_Temporal,
                               use_new_deformable=use_new_deformable,
                               max_history=max_history, use_early_fusion=use_early_fusion)


        else:
            raise ValueError(f'Unknown model name {self.model_name}')

        self.id_head = None if self.is_vehicle_task else torch.nn.Linear(self.model.decoder.reid_feat, num_ids)
        self.scene_centroid = torch.tensor(scene_centroid, device=self.device).reshape([1, 3])
        self.vox_util = vox.VoxelUtil(self.Y, self.Z, self.X, scene_centroid=self.scene_centroid, bounds=self.bounds)
        self.save_hyperparameters()
        self.pre_valid_bev = None
        # self.moment = 0.8
        # self.pre_id_feat = None
        # self.pre_id_target = None
        self.pre_index = -2
        self.current_index = None
        self._last_projection_log_step = None

        # 加载预训练权重（非严格模式）
        if pretrained_weights:
            state_dict = torch.load(pretrained_weights, map_location="cpu")['state_dict']

            # 1. 非严格加载：忽略不匹配的键
            if not strict_load:
                current_state = self.state_dict()
                filtered_state = {k: v for k, v in state_dict.items()
                                  if k in current_state and v.shape == current_state[k].shape}
                missing_keys = [k for k in current_state if k not in filtered_state]
                unexpected_keys = [k for k in state_dict if k not in current_state]

                print(f"Loaded {len(filtered_state)}/{len(state_dict)} parameters")
                print(f"Current model has loaded {len(filtered_state)}/{len(current_state)} parameters")
                print(f"Missing keys: {missing_keys}")
                print(f"Unexpected keys: {unexpected_keys}")

                self.load_state_dict(filtered_state, strict=False)
            else:
                self.load_state_dict(state_dict, strict=True)

    def _reset_test_tracker(self):
        if self.is_vehicle_task:
            self.test_tracker = MotionTracker(conf_thres=self.conf_threshold)
        else:
            self.test_tracker = JDETracker(conf_thres=self.conf_threshold, gating_threshold=self.gating_threshold)

    def _apply_training_freeze(self):
        if not self.freeze_backbone or self._training_freeze_applied:
            return
        if self.is_vehicle_task and self.model.max_history > 0:
            for name, param in self.named_parameters():
                param.requires_grad = 'new_fusion_temporal' in name
        else:
            for name, param in self.named_parameters():
                if 'new' in name or 'head' in name:
                    continue
                param.requires_grad = False
        self._training_freeze_applied = True

    def _unfreeze_all_parameters(self):
        for param in self.parameters():
            param.requires_grad = True
        self._training_freeze_applied = False

    def forward(self, item):
        """
        B = batch size, S = number of cameras, C = 3, H = img height, W = img width
        rgb_cams: (B,S,C,H,W)
        pix_T_cams: (B,S,4,4)
        cams_T_global: (B,S,4,4)
        ref_T_global: (B,4,4)
        vox_util: vox util object
        """
        self.current_index = item.get('index', item['frame'])
        # inputs = (
        #     item['img'],
        #     item['intrinsic'],
        #     item['extrinsic'],
        #     self.vox_util,
        #     item['ref_T_global'],
        #     item['history_imgs'],
        #     item['history_intrins'],
        #     item['history_extrins'],
        #     item['valid_bev'] if 'valid_bev' in item else None,
        #     item['index']
        # )
        # from thop import profile
        #
        # flops, params = profile(self.model, inputs=inputs)
        #
        # print("FLOPs:", flops / 1e9, "GFLOPs")
        # print("Params:", params / 1e6, "M")
        return self.model(
            rgb_cams=item['img'],
            pix_T_cams=item['intrinsic'],
            cams_T_global=item['extrinsic'],
            vox_util=self.vox_util,
            ref_T_global=item['ref_T_global'],
            history_imgs=item.get('history_imgs'),
            history_intrins=item.get('history_intrins'),
            history_extrins=item.get('history_extrins'),
            valid_bev=item['valid_bev'] if 'valid_bev' in item else None,
            index=self.current_index
        )

    def loss(self, target, output):
        if self.is_vehicle_task:
            return self.vehicle_loss(target, output)

        center_e = output['instance_center']
        offset_e = output['instance_offset']
        size_e = output['instance_size']
        rot_e = output['instance_rot']
        feat_bev_e = output['instance_id_feat']  # B,nids,Y,X
        center_img_e = output['img_center']
        offset_img_e = output['img_offset']
        size_img_e = output['img_size']
        feat_img_e = output['img_id_feat']

        valid_g = target['valid_bev']
        center_g = target['center_bev']
        offset_g = target['offset_bev']
        size_g = target['size_bev']
        rotbin_g = target['rotbin_bev']
        rotres_g = target['rotres_bev']
        # depth_g = target['depth']
        id_g = target['pid_bev']  # B,1,Y,X

        B, S = target['center_img'].shape[:2]
        center_img_g = basic.pack_seqdim(target['center_img'], B)
        offset_img_g = basic.pack_seqdim(target['offset_img'], B)
        size_img_g = basic.pack_seqdim(target['size_img'], B)
        valid_img_g = basic.pack_seqdim(target['valid_img'], B)
        id_img_g = basic.pack_seqdim(target['pid_img'], B)  # B*S,1,H/8,W/8

        center_loss = self.center_loss_fn(basic._sigmoid(center_e), center_g)
        offset_loss = torch.abs(offset_e - offset_g).sum(dim=1, keepdim=True)
        offset_loss = 10 * basic.reduce_masked_mean(offset_loss, valid_g)

        if size_g.any():
            size_loss = torch.abs(size_e - size_g).sum(dim=1, keepdim=True)
            size_loss = basic.reduce_masked_mean(size_loss, valid_g)
            rot_loss = compute_rot_loss(rot_e, rotbin_g, rotres_g, valid_g)
        else:
            size_loss = torch.tensor(0.)
            rot_loss = torch.tensor(0.)

        center_factor = 1 / (2 * torch.exp(self.model.center_weight))
        center_loss = 10.0 * center_factor * center_loss
        center_uncertainty_loss = 0.5 * self.model.center_weight

        offset_factor = 1 / (2 * torch.exp(self.model.offset_weight))
        offset_loss = offset_factor * offset_loss
        offset_uncertainty_loss = 0.5 * self.model.offset_weight

        size_factor = 1 / (2 * torch.exp(self.model.size_weight))
        size_loss = size_factor * size_loss
        size_uncertainty_loss = 0.5 * self.model.size_weight

        rot_factor = 1 / (2 * torch.exp(self.model.rot_weight))
        rot_loss = rot_factor * rot_loss
        rot_uncertainty_loss = 0.5 * self.model.rot_weight

        # img loss
        center_img_loss = self.center_loss_fn(basic._sigmoid(center_img_e), center_img_g) / S
        offset_img_loss = basic.reduce_masked_mean(
            torch.abs(offset_img_e - offset_img_g).sum(dim=1, keepdim=True), valid_img_g) / S
        size_img_loss = basic.reduce_masked_mean(
            torch.abs(size_img_e - size_img_g).sum(dim=1, keepdim=True), valid_img_g) / (10 * S)

        # re_id loss
        valid_g = valid_g.flatten(1)
        valid_img_g = valid_img_g.flatten(1)
        targets = torch.cat([
            id_g.flatten(2).transpose(1, 2)[valid_g],
            id_img_g.flatten(2).transpose(1, 2)[valid_img_g]
        ]).squeeze(-1)
        feats = torch.cat([
            feat_bev_e.flatten(2).transpose(1, 2)[valid_g],
            feat_img_e.flatten(2).transpose(1, 2)[valid_img_g]
        ])

        all_feats, all_targets = feats, targets

        if self.use_pre_id_feat:
            if self.pre_index + 1 == self.current_index:
                pre_id_feat, pre_id_target = self.id_manager.get_feature_bank()
                if pre_id_feat.shape[0] > 0:
                    pre_id_feat = pre_id_feat.to(feats.device)
                    pre_id_target = pre_id_target.to(targets.device)
                    all_feats = torch.cat([feats, pre_id_feat], dim=0)
                    all_targets = torch.cat([targets, pre_id_target], dim=0)
            else:
                self.id_manager.reset()
            self.id_manager.update_feature_bank(feats, targets)
            self.pre_index = self.current_index

        ids = self.id_head(feats)
        reid_class_loss = self.classification_loss(ids, targets) * 0.2
        reid_contras_loss = self.contrastive_loss(all_feats, all_targets) * 0.8

        loss_dict = {
            'center_loss': center_loss,
            'offset_loss': offset_loss,
            'size_loss': size_loss,
            'rot_loss': rot_loss,

            'center_img': center_img_loss,
            'offset_img': offset_img_loss,
            'size_img': size_img_loss,

            'reid_class_loss': reid_class_loss,
            'reid_contras_loss': reid_contras_loss,
        }
        stats_dict = {
            'center_uncertainty_loss': center_uncertainty_loss,
            'offset_uncertainty_loss': offset_uncertainty_loss,
            'size_uncertainty_loss': size_uncertainty_loss,
            'rot_uncertainty_loss': rot_uncertainty_loss,
        }
        total_loss = sum(loss_dict.values()) + sum(stats_dict.values())

        return total_loss, loss_dict, stats_dict

    def vehicle_loss(self, target, output):
        center_e = output['instance_center']
        offset_e = output['instance_offset']
        size_e = output['instance_size']
        rot_e = output['instance_rot']
        center_img_e = output['img_center']

        valid_g = target['valid_bev']
        center_g = target['center_bev']
        offset_g = target['offset_bev']

        B, S = target['center_img'].shape[:2]
        center_img_g = basic.pack_seqdim(target['center_img'], B)

        center_loss = self.center_loss_fn(basic._sigmoid(center_e), center_g)
        offset_loss = torch.abs(offset_e[:, :2] - offset_g[:, :2]).sum(dim=1, keepdim=True)
        offset_loss = basic.reduce_masked_mean(offset_loss, valid_g)
        tracking_loss = torch.nn.functional.smooth_l1_loss(
            offset_e[:, 2:], offset_g[:, 2:], reduction='none').sum(dim=1, keepdim=True)
        tracking_loss = basic.reduce_masked_mean(tracking_loss, valid_g)

        size_g = target['size_bev']
        rotbin_g = target['rotbin_bev']
        rotres_g = target['rotres_bev']
        size_loss = torch.abs(size_e - size_g).sum(dim=1, keepdim=True)
        size_loss = basic.reduce_masked_mean(size_loss, valid_g)
        rot_loss = compute_rot_loss(rot_e, rotbin_g, rotres_g, valid_g)

        center_factor = 1 / torch.exp(self.model.center_weight)
        center_loss_weight = center_factor * center_loss
        center_uncertainty_loss = self.model.center_weight

        offset_factor = 1 / torch.exp(self.model.offset_weight)
        offset_loss_weight = offset_factor * offset_loss
        offset_uncertainty_loss = self.model.offset_weight

        size_factor = 1 / torch.exp(self.model.size_weight)
        size_loss_weight = size_factor * size_loss
        size_uncertainty_loss = self.model.size_weight

        rot_factor = 1 / torch.exp(self.model.rot_weight)
        rot_loss_weight = rot_factor * rot_loss
        rot_uncertainty_loss = self.model.rot_weight

        tracking_factor = 1 / torch.exp(self.model.offset_weight)
        tracking_loss_weight = tracking_factor * tracking_loss

        center_img_loss = self.center_loss_fn(basic._sigmoid(center_img_e), center_img_g) / S

        loss_dict = {
            'center_loss': 10 * center_loss,
            'offset_loss': 10 * offset_loss,
            'tracking_loss': tracking_loss,
            'size_loss': size_loss,
            'rot_loss': rot_loss,
            'center_img': center_img_loss,
        }
        loss_weight_dict = {
            'center_loss': 10 * center_loss_weight,
            'offset_loss': 10 * offset_loss_weight,
            'tracking_loss': tracking_loss_weight,
            'size_loss': size_loss_weight,
            'rot_loss': rot_loss_weight,
            'center_img': center_img_loss,
        }
        stats_dict = {
            'center_uncertainty_loss': center_uncertainty_loss,
            'offset_uncertainty_loss': offset_uncertainty_loss,
            'size_uncertainty_loss': size_uncertainty_loss,
            'rot_uncertainty_loss': rot_uncertainty_loss,
        }
        total_loss = sum(loss_weight_dict.values()) + sum(stats_dict.values())
        return total_loss, loss_dict, stats_dict


    def training_step(self, batch, batch_idx):
        item, target = batch
        item['valid_bev'] = self.pre_valid_bev

        output = self(item)

        # self.pre_valid_bev = target['valid_bev'].detach()

        total_loss, loss_dict, stats_dict = self.loss(target, output)

        B = item['img'].shape[0]
        self.log('train_loss', total_loss, prog_bar=True, batch_size=B)
        for key, value in loss_dict.items():
            self.log(f'train/{key}', value, batch_size=B)
        for key, value in stats_dict.items():
            self.log(f'stats/{key}', value, batch_size=B)

        self.log_projected_cameras(item)

        return total_loss

    def _print_current_log_dir_name(self):
        trainer = getattr(self, 'trainer', None)
        if trainer is not None and not trainer.is_global_zero:
            return
        _print_log_dir_name(trainer=trainer, logger=getattr(self, 'logger', None))

    def on_fit_start(self) -> None:
        self._print_current_log_dir_name()

    def on_train_start(self) -> None:
        self._print_current_log_dir_name()

    def on_train_epoch_start(self) -> None:
        self._print_current_log_dir_name()
        self.model.reset()
        self.pre_valid_bev = None

    def on_validation_epoch_start(self) -> None:
        self._print_current_log_dir_name()
        self.model.reset()
        self.pre_valid_bev = None

    @torch.no_grad()
    def log_projected_cameras(self, item):
        step = int(self.global_step)
        if self.current_epoch != 0 or step % 1000 != 0:
            return
        if self._last_projection_log_step == step:
            return
        if self.trainer is not None and not self.trainer.is_global_zero:
            return
        if self.logger is None or not hasattr(self.logger, 'experiment'):
            return

        rgb_cams = item['img'][:1].detach()
        pix_T_cams = item['intrinsic'][:1].detach()
        cams_T_global = item['extrinsic'][:1].detach()
        ref_T_global = item['ref_T_global'][:1].detach()

        B, S, C, H, W = rgb_cams.shape
        rgb_cams_ = basic.pack_seqdim(rgb_cams, B)
        pix_T_cams_ = basic.pack_seqdim(pix_T_cams, B)
        cams_T_global_ = basic.pack_seqdim(cams_T_global, B)

        global_T_cams_ = torch.inverse(cams_T_global_)
        ref_T_cams_ = torch.matmul(ref_T_global.repeat(S, 1, 1), global_T_cams_)
        cams_T_ref_ = torch.inverse(ref_T_cams_)

        pix_T_ref_ = torch.matmul(pix_T_cams_[:, :3, :3], cams_T_ref_[:, :3, [0, 1, 3]])
        ref_T_mem = self.vox_util.get_ref_T_mem(B, self.Y, self.Z, self.X)
        ref_T_mem = ref_T_mem[0, [0, 1, 3]][:, [0, 1, 3]]
        pix_T_mem_ = torch.matmul(pix_T_ref_, ref_T_mem)
        mem_T_pix = torch.inverse(pix_T_mem_)

        bev_imgs = warp_perspective(rgb_cams_, mem_T_pix, (self.Y, self.X), align_corners=False).clamp(0, 1)
        coverage = (bev_imgs.abs().sum(dim=1, keepdim=True) > 0.02).float()
        coverage_sum = coverage.view(B, S, 1, self.Y, self.X)[0].sum(dim=0)
        coverage_sum = coverage_sum / max(float(S), 1.0)

        camera_grid = make_grid(bev_imgs, nrow=S, normalize=False)
        coverage_rgb = coverage_sum.repeat(3, 1, 1).clamp(0, 1)

        writer = self.logger.experiment
        writer.add_image('projection/cameras_bev', camera_grid.cpu(), step)
        writer.add_image('projection/coverage', coverage_rgb.cpu(), step)
        self._last_projection_log_step = step

    def validation_step(self, batch, batch_idx):
        item, target = batch
        item['valid_bev'] = self.pre_valid_bev

        output = self(item)

        self.pre_valid_bev = target['valid_bev'].detach()

        if batch_idx % 100 == 0:
            self.plot_data(target, output, batch_idx)

        total_loss, loss_dict, _ = self.loss(target, output)
        if 'reid_class_loss' in loss_dict:
            total_loss -= loss_dict['reid_class_loss']

        B = item['img'].shape[0]
        self.log('val_loss', total_loss, batch_size=B, sync_dist=True)
        for key, value in loss_dict.items():
            self.log(f'val/{key}', value, batch_size=B, sync_dist=True)
        return total_loss

    def on_test_start(self) -> None:
        self._print_current_log_dir_name()
        self._unfreeze_all_parameters()
        self._reset_test_tracker()
        self._last_test_sequence_num = None
        self.model.reset()
        self.pre_valid_bev = None
        self.moda_gt_list, self.moda_pred_list = [], []
        self.mota_gt_list, self.mota_pred_list = [], []
        self.mota_frame_gt_list, self.mota_frame_pred_list = [], []
        self.mAP_gt_dict, self.mAP_pred_dict = {}, {}
        self.mAP_results_gt, self.mAP_results_pred = {}, {}
        self.warmup = 20
        self.total_samples = 0
        self.total_time = 0
        self.profiled_flops = None
        self.profiled_params = sum(p.numel() for p in self.model.parameters())
        self.profiled_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.profile_done = False
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _profile_model_once(self, item):
        if self.profile_done:
            return
        self.profile_done = True
        try:
            from thop import profile
        except ImportError:
            print("THOP is not installed; skipping FLOPs profiling. Install thop to report efficiency/flops_g.")
            return

        class _ProfileWrapper(torch.nn.Module):
            def __init__(self, model, vox_util):
                super().__init__()
                self.model = model
                self.vox_util = vox_util

            def forward(self, rgb_cams, pix_T_cams, cams_T_global, ref_T_global,
                        history_imgs=None, history_intrins=None, history_extrins=None,
                        valid_bev=None, index=None):
                return self.model(
                    rgb_cams=rgb_cams,
                    pix_T_cams=pix_T_cams,
                    cams_T_global=cams_T_global,
                    vox_util=self.vox_util,
                    ref_T_global=ref_T_global,
                    history_imgs=history_imgs,
                    history_intrins=history_intrins,
                    history_extrins=history_extrins,
                    valid_bev=valid_bev,
                    index=index
                )

        was_training = self.model.training
        profile_model = copy.deepcopy(self.model).eval()
        wrapper = _ProfileWrapper(profile_model, self.vox_util).to(self.device)
        inputs = (
            item['img'],
            item['intrinsic'],
            item['extrinsic'],
            item['ref_T_global'],
            item.get('history_imgs'),
            item.get('history_intrins'),
            item.get('history_extrins'),
            item['valid_bev'] if 'valid_bev' in item else None,
            item.get('index', item['frame'])
        )
        try:
            with torch.no_grad():
                flops, params = profile(wrapper, inputs=inputs, verbose=False)
            self.profiled_flops = flops
            print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
            print(f"Params: {self.profiled_params / 1e6:.2f} M")
        except Exception as exc:
            print(f"Skipping FLOPs profiling because THOP failed: {exc}")
        finally:
            del wrapper
            del profile_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            if was_training:
                self.model.train()

    def _start_test_timer(self, batch_idx):
        if batch_idx <= self.warmup:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _stop_test_timer(self, start_time, batch_size):
        if start_time is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.total_time += time.perf_counter() - start_time
        self.total_samples += batch_size

    def vehicle_test_step(self, batch, batch_idx):
        item, target = batch
        current_seq = int(item['sequence_num'].flatten()[0].item())
        if self._last_test_sequence_num is None or current_seq != self._last_test_sequence_num:
            self._reset_test_tracker()
            self.model.reset()
            self.pre_valid_bev = None
            self._last_test_sequence_num = current_seq
        if 'valid_bev' not in item and 'valid_bev' in target:
            item['valid_bev'] = target['valid_bev']
        self._profile_model_once(item)

        start_time = self._start_test_timer(batch_idx)
        output = self(item)

        center_e = output['instance_center']
        offset_e = output['instance_offset']
        size_e = output['instance_size']
        rot_e = output['instance_rot']

        xy_e, xy_prev_e, scores_e, classes_e, sizes_e, rzs_e = decode.decoder_motion(
            basic._sigmoid(center_e), offset_e, size_e, rz_e=rot_e, K=self.max_detections
        )

        mem_xyz = torch.cat((xy_e, torch.zeros_like(xy_e[..., 0:1])), dim=2)
        ref_xy = self.vox_util.Mem2Ref(mem_xyz, self.Y, self.Z, self.X)[..., :2]

        mem_xyz_prev = torch.cat((xy_prev_e, torch.zeros_like(xy_e[..., 0:1])), dim=2)
        ref_xy_prev = self.vox_util.Mem2Ref(mem_xyz_prev, self.Y, self.Z, self.X)[..., :2]

        for frame, grid_gt, xy, score in zip(item['frame'], item['grid_gt'], ref_xy, scores_e):
            frame = int(frame.item())
            valid = score > self.conf_threshold
            self.moda_gt_list.extend([[frame, x.item(), y.item()] for x, y, _ in grid_gt[grid_gt.sum(1) != 0]])
            self.moda_pred_list.extend([[frame, x.item(), y.item()] for x, y in xy[valid]])

        for seq_num, frame, grid_gt, bev_det, bev_prev, score in (
                zip(item['sequence_num'], item['frame'], item['grid_gt'], ref_xy.cpu(), ref_xy_prev.cpu(),
                    scores_e.cpu())):
            seq = int(seq_num.item())
            if self._last_test_sequence_num is None or seq != self._last_test_sequence_num:
                self._reset_test_tracker()
                self._last_test_sequence_num = seq
            frame = int(frame.item())
            output_stracks = self.test_tracker.update(bev_det, bev_prev, score)
            self.mota_gt_list.extend([[seq, frame, i.item(), -1, -1, -1, -1, 1, x.item(), y.item(), -1]
                                      for x, y, i in grid_gt[grid_gt.sum(1) != 0]])
            self.mota_pred_list.extend([[seq, frame, s.track_id, -1, -1, -1, -1, s.score.item()]
                                        + s.xy.tolist() + [-1]
                                        for s in output_stracks])

        self._stop_test_timer(start_time, item['img'].shape[0])

    def test_step(self, batch, batch_idx):
        if self.is_vehicle_task:
            return self.vehicle_test_step(batch, batch_idx)

        visual = False
        item, target = batch
        item['valid_bev'] = self.pre_valid_bev
        self._profile_model_once(item)

        start_time = self._start_test_timer(batch_idx)
        output = self(item)

        ref_T_global = item['ref_T_global']
        global_T_ref = torch.inverse(ref_T_global)

        # output on bev plane
        center_e = output['instance_center']
        offset_e = output['instance_offset']
        size_e = output['instance_size']
        rot_e = output['instance_rot']
        id_e = output['instance_id_feat']

        if False:
            plot_heatmap(target['center_bev'][0].cpu().numpy())
            plot_heatmap(center_e[0].cpu().numpy())

        xy_e, scores_e, ids_e, sizes_e, _, center_e_nms = decode.decoder(
            basic._sigmoid(center_e), offset_e, size_e, id_e, rz_e=rot_e, K=self.max_detections
        )
        self.pre_valid_bev = center_e_nms > self.conf_threshold
        # moda & modp
        mem_xyz = torch.cat((xy_e, torch.zeros_like(scores_e)), dim=2)  # B,K,3 [x_mem, y_mem, 0]
        ref_xyz = self.vox_util.Mem2Ref(mem_xyz, self.Y, self.Z, self.X)
        for frame, grid_gt, xyz, score in zip(item['frame'], item['grid_gt'], ref_xyz, scores_e.squeeze(2)):
            frame = int(frame.item())
            valid = score > self.conf_threshold
            if visual:
                xy = xyz[valid][:, :2].cpu().numpy()
                img = np.zeros((self.bounds[3], self.bounds[1], 3), dtype=np.uint8)
                plt.scatter(xy[:, 0], xy[:, 1], c='r', s=5)
                plt.imshow(img)
                plt.axis('off')
                plt.show()

            self.moda_gt_list.extend([[frame, x.item(), y.item()] for x, y, _ in grid_gt[grid_gt.sum(1) != 0]])
            self.moda_pred_list.extend([[frame, x.cpu(), y.cpu()] for x, y, _ in xyz[valid]])

        # mota
        bev_det = torch.cat((ref_xyz[..., :2], torch.ones_like(ref_xyz[..., :2]), scores_e), dim=2).cpu()
        for frame, grid_gt, bev_det, bev_ids_e in zip(item['frame'], item['grid_gt'], bev_det, ids_e.cpu().numpy()):
            frame = int(frame.item())
            output_stracks = self.test_tracker.update(bev_det, bev_ids_e)
            self.mota_gt_list.extend([[frame, i.item(), -1, -1, -1, -1, 1, x.item(), y.item(), -1]
                                      for x, y, i in grid_gt[grid_gt.sum(1) != 0]])
            self.mota_pred_list.extend([[frame, s.track_id, -1, -1, -1, -1, s.score.item()] + s.tlwh.tolist()[:2] + [-1]
                                        for s in output_stracks])

        # 3D mAP
        global_xyz_pred = torch.matmul(global_T_ref[0, :3, :3], ref_xyz.transpose(1, 2)).transpose(1, 2)
        global_xyz_gt = torch.matmul(global_T_ref[0, :3, :3], item['grid_gt'].float().transpose(1, 2)).transpose(1, 2)
        global_xyz_gt[::, 2] = item['grid_gt'][::, 2]

        for grid_gt, frame, xyz_pred, score in zip(global_xyz_gt, item['frame'], global_xyz_pred, scores_e.squeeze(2)):
            frame = int(frame.item())
            self.mAP_results_pred[str(frame)] = []
            self.mAP_results_gt[str(frame)] = []
            for (x_pred, y_pred, _), scr in zip(xyz_pred, score):
                sample_result_pred = {'sample_token': str(frame), 'translation': [x_pred.item(), y_pred.item(), 90],
                                      'size': [50, 50, 180], 'rotation': [0, 0, 0, 0], 'velocity': [0, 0],
                                      'detection_name': 'pedestrian', 'detection_score': scr.item(),
                                      'attribute_name': ''}
                self.mAP_results_pred[str(frame)].append(sample_result_pred)
            for x_gt, y_gt, _ in grid_gt:
                if x_gt == 0 and y_gt == 0:
                    continue
                sample_result_gt = {'sample_token': str(frame), 'translation': [x_gt.item(), y_gt.item(), 90],
                                    'size': [50, 50, 180], 'rotation': [0, 0, 0, 0], 'velocity': [0, 0],
                                    'detection_name': 'pedestrian', 'detection_score': 1,
                                    'attribute_name': ''}
                self.mAP_results_gt[str(frame)].append(sample_result_gt)
        self._stop_test_timer(start_time, item['img'].shape[0])
    def on_test_epoch_end(self):
        fps = self.total_samples / self.total_time if self.total_time > 0 else 0
        latency_ms = 1000.0 / fps if fps > 0 else 0
        print(f"FPS: {fps:.2f}")
        print(f"Latency: {latency_ms:.2f} ms/sample")
        print(f"Params: {self.profiled_params / 1e6:.2f} M")
        self.log('efficiency/fps', fps)
        self.log('efficiency/latency_ms', latency_ms)
        self.log('efficiency/params_m', self.profiled_params / 1e6)
        self.log('efficiency/trainable_params_m', self.profiled_trainable_params / 1e6)
        if self.profiled_flops is not None:
            self.log('efficiency/flops_g', self.profiled_flops / 1e9)
        if torch.cuda.is_available():
            peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"Peak memory: {peak_memory_gb:.2f} GB")
            self.log('efficiency/peak_memory_gb', peak_memory_gb)

        log_dir = self.trainer.log_dir if self.trainer.log_dir is not None else '../data/cache'
        # moda & modp
        pred_path = osp.join(log_dir, 'moda_pred.txt')
        gt_path = osp.join(log_dir, 'moda_gt.txt')
        np.savetxt(pred_path, np.array(self.moda_pred_list), '%f')
        np.savetxt(gt_path, np.array(self.moda_gt_list), '%d')
        recall, precision, moda, modp = modMetricsCalculator(osp.abspath(pred_path), osp.abspath(gt_path))
        self.log(f'detect/recall', recall)
        self.log(f'detect/precision', precision)
        self.log(f'detect/moda', moda)
        self.log(f'detect/modp', modp)

        if self.is_vehicle_task:
            scale = 1 if self.X == 150 else 0.025
            pred_path = osp.join(log_dir, 'mota_pred.txt')
            gt_path = osp.join(log_dir, 'mota_gt.txt')
            np.savetxt(pred_path, np.array(self.mota_pred_list), '%f', delimiter=',')
            np.savetxt(gt_path, np.array(self.mota_gt_list), '%f', delimiter=',')
            summary = mot_metrics(osp.abspath(pred_path), osp.abspath(gt_path), scale)
            summary = summary.loc['OVERALL']
            for key, value in summary.to_dict().items():
                if value >= 1 and key[:3] != 'num':
                    value /= summary.to_dict()['num_unique_objects']
                value = value * 100 if value < 1 else value
                value = 100 - value if key == 'motp' else value
                self.log(f'track/{key}', value)
            return

        # mota
        pred_path = osp.join(log_dir, 'mota_pred.txt')
        gt_path = osp.join(log_dir, 'mota_gt.txt')
        np.savetxt(pred_path, np.array(self.mota_pred_list), '%f', delimiter=',')
        np.savetxt(gt_path, np.array(self.mota_gt_list), '%f', delimiter=',')
        summary = mot_metrics_pedestrian(osp.abspath(pred_path), osp.abspath(gt_path))
        for key, value in summary.iloc[0].to_dict().items():
            self.log(f'track/{key}', value)

        # 3D mAP
        meta = {'use_camera': True, 'use_lidar': False, 'use_radar': False, 'use_map': False, 'use_external': False}
        self.mAP_pred_dict['meta'] = meta
        self.mAP_pred_dict['results'] = self.mAP_results_pred
        self.mAP_gt_dict['meta'] = meta
        self.mAP_gt_dict['results'] = self.mAP_results_gt
        pred_path = osp.join(log_dir, 'mAP_pred.json')
        gt_path = osp.join(log_dir, 'mAP_gt.json')
        with open(pred_path, 'w') as json_file:
            json.dump(self.mAP_pred_dict, json_file, indent=4)
        with open(gt_path, 'w') as json_file:
            json.dump(self.mAP_gt_dict, json_file, indent=4)
        nusc_eval = NuscenesDetectionEvaluator(config=config_factory('detection_cvpr_2019'),
                                               result_path=pred_path,
                                               gt_path=gt_path,
                                               verbose=False)
        nusc_metrics, nusc_metric_data_list = nusc_eval.evaluate()
        self.log(f'detect/mAP_3D', nusc_metrics.serialize()['mean_dist_aps']['pedestrian'] * 100)

    def plot_data(self, target, output, batch_idx=0):
        center_e = output['instance_center']
        center_g = target['center_bev']

        # save plots to tensorboard in eval loop
        writer = self.logger.experiment
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
        center_g_plot = center_g[0]
        center_e_plot = center_e[0]
        if center_g_plot.ndim == 3:
            center_g_plot = center_g_plot.amax(0)
        if center_e_plot.ndim == 3:
            center_e_plot = center_e_plot.amax(0)
        ax1.imshow(center_g_plot.sigmoid().squeeze().cpu().numpy(), cmap='hot', interpolation='nearest')
        ax2.imshow(center_e_plot.sigmoid().squeeze().cpu().numpy(), cmap='hot', interpolation='nearest')
        ax1.set_title('center_g')
        ax2.set_title('center_e')
        plt.tight_layout()
        writer.add_figure(f'plot/{batch_idx}', fig, global_step=self.global_step)
        plt.close(fig)

    def configure_optimizers(self):
        self._apply_training_freeze()
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.learning_rate, total_steps=self.trainer.estimated_stepping_batches
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
        }


if __name__ == '__main__':
    from lightning.pytorch.cli import LightningCLI

    torch.set_float32_matmul_precision('medium')


    class MyLightningCLI(LightningCLI):
        def add_arguments_to_parser(self, parser):
            parser.link_arguments("model.resolution", "data.init_args.resolution")
            parser.link_arguments("model.bounds", "data.init_args.bounds")

        def after_instantiate_classes(self):
            super().after_instantiate_classes()
            log_dir_name_printer = LogDirNamePrinter()
            log_dir_name_printer._print_log_dir_name()
            self.trainer.callbacks.append(log_dir_name_printer)


    cli = MyLightningCLI(WorldTrackModel)
