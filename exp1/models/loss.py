import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Dict, Optional

# ---------------------------
# ATSS 标签分配器
# ---------------------------
class ATSSAssigner(nn.Module):
    """
    ATSS (Adaptive Training Sample Selection) 标签分配器
    为每个gt box动态选择正负样本，替代固定的IoU阈值。
    注意：pred_scores 参数可以传入 per-level per-anchor scores（已在 MultiTaskLoss 中预处理为每层扁平化向量）。
    返回：assigned_labels, assigned_bboxes, assigned_scores, assigned_gt_indices
    """
    def __init__(self, topk: int = 9, alpha: float = 0.25):
        super().__init__()
        self.topk = topk  # 为每个gt考虑的最相关anchor数量
        self.alpha = alpha  # 中心先验的缩放因子

    @torch.no_grad()
    def forward(self, anchors: List[torch.Tensor],
                pred_scores: Optional[List[torch.Tensor]],
                gt_boxes: torch.Tensor,
                gt_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            anchors: list of per-level anchors, each (H*W*A, 4)
            pred_scores: optional list of per-level flattened per-anchor scores (same ordering as anchors)
            gt_boxes: (M,4)
            gt_labels: (M,)
        Returns:
            assigned_labels: (N_anchors,)
            assigned_bboxes: (N_anchors,4)
            assigned_scores: (N_anchors,)
            assigned_gt_indices: (N_anchors,) (-1 for background)
        """
        # 保持向后兼容：pred_scores 可为 None（不使用）
        if gt_boxes is None or gt_boxes.numel() == 0 or gt_boxes.shape[0] == 0:
            device = anchors[0].device
            total_anchors = sum([a.shape[0] for a in anchors])
            return (torch.full((total_anchors,), -1, dtype=torch.long, device=device),
                    torch.zeros(total_anchors, 4, device=device),
                    torch.zeros(total_anchors, device=device),
                    torch.full((total_anchors,), -1, dtype=torch.long, device=device))

        # 合并 anchors
        all_anchors = torch.cat(anchors, dim=0)  # [N,4]
        num_anchors = all_anchors.shape[0]
        num_gts = gt_boxes.shape[0]

        # IoU [N,M]
        ious = self._calc_iou(all_anchors, gt_boxes)

        k = min(self.topk, ious.shape[0])
        topk_ious, topk_indices = torch.topk(ious, k, dim=0, sorted=False)  # [K, M]

        mean_ious = topk_ious.mean(dim=0)  # [M]
        std_ious = topk_ious.std(dim=0)    # [M]
        iou_thresholds = mean_ious + std_ious

        anchor_centers = self._get_center(all_anchors)
        gt_centers = self._get_center(gt_boxes)
        center_distances = torch.cdist(anchor_centers, gt_centers, p=2)
        _, topk_center_indices = torch.topk(center_distances, k, dim=0, largest=False)

        assigned_gt_indices = torch.full((num_anchors,), -1, dtype=torch.long, device=all_anchors.device)
        assigned_ious = torch.zeros(num_anchors, device=all_anchors.device)

        for gt_idx in range(num_gts):
            iou_candidates = topk_indices[:, gt_idx]
            center_candidates = topk_center_indices[:, gt_idx]
            candidates = torch.unique(torch.cat([iou_candidates, center_candidates]))
            candidate_ious = ious[candidates, gt_idx]
            valid_mask = candidate_ious >= iou_thresholds[gt_idx]
            anchor_centers_in_gt = self._is_center_in_bbox(anchor_centers[candidates], gt_boxes[gt_idx])
            valid_mask = valid_mask & anchor_centers_in_gt
            valid_candidates = candidates[valid_mask]
            if valid_candidates.numel() > 0:
                # 选择IoU最高
                best_idx_in_candidates = torch.argmax(ious[valid_candidates, gt_idx])
                best_anchor_idx = valid_candidates[best_idx_in_candidates]
                if assigned_gt_indices[best_anchor_idx] == -1:
                    assigned_gt_indices[best_anchor_idx] = gt_idx
                    assigned_ious[best_anchor_idx] = ious[best_anchor_idx, gt_idx]

        assigned_labels = torch.full((num_anchors,), -1, dtype=torch.long, device=all_anchors.device)
        assigned_bboxes = torch.zeros(num_anchors, 4, device=all_anchors.device)
        pos_mask = assigned_gt_indices != -1
        if pos_mask.any():
            assigned_labels[pos_mask] = gt_labels[assigned_gt_indices[pos_mask]]
            assigned_bboxes[pos_mask] = gt_boxes[assigned_gt_indices[pos_mask]]

        return assigned_labels, assigned_bboxes, assigned_ious, assigned_gt_indices

    def _calc_iou(self, boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        eps = 1e-7
        area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
        area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

        lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
        rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

        wh = (rb - lt).clamp(min=0)
        inter = wh[:, :, 0] * wh[:, :, 1]

        union = area1[:, None] + area2 - inter
        iou = inter / (union + eps)
        return iou

    def _get_center(self, boxes: torch.Tensor) -> torch.Tensor:
        return torch.stack([(boxes[:, 0] + boxes[:, 2]) / 2,
                            (boxes[:, 1] + boxes[:, 3]) / 2], dim=1)

    def _is_center_in_bbox(self, centers: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        x_in = (centers[:, 0] >= bbox[0]) & (centers[:, 0] <= bbox[2])
        y_in = (centers[:, 1] >= bbox[1]) & (centers[:, 1] <= bbox[3])
        return x_in & y_in


# ---------------------------
# 梯度归一化 wrapper
# ---------------------------
class GradientNormWrapper(nn.Module):
    def __init__(self, model: Optional[nn.Module] = None, max_norm: float = 10.0, norm_type: float = 2.0):
        super().__init__()
        self.model = model
        self.max_norm = max_norm
        self.norm_type = norm_type
        # lazy-initialized per-task log-variance params for uncertainty weighting
        self.log_vars: Optional[nn.Parameter] = None
        self.task_keys: Optional[List[str]] = None

    def forward(self, loss):
        """
        支持两种输入：
        - 单个 scalar Tensor：直接返回（不做改动）
        - dict of losses：使用不确定性加权（Kendall 等）自动学习每个任务的权重，
          公式：L_total = sum_i (L_i * exp(-s_i) + s_i)，s_i 为学习的 log variance

        注意：
        - 调用此 wrapper 会在第一次遇到 dict 时创建 self.log_vars 参数并注册到模块中，
          因此请确保将 wrapper 的参数加入优化器（例如通过 model.parameters() 或显式加入）。
        - 若某个 loss 值不是 Tensor（例如 float），会被转换为与第一个 tensor 相同 device 的 Tensor。
        """
        # 单一 tensor 不处理
        if torch.is_tensor(loss):
            return loss

        # 若是可迭代但非 dict（list/tuple），尝试转换为 dict with numbered keys
        if isinstance(loss, (list, tuple)):
            loss = {str(i): v for i, v in enumerate(loss)}

        if not isinstance(loss, dict):
            # 无法识别的类型，直接返回原始对象（保持兼容）
            return loss

        keys = list(loss.keys())
        vals = [loss[k] for k in keys]

        # ensure tensors and device
        device = None
        for v in vals:
            if torch.is_tensor(v):
                device = v.device
                break
        if device is None:
            device = torch.device('cpu')

        tensor_vals = []
        for v in vals:
            if torch.is_tensor(v):
                tensor_vals.append(v)
            else:
                tensor_vals.append(torch.tensor(v, device=device, dtype=torch.float32))

        # lazy init learnable log_vars
        if self.log_vars is None or self.task_keys != keys:
            num_tasks = len(tensor_vals)
            # initialize log_vars to zeros
            self.log_vars = nn.Parameter(torch.zeros(num_tasks, device=device, dtype=torch.float32))
            # register parameter (assignment already registers in nn.Module)
            # record keys order
            self.task_keys = keys

        # compute uncertainty-weighted sum: L_i * exp(-s_i) + s_i
        # s = log_var
        s = self.log_vars
        exp_neg_s = torch.exp(-s)
        total = 0.0
        for i, v in enumerate(tensor_vals):
            total = total + (v * exp_neg_s[i] + s[i])

        return total


class MultiTaskLoss(nn.Module):
    """
    综合多任务损失函数，同时处理目标检测（分类+回归）和实例分割任务。
    """
    def __init__(self, num_classes, num_anchors=3, reg_max=16,
                 use_atss=True, use_gradient_norm=True,
                 cls_loss='qfl', reg_loss='mpdiou', seg_loss='dice', proto_channels=32):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.reg_max = reg_max
        self.use_atss = use_atss
        self.use_gradient_norm = use_gradient_norm
        self.reg_loss_type = reg_loss
        self.cls_loss_type = cls_loss
        self.proto_channels = proto_channels  # D for prototypes / mask coeffs

        if use_atss:
            self.atss_assigner = ATSSAssigner(topk=9, alpha=0.25)

        self.cls_loss_fn = self._get_cls_loss_fn(cls_loss)
        self.reg_loss_fn = self._get_reg_loss_fn(reg_loss)
        self.seg_loss_fn = self._get_seg_loss_fn(seg_loss)

        if use_gradient_norm:
            self.gradient_norm = GradientNormWrapper(max_norm=10.0)

    def _get_cls_loss_fn(self, loss_type):
        if loss_type == 'qfl':
            return self.quality_focal_loss
        elif loss_type == 'varifocal':
            return self.varifocal_loss
        elif loss_type == 'focal':
            return self.focal_loss
        else:
            return self.quality_focal_loss

    def _get_reg_loss_fn(self, loss_type):
        if loss_type == 'mpdiou':
            return self.mpdiou_loss
        elif loss_type == 'dfl':
            return self.distribution_focal_loss
        elif loss_type == 'giou':
            return self.giou_loss
        else:
            return self.mpdiou_loss

    def _get_seg_loss_fn(self, loss_type):
        if loss_type == 'dice':
            return self.dice_loss
        elif loss_type == 'bce':
            return self.bce_loss
        else:
            return self.dice_loss

    def forward(self, cls_logits_list, reg_preds_list, seg_feature, mask_coeffs_list,
                anchors, gt_boxes, gt_labels, gt_masks):
        """
        Args:
            cls_logits_list: list L of tensors (N, A*C, H, W)
            reg_preds_list: list L of tensors (N, 4*A*(K), H, W)
            seg_feature: (N, D, Hp, Wp) prototypes
            mask_coeffs_list: list L of tensors (N, A*D, H, W)
            anchors: list L of (H*W*A, 4)
            gt_boxes/labels: list per-image or tensor when N==1
            gt_masks: list per-image (num_gts, H, W) or tensor for single-image
        """
        flat_cls_preds = self._flatten_cls_preds(cls_logits_list)  # (N, M, C)
        flat_reg_preds = self._flatten_reg_preds(reg_preds_list)    # (N, M, 4, K)
        flat_anchors = torch.cat(anchors, dim=0)  # (M,4)
        N = flat_cls_preds.shape[0]

        # convert per-level logits -> per-level flattened per-anchor scores for ATSS
        if self.use_atss:
            if isinstance(gt_boxes, list):
                assigned_labels_list = []
                assigned_bboxes_list = []
                assigned_ious_list = []
                assigned_gtinds_list = []
                for i in range(N):
                    per_img_scores = []
                    for lvl_logits in cls_logits_list:
                        # lvl_logits: (N, A*C, H, W)
                        lvl = lvl_logits[i]  # (A*C, H, W)
                        H, W = lvl.shape[1], lvl.shape[2]
                        Cdim = lvl.shape[0]
                        if Cdim == self.num_anchors * self.num_classes:
                            x = lvl.view(self.num_anchors, self.num_classes, H, W)  # (A,C,H,W)
                            per_anchor_scores = torch.sigmoid(x).max(dim=1)[0]  # (A,H,W)
                            per_img_scores.append(per_anchor_scores.view(-1))
                        else:
                            # fallback: take channel-wise max per spatial location -> shape (H,W), expand by anchors-per-pos if ambiguity
                            per_pos = torch.sigmoid(lvl).max(dim=0)[0]  # (H,W)
                            # assume anchors per position = anchors[level].shape[0] // (H*W)
                            num_anchors_lvl = anchors[0].shape[0] // (H * W) if (H*W) > 0 else 1
                            per_pos_rep = per_pos.unsqueeze(0).repeat(num_anchors_lvl, 1, 1)  # (A,H,W)
                            per_img_scores.append(per_pos_rep.view(-1))
                    al, ab, ai, ag = self.atss_assigner(anchors, per_img_scores, gt_boxes[i], gt_labels[i])
                    assigned_labels_list.append(al)
                    assigned_bboxes_list.append(ab)
                    assigned_ious_list.append(ai)
                    assigned_gtinds_list.append(ag)
                assigned_labels = torch.stack(assigned_labels_list, dim=0)
                assigned_bboxes = torch.stack(assigned_bboxes_list, dim=0)
                assigned_ious = torch.stack(assigned_ious_list, dim=0)
                assigned_gtinds = torch.stack(assigned_gtinds_list, dim=0)
            else:
                if N != 1:
                    raise ValueError("gt_boxes must be a list of per-image boxes when batch_size>1")
                per_img_scores = []
                for lvl_logits in cls_logits_list:
                    lvl = lvl_logits[0]
                    H, W = lvl.shape[1], lvl.shape[2]
                    Cdim = lvl.shape[0]
                    if Cdim == self.num_anchors * self.num_classes:
                        x = lvl.view(self.num_anchors, self.num_classes, H, W)
                        per_anchor_scores = torch.sigmoid(x).max(dim=1)[0]
                        per_img_scores.append(per_anchor_scores.view(-1))
                    else:
                        per_pos = torch.sigmoid(lvl).max(dim=0)[0]
                        num_anchors_lvl = anchors[0].shape[0] // (H * W) if (H*W) > 0 else 1
                        per_pos_rep = per_pos.unsqueeze(0).repeat(num_anchors_lvl, 1, 1)
                        per_img_scores.append(per_pos_rep.view(-1))
                al, ab, ai, ag = self.atss_assigner(anchors, per_img_scores, gt_boxes, gt_labels)
                assigned_labels = al.unsqueeze(0)
                assigned_bboxes = ab.unsqueeze(0)
                assigned_ious = ai.unsqueeze(0)
                assigned_gtinds = ag.unsqueeze(0)
        else:
            al, ab, ai, ag = self._simple_assigner(anchors, gt_boxes, gt_labels)
            if N == 1:
                assigned_labels = al.unsqueeze(0)
                assigned_bboxes = ab.unsqueeze(0)
                assigned_ious = ai.unsqueeze(0)
                assigned_gtinds = ag.unsqueeze(0)
            else:
                assigned_labels = al.unsqueeze(0).expand(N, -1)
                assigned_bboxes = ab.unsqueeze(0).expand(N, -1, -1)
                assigned_ious = ai.unsqueeze(0).expand(N, -1)
                assigned_gtinds = ag.unsqueeze(0).expand(N, -1)

        detection_losses = self._compute_detection_loss(
            flat_cls_preds, flat_reg_preds,
            assigned_labels, assigned_bboxes, assigned_ious,
            flat_anchors)

        segmentation_loss = self._compute_segmentation_loss(
            seg_feature, mask_coeffs_list, gt_masks, gt_boxes,
            assigned_labels, assigned_gtinds)

        total_loss = (detection_losses['cls_loss'] +
                      detection_losses['reg_loss'] +
                      segmentation_loss)

        if self.use_gradient_norm:
            total_loss = self.gradient_norm(total_loss)

        return {
            'total_loss': total_loss,
            'cls_loss': detection_losses['cls_loss'],
            'reg_loss': detection_losses['reg_loss'],
            'seg_loss': segmentation_loss,
            'assigned_ious': assigned_ious,
            'assigned_gtinds': assigned_gtinds
        }

    def _flatten_cls_preds(self, cls_logits_list):
        flat_list = []
        for logits in cls_logits_list:
            N, AC, H, W = logits.shape
            x = logits.view(N, self.num_anchors, self.num_classes, H, W)
            x = x.permute(0, 3, 4, 1, 2).contiguous()
            x = x.view(N, -1, self.num_classes)
            flat_list.append(x)
        return torch.cat(flat_list, dim=1)

    def _flatten_reg_preds(self, reg_preds_list):
        flat_list = []
        K = self.reg_max + 1
        for reg in reg_preds_list:
            N, AK4, H, W = reg.shape
            x = reg.view(N, 4, self.num_anchors, K, H, W)
            x = x.permute(0, 4, 5, 2, 1, 3).contiguous()
            x = x.view(N, -1, 4, K)
            flat_list.append(x)
        return torch.cat(flat_list, dim=1)

    def _simple_assigner(self, anchors, gt_boxes, gt_labels, iou_thr=0.5):
        """简单 IoU 分配器：返回 labels, bboxes, scores, gt_indices（1D per-pyramid）"""
        all_anchors = torch.cat(anchors, dim=0)
        device = all_anchors.device
        total = all_anchors.shape[0]
        if isinstance(gt_boxes, list):
            gt_boxes_local = gt_boxes[0] if len(gt_boxes) > 0 else torch.empty((0, 4), device=device)
            gt_labels_local = gt_labels[0] if isinstance(gt_labels, list) else gt_labels
        else:
            gt_boxes_local = gt_boxes
            gt_labels_local = gt_labels
        if gt_boxes_local is None or gt_boxes_local.numel() == 0:
            return (torch.full((total,), -1, dtype=torch.long, device=device),
                    torch.zeros((total, 4), device=device),
                    torch.zeros((total,), device=device),
                    torch.full((total,), -1, dtype=torch.long, device=device))
        ious = self.atss_assigner._calc_iou(all_anchors, gt_boxes_local)
        max_ious, argmax = ious.max(dim=1)
        assigned_labels = torch.full((total,), -1, dtype=torch.long, device=device)
        assigned_bboxes = torch.zeros((total, 4), device=device)
        assigned_scores = torch.zeros((total,), device=device)
        assigned_gt_inds = torch.full((total,), -1, dtype=torch.long, device=device)
        pos = max_ious >= iou_thr
        if pos.any():
            assigned_labels[pos] = gt_labels_local[argmax[pos]]
            assigned_bboxes[pos] = gt_boxes_local[argmax[pos]]
            assigned_scores[pos] = max_ious[pos]
            assigned_gt_inds[pos] = argmax[pos]
        return assigned_labels, assigned_bboxes, assigned_scores, assigned_gt_inds

    def _compute_detection_loss(self, cls_preds, reg_preds, labels, bboxes, ious, flat_anchors):
        N, M, C = cls_preds.shape
        if labels.ndim == 1:
            labels = labels.unsqueeze(0).expand(N, -1)
            bboxes = bboxes.unsqueeze(0).expand(N, -1, -1)
            ious = ious.unsqueeze(0).expand(N, -1)

        pos_mask = labels != -1  # (N, M)
        num_pos = max(pos_mask.sum().item(), 1)

        cls_target = torch.zeros_like(cls_preds)
        # 将质量分数只放在对应类别通道
        pos_idx = pos_mask.nonzero(as_tuple=False)
        if pos_idx.numel() > 0:
            batch_idx = pos_idx[:, 0]
            anc_idx = pos_idx[:, 1]
            gt_label_vals = labels[pos_mask]
            cls_target[batch_idx, anc_idx, gt_label_vals] = ious[pos_mask]

        cls_loss = self.cls_loss_fn(cls_preds, cls_target, reduction='sum') / num_pos

        if pos_mask.any():
            reg_pred_pos = reg_preds[pos_mask]  # (P,4,K)
            reg_target_pos = bboxes[pos_mask]   # (P,4)
            anchors_exp = flat_anchors.unsqueeze(0).expand(N, -1, -1)
            anchors_pos = anchors_exp[pos_mask]  # (P,4)

            anchor_centers = self._get_anchor_centers(anchors_pos)
            reg_target_offset = self._bbox2offset(reg_target_pos, anchor_centers)

            if self.reg_loss_type == 'dfl':
                dfl_loss = self.distribution_focal_loss(reg_pred_pos, reg_target_offset, self.reg_max)
            else:
                dfl_loss = torch.tensor(0.0, device=cls_preds.device)

            pred_boxes = self._decode_bbox(reg_pred_pos, anchors_pos)
            mpdiou_loss = self.mpdiou_loss(pred_boxes, reg_target_pos)

            reg_loss = dfl_loss + mpdiou_loss
        else:
            reg_loss = torch.tensor(0.0, device=cls_preds.device)

        return {'cls_loss': cls_loss, 'reg_loss': reg_loss}

    def _compute_segmentation_loss(self, seg_feature, mask_coeffs_list, gt_masks, gt_boxes,
                                   assigned_labels, assigned_gtinds):
        """实现 proto + coeffs 合成预测掩码（YOLACT 风格），仅对正样本按 instance 计算分割损失"""
        if gt_masks is None:
            return torch.tensor(0.0, device=seg_feature.device)

        N, D, Hp, Wp = seg_feature.shape
        assert D == self.proto_channels, f"proto_channels mismatch: got {D}, expected {self.proto_channels}"

        coeffs_list = []
        for lvl in mask_coeffs_list:
            n, C, H, W = lvl.shape
            assert n == N
            # 期望 C == A*D
            if C != self.num_anchors * D:
                # 尝试按 A 或 D 推断，但若不匹配，抛出错误以便排查
                raise ValueError(f"mask_coeffs channel mismatch: expected A*D ({self.num_anchors}*{D}) got {C}")
            x = lvl.view(N, self.num_anchors, D, H, W)
            x = x.permute(0, 3, 4, 1, 2).contiguous()  # (N,H,W,A,D)
            x = x.view(N, -1, D)  # (N, H*W*A, D)
            coeffs_list.append(x)
        mask_coeffs_all = torch.cat(coeffs_list, dim=1)  # (N, M, D)
        M = mask_coeffs_all.shape[1]

        total_pos = 0
        seg_losses = []

        for i in range(N):
            pos_mask = assigned_labels[i] != -1
            if not pos_mask.any():
                continue
            pos_idx = pos_mask.nonzero(as_tuple=False).squeeze(1)
            coeffs_pos = mask_coeffs_all[i, pos_idx, :]  # (P, D)

            proto_flat = seg_feature[i].view(D, -1)  # (D, Hp*Wp)
            pred_masks_flat = torch.matmul(coeffs_pos, proto_flat)  # (P, Hp*Wp)
            pred_masks = pred_masks_flat.view(-1, Hp, Wp)  # (P,Hp,Wp)

            # gather target masks
            if isinstance(gt_masks, list):
                gt_masks_i = gt_masks[i]
                gt_inds_pos = assigned_gtinds[i, pos_idx]  # (P,)
                valid_mask = gt_inds_pos != -1
                if valid_mask.sum().item() == 0:
                    continue
                pred_masks_valid = pred_masks[valid_mask]
                gt_inds_valid = gt_inds_pos[valid_mask]
                target_list = []
                for gi in gt_inds_valid.tolist():
                    m = gt_masks_i[gi].unsqueeze(0).float()
                    m_resized = F.interpolate(m.unsqueeze(0), size=(Hp, Wp), mode='bilinear', align_corners=False).squeeze(0)
                    target_list.append(m_resized)
                target_masks = torch.cat(target_list, dim=0)
            else:
                # gt_masks tensor case: only supported when N==1
                if N != 1:
                    raise ValueError("gt_masks tensor provided but batch_size>1; expected per-image list")
                gt_inds_pos = assigned_gtinds[i, pos_idx]
                valid_mask = gt_inds_pos != -1
                if valid_mask.sum().item() == 0:
                    continue
                pred_masks_valid = pred_masks[valid_mask]
                gt_inds_valid = gt_inds_pos[valid_mask]
                target_list = []
                for gi in gt_inds_valid.tolist():
                    m = gt_masks[gi].unsqueeze(0).float()
                    m_resized = F.interpolate(m.unsqueeze(0), size=(Hp, Wp), mode='bilinear', align_corners=False).squeeze(0)
                    target_list.append(m_resized)
                target_masks = torch.cat(target_list, dim=0)

            if target_masks.numel() == 0:
                continue

            # 计算损失（seg_loss_fn 接受 logits/pred masks 和 target masks）
            if self.seg_loss_fn == self.dice_loss:
                loss_val = self.dice_loss(pred_masks_valid, target_masks)
            else:
                loss_val = self.seg_loss_fn(pred_masks_valid, target_masks)
            seg_losses.append(loss_val * pred_masks_valid.shape[0])
            total_pos += pred_masks_valid.shape[0]

        if total_pos == 0:
            return torch.tensor(0.0, device=seg_feature.device)
        seg_loss_total = sum(seg_losses) / float(total_pos)
        return seg_loss_total

    # --- 损失函数实现 ---
    def quality_focal_loss(self, pred, target, beta=2.0, reduction='mean'):
        scale = torch.abs(target - torch.sigmoid(pred)).pow(beta)
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none') * scale
        return loss.mean() if reduction == 'mean' else loss.sum()

    def varifocal_loss(self, pred, target, alpha=0.75, gamma=2.0, reduction='mean'):
        p = torch.sigmoid(pred)
        pos_mask = (target > 0).float()
        neg_weight = alpha * p.pow(gamma) * (1 - pos_mask)
        weight = pos_mask * target + neg_weight
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none') * weight
        return loss.mean() if reduction == 'mean' else loss.sum()

    def distribution_focal_loss(self, pred, target, reg_max, reduction='mean'):
        K = reg_max + 1
        target = target.clamp(0, reg_max)
        left = target.floor().long()
        right = (left + 1).clamp(max=reg_max)
        w_right = (target - left.float()).unsqueeze(-1)
        w_left = 1 - w_right

        logp = F.log_softmax(pred, dim=-1)
        lprob = logp.gather(-1, left.unsqueeze(-1)).squeeze(-1)
        rprob = logp.gather(-1, right.unsqueeze(-1)).squeeze(-1)

        loss = -(w_left.squeeze(-1) * lprob + w_right.squeeze(-1) * rprob)
        return loss.mean() if reduction == 'mean' else loss.sum()

    def focal_loss(self, pred, target, alpha=0.25, gamma=2.0, reduction='mean'):
        p = torch.sigmoid(pred)
        ce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p_t = p * target + (1 - p) * (1 - target)
        mod = (1 - p_t) ** gamma
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        loss = alpha_t * mod * ce
        return loss.mean() if reduction == 'mean' else loss.sum()

    def bce_loss(self, pred, target, reduction='mean'):
        return F.binary_cross_entropy_with_logits(pred, target, reduction=reduction)

    def giou_loss(self, pred_boxes, target_boxes, reduction='mean'):
        eps = 1e-7
        px1, py1, px2, py2 = pred_boxes.unbind(-1)
        gx1, gy1, gx2, gy2 = target_boxes.unbind(-1)
        ix1 = torch.max(px1, gx1); iy1 = torch.max(py1, gy1)
        ix2 = torch.min(px2, gx2); iy2 = torch.min(py2, gy2)
        iw = (ix2 - ix1).clamp(min=0); ih = (iy2 - iy1).clamp(min=0)
        inter = iw * ih
        ap = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
        ag = (gx2 - gx1).clamp(min=0) * (gy2 - gy1).clamp(min=0)
        union = ap + ag - inter + eps
        iou = inter / union
        cx1 = torch.min(px1, gx1); cy1 = torch.min(py1, gy1)
        cx2 = torch.max(px2, gx2); cy2 = torch.max(py2, gy2)
        cw = (cx2 - cx1).clamp(min=0); ch = (cy2 - cy1).clamp(min=0)
        c_area = cw * ch + eps
        giou = iou - (c_area - union) / c_area
        loss = 1 - giou
        return loss.mean() if reduction == 'mean' else loss.sum()

    def mpdiou_loss(self, pred_boxes, target_boxes, reduction='mean'):
        """MPDIoU Loss - 带数值稳定项"""
        eps = 1e-7
        pred_left_top = pred_boxes[..., :2]
        pred_right_bottom = pred_boxes[..., 2:4]
        target_left_top = target_boxes[..., :2]
        target_right_bottom = target_boxes[..., 2:4]

        enclose_left_top = torch.min(pred_left_top, target_left_top)
        enclose_right_bottom = torch.max(pred_right_bottom, target_right_bottom)

        inter_left_top = torch.max(pred_left_top, target_left_top)
        inter_right_bottom = torch.min(pred_right_bottom, target_right_bottom)
        inter_wh = (inter_right_bottom - inter_left_top).clamp(min=0)
        inter_area = inter_wh[..., 0] * inter_wh[..., 1]

        pred_wh = (pred_right_bottom - pred_left_top).clamp(min=0)
        target_wh = (target_right_bottom - target_left_top).clamp(min=0)
        pred_area = pred_wh[..., 0] * pred_wh[..., 1]
        target_area = target_wh[..., 0] * target_wh[..., 1]
        union_area = pred_area + target_area - inter_area + eps

        enclose_wh = (enclose_right_bottom - enclose_left_top).clamp(min=0)
        enclose_diagonal = enclose_wh[..., 0] ** 2 + enclose_wh[..., 1] ** 2 + eps

        d1 = (pred_left_top - target_left_top) ** 2
        d2 = (pred_right_bottom - target_right_bottom) ** 2
        min_point_distance = d1.sum(-1) + d2.sum(-1)

        mpdiou = (inter_area / union_area) - (min_point_distance / enclose_diagonal)
        loss = 1 - mpdiou
        return loss.mean() if reduction == 'mean' else loss.sum()

    def dice_loss(self, pred, target, eps=1e-6, reduction='mean'):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=[1, 2])
        union = pred.sum(dim=[1, 2]) + target.sum(dim=[1, 2])
        loss = 1 - (2 * intersection + eps) / (union + eps)
        return loss.mean() if reduction == 'mean' else loss.sum()

    # --- 辅助方法 ---
    def _get_anchor_centers(self, anchors):
        return torch.stack([
            (anchors[:, 0] + anchors[:, 2]) / 2,
            (anchors[:, 1] + anchors[:, 3]) / 2
        ], dim=1)

    def _bbox2offset(self, bboxes, anchor_centers):
        cx = anchor_centers[:, 0]; cy = anchor_centers[:, 1]
        l = cx - bboxes[:, 0]
        t = cy - bboxes[:, 1]
        r = bboxes[:, 2] - cx
        b = bboxes[:, 3] - cy
        return torch.stack([l, t, r, b], dim=-1)

    def _decode_bbox(self, reg_pred, anchors):
        prob = F.softmax(reg_pred, dim=-1)  # (P,4,K)
        proj = torch.arange(0, self.reg_max + 1, device=prob.device, dtype=prob.dtype)
        exp = (prob * proj.view(1, 1, -1)).sum(-1)  # (P,4)
        cx = (anchors[:, 0] + anchors[:, 2]) / 2
        cy = (anchors[:, 1] + anchors[:, 3]) / 2
        x1 = cx - exp[:, 0]; y1 = cy - exp[:, 1]
        x2 = cx + exp[:, 2]; y2 = cy + exp[:, 3]
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def _generate_masks(self, seg_feature, mask_coeffs_list):
        # 已在 _compute_segmentation_loss 中实现合并和生成逻辑
        return None


# --- 使用示例（仅做 shape 测试） ---
if __name__ == "__main__":
    num_classes = 80
    num_anchors = 3
    reg_max = 16

    loss_fn = MultiTaskLoss(
        num_classes=num_classes,
        num_anchors=num_anchors,
        reg_max=reg_max,
        use_atss=True,
        use_gradient_norm=True,
        cls_loss='qfl',
        reg_loss='mpdiou',
        seg_loss='dice',
        proto_channels=32
    )

    batch_size = 2
    cls_logits = [torch.randn(batch_size, num_anchors * num_classes, 80, 80) for _ in range(4)]
    reg_preds = [torch.randn(batch_size, 4 * num_anchors * (reg_max + 1), 80, 80) for _ in range(4)]
    seg_feature = torch.randn(batch_size, 32, 80, 80)
    mask_coeffs = [torch.randn(batch_size, num_anchors * 32, 80, 80) for _ in range(4)]

    anchors = [torch.randn(80 * 80 * num_anchors, 4) for _ in range(4)]
    gt_boxes = [torch.abs(torch.randn(5, 4)) for _ in range(batch_size)]
    gt_labels = [torch.randint(0, num_classes, (5,)) for _ in range(batch_size)]
    gt_masks = None  # avoid seg branch in example

    losses = loss_fn(cls_logits, reg_preds, seg_feature, mask_coeffs,
                     anchors, gt_boxes, gt_labels, gt_masks)

    out = {}
    for k, v in losses.items():
        if torch.is_tensor(v) and v.numel() == 1:
            out[k] = v.item()
        else:
            out[k] = v.shape if torch.is_tensor(v) else v
    print("Losses:", out)