import os
import sys
import torch
import torch.nn as nn
import random

# ensure project root on sys.path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from exp1.models.head import EfficientDecoupledHead
from exp1.models.loss import MultiTaskLoss

def make_fpn_inputs(batch_size=2):
    p2 = torch.randn(batch_size, 128, 80, 80)
    p3 = torch.randn(batch_size, 256, 40, 40)
    p4 = torch.randn(batch_size, 512, 20, 20)
    p5 = torch.randn(batch_size, 1024, 10, 10)
    return [p2, p3, p4, p5]

def synthesize_gt_per_image(num_gts, img_h, img_w, seg_H, seg_W, num_classes):
    # boxes in pixel coords: (x1,y1,x2,y2)
    x1 = torch.rand(num_gts) * (img_w * 0.6)
    y1 = torch.rand(num_gts) * (img_h * 0.6)
    x2 = x1 + torch.rand(num_gts) * (img_w * 0.3) + 5.0
    y2 = y1 + torch.rand(num_gts) * (img_h * 0.3) + 5.0
    x2 = x2.clamp(max=img_w - 1)
    y2 = y2.clamp(max=img_h - 1)
    boxes = torch.stack([x1, y1, x2, y2], dim=1)
    labels = torch.randint(0, num_classes, (num_gts,), dtype=torch.long)
    masks = (torch.rand(num_gts, seg_H, seg_W) > 0.5).float()
    return boxes, labels, masks

def main():
    torch.manual_seed(0)
    random.seed(0)

    batch_size = 2
    num_classes = 80
    num_anchors = 3
    reg_max = 16
    proto_channels = 32

    # build head expecting these in_channels
    in_channels_list = [128, 256, 512, 1024]
    head = EfficientDecoupledHead(in_channels_list, num_classes=num_classes,
                                  num_anchors=num_anchors, seg_channels=proto_channels,
                                  reg_max=reg_max)

    # synthesize FPN features and run head
    fpn_feats = make_fpn_inputs(batch_size=batch_size)
    cls_logits_list, reg_preds_list, seg_feature, mask_coeffs_list = head(fpn_feats)

    # generate anchors per level using head helper (pass image_size)
    # image_size chosen so that p2 (80x80) corresponds to stride 4 -> 320
    image_size = (80 * 4, 80 * 4)
    anchors = head.generate_anchors(fpn_feats, image_size=image_size)

    # construct gt data per-image
    num_gts = 5
    seg_H, seg_W = seg_feature.shape[2], seg_feature.shape[3]
    gt_boxes = []
    gt_labels = []
    gt_masks = []
    for _ in range(batch_size):
        b, l, m = synthesize_gt_per_image(num_gts, image_size[0], image_size[1], seg_H, seg_W, num_classes)
        gt_boxes.append(b)
        gt_labels.append(l)
        gt_masks.append(m)

    # instantiate loss
    loss_fn = MultiTaskLoss(num_classes=num_classes,
                            num_anchors=num_anchors,
                            reg_max=reg_max,
                            use_atss=True,
                            use_gradient_norm=True,
                            cls_loss='qfl',
                            reg_loss='mpdiou',
                            seg_loss='dice',
                            proto_channels=proto_channels)

    # Run without segmentation masks (gt_masks=None)
    out_no_seg = loss_fn(cls_logits_list, reg_preds_list, seg_feature, mask_coeffs_list,
                         anchors, gt_boxes, gt_labels, None)
    print("=== Without gt_masks ===")
    print("total_loss:", float(out_no_seg['total_loss'].detach().cpu().item()))
    print("cls_loss:", float(out_no_seg['cls_loss'].detach().cpu().item()))
    print("reg_loss:", float(out_no_seg['reg_loss'].detach().cpu().item()))
    print("assigned_ious shape:", out_no_seg['assigned_ious'].shape)
    print("assigned_gtinds shape:", out_no_seg['assigned_gtinds'].shape)

    # Run with segmentation masks
    out_with_seg = loss_fn(cls_logits_list, reg_preds_list, seg_feature, mask_coeffs_list,
                           anchors, gt_boxes, gt_labels, gt_masks)
    print("\n=== With gt_masks ===")
    print("total_loss:", float(out_with_seg['total_loss'].detach().cpu().item()))
    print("cls_loss:", float(out_with_seg['cls_loss'].detach().cpu().item()))
    print("reg_loss:", float(out_with_seg['reg_loss'].detach().cpu().item()))
    print("seg_loss:", float(out_with_seg['seg_loss'].detach().cpu().item()))

if __name__ == "__main__":
    main()