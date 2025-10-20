import torch
import os
from torch.utils.data import DataLoader
import numpy as np
from dataProcess import CombinedSegDetDataset
from backbone import backbone
from typing import List, Optional


class OneStageTrain:

    def __init__(
        self,
        backbone,
        detect_data_path: str,
        processor_path: str,
        det_csv: str,
        seg_data_path: str,
        feature_save_path_det: Optional[str] = None,
        feature_save_path_seg: Optional[str] = None,
    ):
        self.feature_save_path_det = feature_save_path_det or detect_data_path
        self.feature_save_path_seg = feature_save_path_seg or seg_data_path
        self.dataset = None
        self.backbones = backbone
        self.detect_data_path = detect_data_path
        self.seg_data_path = seg_data_path
        self.processor_path = processor_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 把 backbone module 移动到 device
        self.backbones.to(self.device)
        print("Using device:", self.device)
        self.detect_dataset = None
        self.seg_dataset = None
        self.is_save_embedding = True
        self.det_csv = det_csv

        # ensure save dirs exist
        os.makedirs(self.feature_save_path_det, exist_ok=True)
        os.makedirs(self.feature_save_path_seg, exist_ok=True)

    def one_stage_solve(self) -> List[List[dict]]:
        print("Start 加载数据集")
        self.dataset = CombinedSegDetDataset(
            seg_root=self.seg_data_path,
            det_root=self.detect_data_path,
            det_csv=self.det_csv,
            config_path=self.processor_path,
            processor_path=self.processor_path,
            device="cuda",
        )
        dataloader = DataLoader(
            self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            pin_memory=False,
            drop_last=False,
        )
        print("开始推理")
        self.backbones.eval()

        results_all = []

        for batch_idx, batch_data in enumerate(dataloader):
            # 优先使用 processor 的输出（dict），否则使用 dataset 返回的 image tensor
            processed = batch_data.get("processed_inputs", None)
            inputs = processed

            # squeeze internal batch dim if present
            for k, v in list(inputs.items()):
                if isinstance(v, torch.Tensor):
                    if v.ndim == 5 and v.shape[1] == 1:
                        inputs[k] = v.squeeze(1)
                    elif v.ndim == 4:
                        inputs[k] = v

            image_names = batch_data.get("image_path")
            task_type = batch_data.get("task_type")
            # ensure lists (batch_size == 1 is expected)
            # build per-batch result list
            batch_feature_list = []

            with torch.no_grad():
                features_list = self.backbones(inputs)  # list per backbone

                # for each sample in batch (batch_size==1 expected)
                for i_img, image_name in enumerate(image_names):
                    # gather per-backbone featuremaps and cls tokens for this image
                    per_backbone_maps: List[torch.Tensor] = []
                    per_backbone_cls: List[Optional[torch.Tensor]] = []

                    for backbone_idx, features_dict in enumerate(features_list):
                        # features_dict expected to contain key 'features' with list of feat_map_dicts
                        if "features" in features_dict and len(features_dict["features"]) > 0:
                            # 保存该 backbone 的所有 level 特征为列表（每个 level 为 (C,H,W)）
                            per_level_maps = []
                            for feat_map_dict in features_dict["features"]:
                                fmap = feat_map_dict["feat_map"][i_img].detach().cpu().clone()
                                # ensure shape saved as (C,H,W) (remove batch dim if present)
                                if fmap.ndim == 4 and fmap.shape[0] == 1:
                                    fmap = fmap.squeeze(0)
                                # 若仍为 4D（意外），取第一个 batch
                                if fmap.ndim == 4:
                                    fmap = fmap[0]
                                per_level_maps.append(fmap)
                            # 每个 backbone 存为一个 level 列表
                            per_backbone_maps.append(per_level_maps)
                        else:
                            # if no 'features' key, raise so caller sees error (no silent handling)
                            raise AssertionError(f"backbone {backbone_idx} returned no 'features' for batch {batch_idx}")

                        cls_token = features_dict.get("cls_token", None)
                        if cls_token is not None:
                            ct = cls_token[i_img].detach().cpu().clone() if isinstance(cls_token, torch.Tensor) else cls_token
                            per_backbone_cls.append(ct)
                        else:
                            per_backbone_cls.append(None)

                    # determine save dir by task_type for this image
                    t = task_type[i_img]
                    t_int = int(t) if isinstance(t, (int, torch.Tensor)) else int(t)
                    save_dir = self.feature_save_path_seg if t_int == 0 else self.feature_save_path_det

                    # build save structure per user specification:
                    # { "names": <image_name>, "features": {"featuresmap": [[per-backbone featuremap]], "cls_token": [per-backbone cls_token]} }
                    save_struct = {
                        "names": image_name,
                        "features": {
                            "featuresmap": per_backbone_maps,
                            "cls_token": per_backbone_cls,
                        },
                    }

                    # create filename same as image file name (without extension) + _task{t}.pt
                    base_name = os.path.splitext(os.path.basename(image_name))[0]
                    out_name = f"{base_name}_task{t_int}.pt"
                    out_path = os.path.join(save_dir, out_name)

                    torch.save(save_struct, out_path)

                    # append record to batch_feature_list to return
                    batch_feature_list.append(save_struct)

            results_all.append(batch_feature_list)

        return results_all

    def _save_features(self, features_dict, task_type, image_names, save_dir, backbone_idx, batch_idx):
        # 保留原方法签名但不使用；为了兼容旧调用仍存在
        raise NotImplementedError("_save_features is deprecated; use one_stage_solve() return value instead.")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    # 1. 定义模型配置和权重路径
    config_path = ["../weights/"]

    weight_path = ["../weights/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"]

    # 2. 初始化backbone列表（使用你提供的backbone加载逻辑）
    backbone_model = backbone(
        config_path=config_path,
        weight_path=weight_path,
        is_freeze_backbone=[True],  # 冻结第一个主干
        device=device,
    )
    # 3. 定义数据路径和特征保存路径
    detect_data_path = "../data/detect_data"  # 检测任务数据路径
    seg_data_path = "../data/seg_data"  # 分割任务数据路径
    processor_path = "../weights/"  # 图像处理器配置路径
    det_csv = "../data/detect_data/label.csv"  # 检测任务标注文件
    feature_save_paths = ["./saved_features/backbone_0"]  # 保留原变量（不再直接使用）

    # 4. 初始化并运行单阶段处理
    trainer = OneStageTrain(
        backbone=backbone_model,
        detect_data_path=detect_data_path,
        processor_path=processor_path,
        det_csv=det_csv,
        seg_data_path=seg_data_path,
        feature_save_path_det=detect_data_path,
        feature_save_path_seg=seg_data_path,
    )
    print("初始化完毕")
    # 5. 执行推理并保存特征
    trainer.one_stage_solve()
    print("特征提取和保存完成")
