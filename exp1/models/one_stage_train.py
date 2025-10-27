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
            # 优先使用 processor 的输出（dict）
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
            flag = 0  # 用来 check 得到的特征图是否符合预期
            check_c_h_w = []

            with torch.no_grad():
                features_list = self.backbones(inputs)  # list per backbone
                # 返回所有主干的特征列表 {"features": features[:num_select], "cls_token": cls_token, "selected_idxs": sel_idxs_final}

                # 遍历 batch 内每张图片
                for i_img, image_name in enumerate(image_names):
                    # gather per-backbone featuremaps and cls tokens for this image
                    per_backbone_maps: List[Optional[List[torch.Tensor]]] = []
                    per_backbone_cls: List[Optional[torch.Tensor]] = []

                    for backbone_idx, features_dict in enumerate(features_list):
                        # features_dict expected to contain key 'features' with list of feat_map_dicts
                        if "features" in features_dict and len(features_dict["features"]) > 0:
                            feat_map_list = features_dict["features"]  # list of tensors or per-layer dicts
                            # 遍历该backbone 的每个特征 取出该batch 内单张图片对应的特征
                            per_layer_fmaps = []

                            # check
                            if flag == 0:
                                flag = 1
                                for layer in feat_map_list:
                                    # print(layer)
                                    _, c, h, w = layer.shape
                                    check_c_h_w.append((c, h, w))
                                    print(f"Backbone {backbone_idx} Layer shape: {layer.shape}")

                            for i in range(len(feat_map_list)):
                                layer_tensor = feat_map_list[i]
                                # layer_tensor 形状通常为 (B, C, H, W) 或 (B, N, C)
                                try:
                                    fmap = layer_tensor[i_img].detach().cpu().clone()
                                except Exception:
                                    # 若 layer_tensor 没有 batch 维度，直接使用其拷贝
                                    fmap = layer_tensor.detach().cpu().clone()

                                # 若仍然带有 batch dim = 1，去掉
                                if isinstance(fmap, torch.Tensor) and fmap.ndim == 4 and fmap.shape[0] == 1:
                                    fmap = fmap.squeeze(0)

                                per_layer_fmaps.append(fmap)

                            # 将该 backbone 的 per-layer fmap list 添加到 per_backbone_maps
                            per_backbone_maps.append(per_layer_fmaps)
                        else:
                            print("Warning: No features found for backbone", backbone_idx)
                            per_backbone_maps.append(None)

                        cls_token = features_dict.get("cls_token", None)
                        if cls_token is not None:
                            ct = cls_token[i_img].detach().cpu().clone() if isinstance(cls_token, torch.Tensor) else cls_token
                            per_backbone_cls.append(ct)
                        else:
                            print("Warning: No cls_token found for backbone", backbone_idx)
                            per_backbone_cls.append(None)

                    # determine save dir by task_type for this image
                    t = task_type[i_img]
                    t_int = int(t) if isinstance(t, (int, torch.Tensor)) else int(t)
                    save_dir = self.feature_save_path_seg if t_int == 1 else self.feature_save_path_det

                    # build save structure per user specification:
                    # { "names": <image_name>, "features": {"featuresmap": [[per-backbone featuremap]], "cls_token": [per-backbone cls_token]} }
                    save_struct = {
                        "names": image_name,
                        "features": {
                            "featuresmap": per_backbone_maps,
                            "cls_token": per_backbone_cls,
                        },
                    }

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
        feature_save_path_seg="./saved_features/seg",
    )
    print("初始化完毕")
    # 5. 执行推理并保存特征
    trainer.one_stage_solve()
    print("特征提取和保存完成")