import os
from typing import List, Dict, Any
from torch.utils.data import Dataset
import torch
import os
import json
import csv
from typing import Callable, List, Optional, Tuple, Dict, Any, Union
from PIL import Image, ImageDraw
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoImageProcessor, AutoConfig

class SegmentationFromJsonDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        image_exts: List[str] = (".jpg", ".png", ".jpeg"),
        transform: Optional[Callable] = None,
        to_tensor: bool = True,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.image_exts = tuple([e.lower() for e in image_exts])
        self.transform = transform
        self.to_tensor = to_tensor

        self.samples: List[Tuple[str, str]] = []
        # 加载 image 和 对应的 json
        for fname in sorted(os.listdir(root_dir)):
            low = fname.lower()
            if low.endswith(self.image_exts):
                stem = os.path.splitext(fname)[0]
                img_path = os.path.join(root_dir, fname)
                json_path = os.path.join(root_dir, stem + ".json")
                image = Image.open(img_path).convert("RGB")
                mask_np = load_mask_from_json(json_path, image.size)
                if os.path.exists(json_path):
                    self.samples.append((img_path, mask_np))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        # 得到图片和对应 json 的地址
        img_path, json_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask_np = load_mask_from_json(json_path, image.size)

        if self.transform is not None:
            image, mask_np = self.transform(image, mask_np)
        # 处理 image 和 json 并返回
        if self.to_tensor and self.transform is None:
            image = pil_to_tensor(image)
            mask = torch.from_numpy(mask_np.astype(np.int64))
            return img_path,image, mask
        else:
            return img_path,image, mask_np


def pil_to_tensor(img: Image.Image) -> torch.FloatTensor:
    # 将图片的np数组转为 tensor形式 并对像素进行缩放
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


def load_mask_from_json(json_path: str, image_size: Tuple[int, int]) -> np.ndarray:
    W_img, H_img = image_size
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 创建空白mask
    mask_img = Image.new("L", (W_img, H_img), 0)
    draw = ImageDraw.Draw(mask_img)

    # 绘制所有多边形
    for shape in data["shapes"]:
        points = shape["points"]
        flattened = [coord for point in points for coord in point]  # 展平坐标列表
        draw.polygon(flattened, outline=1, fill=1)

    return np.array(mask_img, dtype=np.int64)


class DetectionFromCSVDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        csv_path: str,
        image_exts: List[str] = (".jpg", ".png", ".jpeg"),
        transform: Optional[Callable] = None,
        to_tensor: bool = True,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.csv_path = csv_path
        self.image_exts = tuple(e.lower() for e in image_exts)
        self.transform = transform
        self.to_tensor = to_tensor
        # samples.append((img_path, label, boxes))
        self.samples = self._parse_csv_with_boxes()

    def _parse_csv_with_boxes(self) -> List[Tuple[str, int, Optional[str]]]:
        samples = []
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)
            first_row = rows[0]
            has_boxes_column = False
            start_idx = 1
            for i, row in enumerate(rows[start_idx:], start_idx):
                if len(row) < 2:
                    continue
                filename = row[0].strip()
                label = int(row[1])
                image = Image.open(img_path).convert("RGB")
                W, H = image.size
                boxes_str = None
                if boxes_str is not None:
                    boxes = self._parse_boxes_string(boxes_str, (W, H))
                    if boxes.numel() == 0:
                        boxes = torch.tensor([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=torch.float32)
                else:
                    boxes = torch.tensor([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=torch.float32)
                if has_boxes_column and len(row) > 2:
                    boxes_str = row[2].strip()
                # 从文件地址解析的 img_path
                img_path = self._resolve_image_path(filename)
                samples.append((img_path, label, boxes))
        if len(samples) == 0:
            raise ValueError("No valid samples found in CSV and root_dir")
        return samples

    def _resolve_image_path(self, filename: str) -> Optional[str]:
        img_path = os.path.join(self.root_dir, filename) if not os.path.isabs(filename) else filename
        if os.path.exists(img_path):
            return img_path
        else:
            print("warn该图片地址不存在")
            return None
        return None

    def _parse_boxes_string(self, boxes_str: str, image_size: Tuple[int, int]) -> torch.Tensor:
        try:
            # 尝试从 csv 中获取box
            if "," in boxes_str:
                coords = [float(x.strip()) for x in boxes_str.split(",")]
            else:
                coords = [float(x) for x in boxes_str.split()]
            if len(coords) == 4:
                return torch.tensor([coords], dtype=torch.float32)
        except (ValueError, AttributeError):
            pass
        # 未获取到设置为全 0
        return torch.empty((0, 4), dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, boxes = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        labels = torch.tensor([label], dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        if self.transform is not None:
            image, target = self.transform(image, target)
        if self.to_tensor and self.transform is None:
            image = self._pil_to_tensor(image)
        return img_path,image, target

    def _pil_to_tensor(self, image: Image.Image) -> torch.Tensor:
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

    def get_sample_info(self, idx: int) -> dict:
        img_path, label, boxes_str = self.samples[idx]
        return {"image_path": img_path, "label": label, "boxes_string": boxes_str, "has_boxes": boxes_str is not None}


# save


class FeatureMapDataset(Dataset):
    def __init__(
        self,
        detect_root_dir,
        detect_csv_path,
        detect_pt,
        seg_root_dir,
        seg_pt,
        processor_path,
    ):
        # Segmentation 数据
        self.seg_data = SegmentationFromJsonDataset(seg_root_dir)
        self.seg_list = self.seg_data.samples

        # Detection 数据
        self.detect_data = DetectionFromCSVDataset(detect_root_dir, detect_csv_path)
        self.detect_list = self.detect_data.samples

        # 加载 feature map pt 文件
        self.seg_features = self.open_pt(seg_pt)
        self.detect_features = self.open_pt(detect_pt)
        self.process = AutoImageProcessor.from_pretrained(processor_path)

    def __len__(self):
        return len(self.seg_list) + len(self.detect_list)

    def open_pt(self, pt_path):
        """
        pt格式为图片名称 对应 特征图字典 {'featuresmap': [[四个featuremap]], 'cls_token': tensor}
        返回 dict {image_name: dict}
        """
        data = torch.load(pt_path)
        result = {}
        for name, feat in zip(data.get("names", []), data.get("features", [])):
            result[name] = feat
        return result

    def _normalize_feature_item(self, item: Any) -> Optional[torch.Tensor]:
        """
        规范化单项 feature：
        - Tensor: (C,H,W) 或 (1,C,H,W) -> (C,H,W)
        - dict: 必须包含 'tensor' 键 -> (C,H,W)
        - 不符合返回 None
        """
        if item is None:
            return None
        try:
            if isinstance(item, torch.Tensor):
                t = item
                if t.ndim == 4 and t.shape[0] == 1:
                    t = t.squeeze(0)
                if t.ndim != 3:
                    return None
                return t
            elif isinstance(item, dict) and "tensor" in item:
                t = item["tensor"]
                if t.ndim == 4 and t.shape[0] == 1:
                    t = t.squeeze(0)
                if t.ndim != 3:
                    return None
                return t
            else:
                return None
        except:
            return None

    def __getitem__(self, index: int) -> dict:
        # 内部顺序  loader 中 shullt
        if index < len(self.seg_list):
            # segmentation
            img_path,image, mask = self.seg_list[index]
            task_type = 1
            mask_tensor = torch.from_numpy(mask.astype(np.int64))
            if self.process and image is not None:
                image = self.process(image)
            # feature map
            feat_dict = self.seg_features.get(os.path.basename(img_path), {})  # note: img_path referenced in original
            feature_maps = [self._normalize_feature_item(f) for f in feat_dict.get("featuresmap", [])] if feat_dict else None
            cls_token = feat_dict.get("cls_token", None) if feat_dict else None
            return {
                "image": image,
                "task_type": task_type,
                "featuresmap": feature_maps,
                "cls_token": cls_token,
                "mask": mask_tensor,
                "label": None,
                "box": None,
            }
        else:
            # detection
            detect_idx = index - len(self.seg_list)
            img_path, image, label, boxes = self.detect_list[detect_idx]
            task_type = 1
            if self.process and image is not None:
                image = self.process(image)
            feat_dict = self.detect_features.get(os.path.basename(img_path), {})  # note: img_path referenced in original
            feature_maps = [self._normalize_feature_item(f) for f in feat_dict.get("featuresmap", [])] if feat_dict else None
            cls_token = feat_dict.get("cls_token", None) if feat_dict else None
            boxes_tensor = boxes if boxes is not None else None
            return {
                "image": image,
                "task_type": task_type,
                "featuresmap": feature_maps,
                "cls_token": cls_token,
                "mask": None,
                "label": label,
                "box": boxes_tensor,
            }

    def collate_fn(self, batch: list) -> dict:
        """
        Collate function to be used with DataLoader.
        Produces a dict with keys expected by the training loop: 'images' and 'masks'.

        - If dataset.process (AutoImageProcessor) was used, items' 'image' may be a dict
          containing 'pixel_values' (batch of tensors) or a single tensor. Handle both.
        - Masks may be None for detection samples; create a tensor of zeros for those.
        - Preserve other fields in lists (featuresmap, cls_token, label, box) for custom use.
        """
        images = []
        masks = []
        featuresmap = []
        cls_tokens = []
        labels = []
        boxes = []

        for item in batch:
            img = item.get("image")
            # AutoImageProcessor returns a BatchEncoding-like dict with 'pixel_values'
            if isinstance(img, dict) and "pixel_values" in img:
                # pixel_values may be a tensor or list; take first if batch element
                pv = img["pixel_values"]
                if isinstance(pv, list):
                    pv = pv[0]
                images.append(pv)
            else:
                images.append(img)

            m = item.get("mask")
            if m is None:
                # placeholder single-channel zero mask with no spatial dims info
                # try to infer from image if tensor shape present
                if isinstance(images[-1], torch.Tensor) and images[-1].ndim >= 2:
                    # if image is (C,H,W) or (1,C,H,W) etc.
                    t = images[-1]
                    # handle (C,H,W) or (B,C,H,W)
                    if t.ndim == 3:
                        H, W = t.shape[1], t.shape[2]
                    elif t.ndim == 4:
                        H, W = t.shape[-2], t.shape[-1]
                    else:
                        H, W = 1, 1
                else:
                    H, W = 1, 1
                masks.append(torch.zeros((1, H, W), dtype=torch.int64))
            else:
                # ensure mask is a tensor of shape (1,H,W)
                if isinstance(m, np.ndarray):
                    masks.append(torch.from_numpy(m.astype(np.int64)).unsqueeze(0))
                elif isinstance(m, torch.Tensor):
                    if m.ndim == 2:
                        masks.append(m.unsqueeze(0).to(torch.int64))
                    elif m.ndim == 3:
                        masks.append(m.to(torch.int64))
                    else:
                        masks.append(m.view(1, *m.shape[-2:]).to(torch.int64))
                else:
                    masks.append(torch.zeros((1, 1, 1), dtype=torch.int64))

            featuresmap.append(item.get("featuresmap"))
            cls_tokens.append(item.get("cls_token"))
            labels.append(item.get("label"))
            boxes.append(item.get("box"))

        # stack images: they may be tensors already (C,H,W) or processed dicts
        # try stacking directly; caller should set DataLoader.batch_size appropriately
        try:
            images_tensor = torch.stack(images, dim=0)
        except Exception:
            # fallback: convert list of pil tensors to float tensors then stack
            imgs = []
            for im in images:
                if isinstance(im, torch.Tensor):
                    imgs.append(im)
                elif isinstance(im, np.ndarray):
                    imgs.append(torch.from_numpy(im).float())
                else:
                    # unknown type -> try to convert via pil_to_tensor
                    imgs.append(pil_to_tensor(im))
            images_tensor = torch.stack(imgs, dim=0)

        masks_tensor = torch.stack(masks, dim=0)

        return {
            "images": images_tensor,
            "masks": masks_tensor,
            "featuresmap": featuresmap,
            "cls_token": cls_tokens,
            "labels": labels,
            "boxes": boxes,
        }