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
        # 加载 image 路径与对应的 json 路径（不在此处解析 json 内容）
        if not os.path.isdir(root_dir):
            raise ValueError(f"root_dir not found: {root_dir}")
        for fname in sorted(os.listdir(root_dir)):
            low = fname.lower()
            if low.endswith(self.image_exts):
                stem = os.path.splitext(fname)[0]
                img_path = os.path.join(root_dir, fname)
                json_path = os.path.join(root_dir, stem + ".json")
                if os.path.exists(json_path):
                    self.samples.append((img_path, json_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        # 得到图片和对应 json 的地址
        img_path, json_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask_np = load_mask_from_json(json_path, image.size)

        # 处理 image 和 json 并返回
        if self.to_tensor:
            image = pil_to_tensor(image)
            mask = torch.from_numpy(mask_np.astype(np.int64))
            return img_path, image, mask
        else:
            return img_path, image, mask_np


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
                img_path = self._resolve_image_path(filename)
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
        return img_path, image, target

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
            dataset_mode: str = "seg",  # "both", "detect", "seg"
    ):

        super().__init__()

        # datasets that can provide (img_path, image, mask/target) via their __getitem__
        self.seg_data = SegmentationFromJsonDataset(seg_root_dir)
        self.detect_data = DetectionFromCSVDataset(detect_root_dir, detect_csv_path)
        # mode selection
        if dataset_mode not in ("both", "detect", "seg"):
            raise ValueError("dataset_mode must be one of 'both','detect','seg'")
        self.mode = dataset_mode
        # key 为 pt 文件的 basename，value 为加载的 特征图dict
        # 传入的为 pt文件夹
        self.seg_features = self._load_pt_collection(seg_pt)
        self.detect_features = self._load_pt_collection(detect_pt)
        # image processor 不能为none
        self.process = AutoImageProcessor.from_pretrained(processor_path)
        # build index lengths
        self._seg_len = len(self.seg_data)
        self._det_len = len(self.detect_data)

    def __len__(self):
        if self.mode == "both":
            return self._seg_len + self._det_len
        elif self.mode == "seg":
            return self._seg_len
        else:
            return self._det_len

    def _load_pt_collection(self, pt_path: str) -> Dict[str, Any]:

        mapping: Dict[str, Any] = {}
        files = sorted([os.path.join(pt_path, f) for f in os.listdir(pt_path) if f.lower().endswith(".pt")])
        for p in files:
            data =  torch.load(p, map_location="cpu", weights_only=True)
            key = os.path.splitext(os.path.basename(p))[0]
            mapping[key] = data
        return mapping

    def _find_feat_for_basename(self, mapping: Dict[str, Any], basename: str) -> dict:
        """
        Given a mapping of pt basename -> data, and an image basename (no ext),
        find matching pt entry whose key startswith the image basename.
        Return the loaded data dict or empty dict if not found.
        """
        # 首先精确匹配
        if basename in mapping:
            return mapping[basename] or {}
        # 否则前缀匹配
        for k, v in mapping.items():
            if k.startswith(basename):
                return v or {}
        return {}

    def open_pt(self, pt_path: str) -> Dict[str, Any]:
        return self._load_pt_collection(pt_path)

    def _normalize_feature_item(self, item: Any) -> Optional[torch.Tensor]:
        t = item
        print('特征图类型', type(t))
        print('特征图形状', t.shape)
        return t

    def __getitem__(self, index: int) -> dict:
        """
        Returns a dict containing:
          - image: processed image (or raw tensor)
          - task_type: 1 for segmentation, 2 for detection
          - featuresmap: list (per-backbone) of level lists or tensors (as saved); normalized to tensors where possible
          - cls_token: raw cls_token from .pt (if any)
          - mask / label / box: task-specific targets
        """
        # select which dataset/sample to use
        if self.mode == "both":
            if index < self._seg_len:
                is_seg = True
                local_idx = index
            else:
                is_seg = False
                local_idx = index - self._seg_len
        elif self.mode == "seg":
            is_seg = True
            local_idx = index
        else:
            is_seg = False
            local_idx = index

        if is_seg:
            # img_path, image, mask
            img_path, image, mask = self.seg_data[local_idx]
            task_type = 1
            mask_tensor = torch.from_numpy(mask.astype(np.int64)) if isinstance(mask, np.ndarray) else mask
            # 提取前缀名
            base = os.path.splitext(os.path.basename(img_path))[0]
            # 根据前缀名加载pt数据
            pt_data = self._find_feat_for_basename(self.seg_features, base)
        else:
            # detection sample
            img_path, image, target = self.detect_data[local_idx]
            # DetectionFromCSVDataset.__getitem__ returns (img_path,image,target)
            # target contains 'boxes' and 'labels'
            task_type = 2
            mask_tensor = None
            base = os.path.splitext(os.path.basename(img_path))[0]
            pt_data = self._find_feat_for_basename(self.detect_features, base)

        image = self.process(image, return_tensors="pt")
        # batch features image['pixel_vals']的形状为 [1, 3, 224, 224]
        print('处理后图像形状', image['pixel_values'].shape)
        # 需要check 的一点就是二者是否做了相同变化
        feature_maps_raw = []
        cls_token = None
        if isinstance(pt_data, dict):
            # If pt_data is the whole saved dict (e.g., each file contains one record), try to extract.
            if "features" in pt_data and isinstance(pt_data["features"], dict):
                fm = pt_data["features"].get("featuresmap", [])
                cls_token = pt_data["features"].get("cls_token", None)
                # fm is expected to be a list per-backbone, each is a list of level tensors
                feature_maps_raw = fm
            else:
                print(f"warn: pt_data for '{base}' missing 'features' dict")
        else:
            print(f"warn: pt_data for '{base}' is not a dict")
            return {}
        # feature_maps_raw = [] 一维数组 cls_token 一维数组
        # normalize features: each backbone -> list of level tensors
        feature_maps = []
        print('######################### 特征提取主干个数为########################：', len(feature_maps_raw))
        for backbone_item in feature_maps_raw:
            if backbone_item is None:
                raise ValueError(f"backbone_item is None for image '{base}'")
            # backbone_item 为每个主干的特征图列表
            levels = [self._normalize_feature_item(it) for it in backbone_item]
            feature_maps.append(levels)

        # prepare detection-specific targets
        if not is_seg:
            boxes_tensor = target.get("boxes", None)
            label = target.get("labels", None)
        else:
            boxes_tensor = None
            label = None
        
        # 处理 None 情况 保证dataloder正常加载
        if mask_tensor is None:
            Hp, Wp = int(image.shape[-2]), int(image.shape[-1])
            mask_tensor = torch.zeros((1, Hp, Wp), dtype=torch.int64)
        # else:
        #     mask_tensor = resize_mask_to_processor(mask_tensor, image)
        # replace optional None fields with zero tensors (not None)
        if cls_token is None or cls_token == []:
            cls_token = torch.zeros((1,), dtype=torch.float32)
        if label is None:
            label = torch.zeros((1,), dtype=torch.int64)
        if boxes_tensor is None:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)

        return {
            "image": image['pixel_values'].squeeze(0),
            "task_type": task_type,
            # 双层列表
            "featuresmap": feature_maps,
            "cls_token": cls_token,
            "mask": mask_tensor,
            "label": label,
            "box": boxes_tensor,
        }


def resize_mask_to_processor(mask_np: np.ndarray, proc_output: Dict[str, Any]) -> torch.Tensor:
    """
    Resize a single-channel mask (H_orig, W_orig) to match processor output pixel_values size
    and return a tensor shaped (1, H_proc, W_proc).

    Usage:
      processed = self.process(image, return_tensors="pt")
      mask_tensor = resize_mask_to_processor(mask_np, processed)  # -> (1, H, W)
    """
    pv = proc_output.get("pixel_values", None)
    # get spatial size from tensor/array-like
    Hp, Wp = int(pv.shape[-2]), int(pv.shape[-1])
    if isinstance(mask_np, torch.Tensor):
        mask_arr = mask_np.cpu().numpy()
    else:
        mask_arr = mask_np
    mask_img = Image.fromarray(mask_arr.astype(np.uint8))
    mask_resized = mask_img.resize((Wp, Hp), resample=Image.NEAREST)
    mask_tensor = torch.from_numpy(np.array(mask_resized).astype(np.int64))
    if mask_tensor.ndim == 2:
        mask_tensor = mask_tensor.unsqueeze(0)  # (1, H, W)
    return mask_tensor
