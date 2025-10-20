#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import argparse
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  #

from fvcore.common.config import CfgNode
from configs.config import Config
import torch
from maskformer_train import MaskFormer
from dataset.dataset import ADE200kDataset, NuImagesDataset
from Segmentation import Segmentation
from exp1.models.utils import *

if torch.cuda.device_count() > 1:
    torch.distributed.init_process_group(backend='nccl')


def user_scattered_collate(batch):
    data = [item['images'] for item in batch]
    masks = [item['masks'] for item in batch]
    out = {'images': torch.cat(data, dim=0), 'masks': torch.cat(masks, dim=0)}
    return out


def get_args():
    # Use fixed configuration values instead of parsing command-line arguments.
    # Modify these values below if you want different defaults.
    args = type('Args', (), {})()
    args.config = 'configs/maskformer_nuimages.yaml'
    args.local_rank = 0
    args.ngpus = 1
    args.project_name = 'NuImages_swin_base_Seg'

    cfg_ake150 = Config.fromfile(args.config)

    cfg_base = CfgNode.load_yaml_with_base(args.config, allow_unsafe=True)
    cfg_base.update(cfg_ake150.__dict__.items())

    cfg = cfg_base
    for k, v in args.__dict__.items():
        cfg[k] = v

    cfg = Config(cfg)

    cfg.ngpus = torch.cuda.device_count()
    if torch.cuda.device_count() > 1:
        cfg.local_rank = torch.distributed.get_rank()
        torch.cuda.set_device(cfg.local_rank)
    return cfg


def train_my_dataset(detect_root_dir, detect_csv_path, detect_pt, seg_root_dir, seg_pt, processor_path):
    cfg = get_args()
    # 包括检测和分割的数据集，先加载完整数据集然后按 90/10 划分为训练/验证
    full_dataset = FeatureMapDataset(detect_root_dir, detect_csv_path, detect_pt, seg_root_dir, seg_pt, processor_path)
    total_len = len(full_dataset)
    val_len = int(total_len * 0.1)
    train_len = total_len - val_len
    if total_len == 0:
        raise ValueError("FeatureMapDataset is empty, check your data paths")
    # 固定随机种子以便可复现划分
    generator = torch.Generator()
    generator.manual_seed(42)
    dataset_train, dataset_eval = torch.utils.data.random_split(full_dataset, [train_len, val_len], generator=generator)

    # 分布式 sampler（如果使用多卡）
    if cfg.ngpus > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(dataset_train, rank=cfg.local_rank)
        eval_sampler = torch.utils.data.distributed.DistributedSampler(dataset_eval, rank=cfg.local_rank)
    else:
        train_sampler = None
        eval_sampler = None
    # sampler 设置后 shuffle 设为 False 其用于分布式训练将数据集按进程划分，每个进程只读取自己那一份数据                            
    # 注意：random_split 返回的是 Subset，因此使用 full_dataset 的 collate_fn
    loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=False if train_sampler is not None else True,
        collate_fn=full_dataset.collate_fn,
        num_workers=cfg.TRAIN.WORKERS,
        drop_last=True,
        pin_memory=True,
        sampler=train_sampler)

    # 验证集使用切分得到的 subset，batch_size 保持 1（或可改为 cfg.TRAIN.BATCH_SIZE）
    loader_eval = torch.utils.data.DataLoader(
        dataset_eval,
        batch_size=1,
        shuffle=False if eval_sampler is not None else False,
        collate_fn=full_dataset.collate_fn,
        num_workers=cfg.TRAIN.WORKERS,
        sampler=eval_sampler)

    seg_model = MaskFormer(cfg)
    seg_model.train(train_sampler, loader_train, loader_eval, cfg.TRAIN.EPOCH)


def train_nuimages():
    cfg = get_args()
    dataset_train = NuImagesDataset(cfg.DATASETS.ROOT_DIR, cfg, version='v1.0-train')  # v1.0-mini or v1.0-train
    dataset_eval = NuImagesDataset(cfg.DATASETS.ROOT_DIR, cfg, version='v1.0-val')  # v1.0-mini or v1.0-val

    if cfg.ngpus > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(dataset_train, rank=cfg.local_rank)
        eval_sampler = torch.utils.data.distributed.DistributedSampler(dataset_eval, rank=cfg.local_rank)
    else:
        train_sampler = None
        eval_sampler = None

    loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=False if train_sampler is not None else True,
        collate_fn=dataset_train.collate_fn,
        num_workers=cfg.TRAIN.WORKERS,
        drop_last=True,
        pin_memory=True,
        sampler=train_sampler)

    loader_eval = torch.utils.data.DataLoader(
        dataset_eval,
        batch_size=1,
        shuffle=False if eval_sampler is not None else True,
        collate_fn=dataset_eval.collate_fn,
        num_workers=cfg.TRAIN.WORKERS,
        drop_last=False,
        pin_memory=True,
        sampler=eval_sampler)

    seg_model = MaskFormer(cfg)
    seg_model.train(train_sampler, loader_train, loader_eval, cfg.TRAIN.EPOCH)


def segmentation_test():
    cfg = get_args()
    segmentation_handler = Segmentation(cfg)
    segmentation_handler.forward()


if __name__ == '__main__':
    detect_root_dir = f'D:\study\graduation_work\gdexp1\exp1\data\detect_data'
    detect_csv_path = f'D:\study\graduation_work\gdexp1\exp1\data\detect_data\label.csv'
    detect_pt = '../weights/'
    seg_root_dir = 'D:\study\graduation_work\gdexp1\exp1\data\seg_data'
    seg_pt = 'D:\study\graduation_work\gdexp1\exp1\weights'
    processor_path = '../weights/'
    train_my_dataset(detect_root_dir, detect_csv_path, detect_pt, seg_root_dir, seg_pt, processor_path)
    # segmentation_test()
