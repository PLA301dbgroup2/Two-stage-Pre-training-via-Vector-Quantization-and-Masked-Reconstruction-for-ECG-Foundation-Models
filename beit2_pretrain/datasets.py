# --------------------------------------------------------
# BEIT: BERT Pre-Training of Image Transformers (https://arxiv.org/abs/2106.08254)
# Github source: https://github.com/microsoft/unilm/tree/master/beit
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# By Hangbo Bao
# Based on timm, DINO and DeiT code bases
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit/
# https://github.com/facebookresearch/dino
# --------------------------------------------------------'
import argparse
import os
import torch
import random

from torchvision import datasets, transforms

from timm.data.constants import \
    IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
from transforms import RandomResizedCropAndInterpolationWithTwoPic, _pil_interp
from timm.data import create_transform, ImageDataset 

from masking_generator import MaskingGenerator, ECGMaskingGenerator
from dataset_folder import ImageFolder

import torch
from torch.utils.data import Dataset
import numpy as np
from torchvision import transforms

 

 

# class ECGDataset(Dataset):
#     def __init__(self, data_file_x, data_file_y, transform=None, normalize=True, standardize=False):
#         self.data_x = np.load(data_file_x)
#         self.data_y = np.load(data_file_y)
#         self.transform = transform
#         self.normalize = normalize
#         self.standardize = standardize

#     def clean_data(self, data):
#         # 确保数据是Tensor类型
#         if not isinstance(data, torch.Tensor):
#             data = torch.tensor(data, dtype=torch.float32)
#         data[torch.isnan(data)] = 0
#         data[torch.isinf(data)] = 1e6
#         return data

#     def __len__(self):
#         return min(self.data_x.shape[0], self.data_y.shape[0])  # 确保长度匹配

#     def normalize_ecg(self, data):
#         data_min = data.min(axis=-1, keepdims=True)[0]  # 提取最小值部分
#         data_max = data.max(axis=-1, keepdims=True)[0]  # 提取最大值部分
#         return (data - data_min) / (data_max - data_min + 1e-8)  # 防止除以零

#     def standardize_ecg(self, data):
#         mean = data.mean(axis=-1, keepdims=True)
#         std = data.std(axis=-1, keepdims=True)
#         return (data - mean) / (std + 1e-8)

#     def __getitem__(self, idx):
#         ecg_data = self.data_x[idx]
#         label = self.data_y[idx]
#         ecg_data = self.clean_data(ecg_data)

#         if self.normalize:
#             ecg_data = self.normalize_ecg(ecg_data)
#         if self.standardize:
#             ecg_data = self.standardize_ecg(ecg_data)

#         if self.transform:
#             ecg_data = self.transform(ecg_data)

#         return ecg_data, label


class ECGDataAugmentation(object):
    def __init__(self, args):
        self.window_size = args.window_size
        self.num_mask_patches = args.num_mask_patches
        self.max_mask_patches_per_block = args.max_mask_patches_per_block
        self.min_mask_patches_per_block = args.min_mask_patches_per_block

        self.common_transform = transforms.Compose([
            transforms.ToTensor(),
        ])

        self.patch_transform = transforms.Compose([
            transforms.Lambda(lambda x: x if isinstance(x, torch.Tensor) else transforms.ToTensor()(x)),
        ])

        self.visual_token_transform = transforms.Compose([
            transforms.Lambda(lambda x: x if isinstance(x, torch.Tensor) else transforms.ToTensor()(x)),
        ])

        self.masked_position_generator = ECGMaskingGenerator(
            args.window_size, num_masking_patches=args.num_mask_patches,
            max_num_patches=args.max_mask_patches_per_block,
            min_num_patches=args.min_mask_patches_per_block,
        )

    def __call__(self, image):
        if isinstance(image, torch.Tensor):
            for_patches = image  # 如果已经是tensor，直接使用
            for_visual_tokens = image.clone()  # 如果需要，复制一份
        else:
            for_patches, for_visual_tokens = self.common_transform(image)

        return self.patch_transform(for_patches), self.visual_token_transform(for_visual_tokens), self.masked_position_generator()

    def __repr__(self):
        return "(ECGDataAugmentation,\n  window_size = %d,\n  num_mask_patches = %d,\n)" % (self.window_size, self.num_mask_patches)




# # 构建心电图数据集的函数
# def build_beit_pretraining_ECGdataset(args):
#     # 定义数据增强
#     transform = ECGDataAugmentation(args)
#     print("ECG Data Augmentation = %s" % str(transform))

#     # 创建ECG数据集
#     dataset = ECGDataset(data_file_x=args.data_file_x, data_file_y=args.data_file_y, transform=transform)

#     return dataset

class ECGDataset(Dataset):
    def __init__(self, data_files_x, data_files_y, transform=None, normalize=True, standardize=False):
        """
        Args:
            data_files_x (list): List of paths to `.npy` files for ECG data.
            data_files_y (list): List of paths to `.npy` files for labels.
            transform (callable, optional): Transform to apply to the data.
            normalize (bool, optional): Whether to normalize the data.
            standardize (bool, optional): Whether to standardize the data.
        """
        assert len(data_files_x) == len(data_files_y), "Number of X and Y files must match!"
        
        # 加载所有文件并记录其索引范围
        self.data_x = [np.load(file, mmap_mode='r') for file in data_files_x]
        self.data_y = [np.load(file, mmap_mode='r') for file in data_files_y]
        self.transform = transform
        self.normalize = normalize
        self.standardize = standardize

        # 累积计算每个文件的长度范围
        self.file_lengths = [data.shape[0] for data in self.data_x]
        self.global_indices = np.cumsum([0] + self.file_lengths)

    def clean_data(self, data):
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(data, dtype=torch.float32)
        data[torch.isnan(data)] = 0
        data[torch.isinf(data)] = 1e6
        return data


    def normalize_ecg(self, data):
        """
        对ECG数据进行标准化，返回标准化后的数据。
        """
        # print("data_shape:9999999999999", data.shape)

        # 计算每列（导联）的最小值和最大值
        data_min = data.min(axis=0).values  # 提取最小值部分
        data_max = data.max(axis=0).values  # 提取最大值部分

        # 使用广播机制，对每一列进行标准化
        normalized_data = (data - data_min) / (data_max - data_min + 1e-8)

        return normalized_data


    def standardize_ecg(self, data):
        mean = data.mean(axis=-1, keepdims=True)
        std = data.std(axis=-1, keepdims=True)
        return (data - mean) / (std + 1e-8)

    def __len__(self):
        return self.global_indices[-1]

    def __getitem__(self, idx):
        # 根据全局索引找到具体文件及局部索引
        file_idx = np.searchsorted(self.global_indices, idx, side='right') - 1
        local_idx = idx - self.global_indices[file_idx]

        ecg_data = self.data_x[file_idx][local_idx]
        label = self.data_y[file_idx][local_idx]

        ecg_data = self.clean_data(ecg_data)
        if self.normalize:
            ecg_data = self.normalize_ecg(ecg_data)
        if self.standardize:
            ecg_data = self.standardize_ecg(ecg_data)
        if self.transform:
            ecg_data = self.transform(ecg_data)

        return ecg_data, label

 

def build_beit_pretraining_ECGdataset(args):
    # 定义数据增强
    transform = ECGDataAugmentation(args)
    print("ECG Data Augmentation = %s" % str(transform))

    # 检查输入数据集是否是列表格式
    if not isinstance(args.data_file_x, list) or not isinstance(args.data_file_y, list):
        raise ValueError("data_file_x and data_file_y must be lists of file paths!")

    # 创建ECG数据集
    dataset = ECGDataset(data_files_x=args.data_file_x, data_files_y=args.data_file_y, transform=transform)

    return dataset






class DataAugmentationForBEiT(object):
    def __init__(self, args):
        imagenet_default_mean_and_std = args.imagenet_default_mean_and_std
        mean = IMAGENET_INCEPTION_MEAN if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_MEAN
        std = IMAGENET_INCEPTION_STD if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_STD

        # oringinal beit data augmentation
        self.common_transform = transforms.Compose([
            transforms.ColorJitter(0.4, 0.4, 0.4),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomResizedCropAndInterpolationWithTwoPic(
                size=args.input_size, second_size=args.second_input_size, scale=(args.min_crop_scale, 1.0),
                interpolation=args.train_interpolation, second_interpolation=args.second_interpolation,
            ),
        ])

        self.patch_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=torch.tensor(mean),
                std=torch.tensor(std))
        ])

        self.visual_token_transform = transforms.Compose([
            transforms.ToTensor(),])                                             

        self.masked_position_generator = MaskingGenerator(
            args.window_size, num_masking_patches=args.num_mask_patches,
            max_num_patches=args.max_mask_patches_per_block,
            min_num_patches=args.min_mask_patches_per_block,
        )

    def __call__(self, image):
        for_patches, for_visual_tokens = self.common_transform(image)
        return \
            self.patch_transform(for_patches), self.visual_token_transform(for_visual_tokens), \
            self.masked_position_generator()

    def __repr__(self):
        repr = "(DataAugmentationForBEiT,\n"
        repr += "  common_transform = %s,\n" % str(self.common_transform)
        repr += "  patch_transform = %s,\n" % str(self.patch_transform)
        repr += "  visual_tokens_transform = %s,\n" % str(self.visual_token_transform)
        repr += "  Masked position generator = %s,\n" % str(self.masked_position_generator)
        repr += ")"
        return repr

def build_beit_pretraining_dataset(args):
    transform = DataAugmentationForBEiT(args)
    print("Data Aug = %s" % str(transform))
    
    return ImageFolder(args.data_path, transform=transform)

############################################### Dataset and Transforms for Tokenizer Training #########################################################

def build_vqkd_dataset(is_train, args):
    if is_train:
        t = []
        if args.color_jitter > 0.:
            t.append(transforms.ColorJitter(args.color_jitter, args.color_jitter, args.color_jitter))
        t.append(transforms.RandomResizedCrop(args.input_size, scale=(args.min_crop_scale, 1.0), interpolation=_pil_interp(args.train_interpolation)))
        t.append(transforms.RandomHorizontalFlip(0.5))
        t.append(transforms.ToTensor())
        transform = transforms.Compose(t)

    else:
        t = []
        if args.input_size < 384:
            args.crop_pct = 224 / 256
        else:
            args.crop_pct = 1.0
        size = int(args.input_size / args.crop_pct)
        t.append(
            transforms.Resize(size, interpolation=_pil_interp(args.train_interpolation)),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))
        t.append(transforms.ToTensor())
        transform = transforms.Compose(t)
    
    print(f"{'Train' if is_train else 'Test'} Data Aug: {str(transform)}")

    if args.data_set == 'image_folder':
        if is_train:
            return ImageFolder(args.data_path, transform=transform)
        else:
            if args.eval_data_path == '':
                return ImageFolder(args.data_path, transform=transform)
            else:
                return ImageFolder(args.eval_data_path, transform=transform)

    else:
        raise NotImplementedError()


############################################### Dataset and Transforms for Ft #########################################################

def build_dataset(is_train, args):
    transform = build_transform(is_train, args)

    print("Transform = ")
    if isinstance(transform, tuple):
        for trans in transform:
            print(" - - - - - - - - - - ")
            for t in trans.transforms:
                print(t)
    else:
        for t in transform.transforms:
            print(t)
    print("---------------------------")

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == "image_folder":
        root = args.data_path if is_train else args.eval_data_path
        index_file = args.image_folder_class_index_file
        dataset = ImageFolder(root, transform=transform, index_file=index_file)
        nb_classes = args.nb_classes
        assert len(dataset.class_to_idx) == nb_classes
    else:
        raise NotImplementedError()
    assert nb_classes == args.nb_classes
    print("Number of the class = %d" % args.nb_classes)

    return dataset, nb_classes


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    imagenet_default_mean_and_std = args.imagenet_default_mean_and_std
    mean = IMAGENET_INCEPTION_MEAN if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_MEAN
    std = IMAGENET_INCEPTION_STD if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_STD

    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        if args.crop_pct is None:
            if args.input_size < 384:
                args.crop_pct = 224 / 256
            else:
                args.crop_pct = 1.0
        size = int(args.input_size / args.crop_pct)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)
