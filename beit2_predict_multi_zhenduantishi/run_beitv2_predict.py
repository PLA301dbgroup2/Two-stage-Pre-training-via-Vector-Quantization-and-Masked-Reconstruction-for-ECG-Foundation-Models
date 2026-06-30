# --------------------------------------------------------
# BEiT v2: Masked Image Modeling with Vector-Quantized Visual Tokenizers (https://arxiv.org/abs/2208.06366)
# Github source: https://github.com/microsoft/unilm/tree/master/beitv2
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# By Zhiliang Peng
# Based on BEiT, timm, DeiT and DINO code bases
# https://github.com/microsoft/unilm/tree/master/beit
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit/
# https://github.com/facebookresearch/dino
# --------------------------------------------------------'

import argparse
import datetime
from pyexpat import model
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os

from pathlib import Path
from collections import OrderedDict
from timm.data.mixup import Mixup
from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import ModelEma
from optim_factory import create_optimizer, get_parameter_groups, LayerDecayValueAssigner

from datasets import build_dataset, build_datasetECG
from engine_for_predict import train_one_epoch, evaluate
from utils import NativeScalerWithGradNormCount as NativeScaler
import utils
from scipy import interpolate
# import modeling_finetune
import modeling_predict
import imagenet_a_r_indices

from utils import load_checkpoint
from collections import OrderedDict



def get_args():
    parser = argparse.ArgumentParser('BEiT fine-tuning and evaluation script for image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--update_freq', default=1, type=int)
    parser.add_argument('--save_ckpt_freq', default=5, type=int)

    # robust evaluation
    parser.add_argument('--robust_test', default=None, type=str,
                        help='robust evaluation dataset')
    
    # Model parameters
    parser.add_argument('--model', default='deit_base_patch16_224', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--qkv_bias', action='store_true')
    parser.add_argument('--disable_qkv_bias', action='store_false', dest='qkv_bias')
    parser.set_defaults(qkv_bias=True)
    parser.add_argument('--rel_pos_bias', action='store_true')
    parser.add_argument('--disable_rel_pos_bias', action='store_false', dest='rel_pos_bias')
    parser.set_defaults(rel_pos_bias=True)
    parser.add_argument('--abs_pos_emb', action='store_true')
    parser.set_defaults(abs_pos_emb=False)
    parser.add_argument('--layer_scale_init_value', default=0.1, type=float, 
                        help="0.1 for base, 1e-5 for large. set 0 to disable layer scale")

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--attn_drop_rate', type=float, default=0.0, metavar='PCT',
                        help='Attention dropout rate (default: 0.)')
    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    parser.add_argument('--disable_eval_during_finetuning', action='store_true', default=False)

    parser.add_argument('--model_ema', action='store_true', default=False)
    parser.add_argument('--model_ema_decay', type=float, default=0.9999, help='')
    parser.add_argument('--model_ema_force_cpu', action='store_true', default=False, help='')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--weight_decay_end', type=float, default=None, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")

    parser.add_argument('--lr', type=float, default=5e-4, metavar='LR',
                        help='learning rate (default: 5e-4)')
    parser.add_argument('--layer_decay', type=float, default=0.9)

    parser.add_argument('--warmup_lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='num of steps to warmup LR, will overload warmup_epochs if set > 0')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=0.4, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')
    parser.add_argument('--train_interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')
    
    # Evaluation parameters
    parser.add_argument('--crop_pct', type=float, default=None)

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params  直接改权重的值就行,batcha_size=1
    parser.add_argument('--finetune', default='/data/tanqiao/result_finetun_ecg/checkpoint-best.pth',
                        help='finetune from checkpoint')
    parser.add_argument('--model_key', default='model|module', type=str)
    parser.add_argument('--model_prefix', default='', type=str)
    parser.add_argument('--model_filter_name', default='', type=str)
    parser.add_argument('--init_scale', default=0.001, type=float)
    parser.add_argument('--use_mean_pooling', action='store_true')
    parser.set_defaults(use_mean_pooling=True)
    parser.add_argument('--use_cls', action='store_false', dest='use_mean_pooling')
    parser.add_argument('--disable_weight_decay_on_rel_pos_bias', action='store_true', default=False)



    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--image_folder_class_index_file', default=None, type=str,
                        help='in22k data path, used with turing in22k label data')
    parser.add_argument('--eval_data_path', default=None, type=str, help='dataset path for evaluation')
    parser.add_argument('--nb_classes', default=0, type=int,
                        help='number of the classification types')
    parser.add_argument('--load-tar', action='store_true', help='Loading *.tar files for dataset')
    parser.add_argument('--imagenet_default_mean_and_std', default=False, action='store_true')

    parser.add_argument('--data_set', default='IMNET', choices=['CIFAR', 'IMNET', 'image_folder'],
                        type=str, help='ImageNet dataset path')
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)

    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--no_save_ckpt', action='store_false', dest='save_ckpt')
    parser.set_defaults(save_ckpt=True)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.add_argument('--data_file_x', default='/data/tanqiao/ECG811all_data/ptbxl_numpy_data/X_test.npy', type=str,
                        help='dataset path')
    parser.add_argument('--data_file_y', default='/data/tanqiao/ECG811all_data/ptbxl_numpy_data/y_test.npy', type=str,
                        help='dataset path')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--enable_deepspeed', action='store_true', default=False)

    known_args, _ = parser.parse_known_args()

    if known_args.enable_deepspeed:
        try:
            import deepspeed
            from deepspeed import DeepSpeedConfig
            parser = deepspeed.add_config_arguments(parser)
            ds_init = deepspeed.initialize
        except:
            print("Please 'pip install deepspeed==0.4.0'")
            exit(0)
    else:
        ds_init = None

    return parser.parse_args(), ds_init

def get_models(args):
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        attn_drop_rate=args.attn_drop_rate,
        drop_block_rate=None,
        use_mean_pooling=args.use_mean_pooling,
        init_scale=args.init_scale,
        use_rel_pos_bias=args.rel_pos_bias,
        use_abs_pos_emb=args.abs_pos_emb,
        init_values=args.layer_scale_init_value,
        qkv_bias=args.qkv_bias,
    )

    return model

# def main(args, ds_init):
#     utils.init_distributed_mode(args)

#     if ds_init is not None:
#         utils.create_ds_config(args)

#     device = torch.device(args.device)

#     # fix the seed for reproducibility
#     seed = args.seed + utils.get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     # random.seed(seed)

#     cudnn.benchmark = True

#     # 读取数据
#     data = np.load('/data/ecg_model_data/ver3/numpy_data/shaoxing_numpy_data/X_test.npy')
#     y = np.load('/data/ecg_model_data/ver3/numpy_data/shaoxing_numpy_data/test_labels.npy')

#     # 获取第三条数据
#     third_data = data[12]

#     model = get_models(args)
#     model.to(device)

#     # 假设多标签任务的标签映射
#     label_map = {
#         0: "窦性心动过缓", 1: "窦性心律", 2: "心房扑动", 3: "窦性心动过速",
#         4: "T波异常", 5: "左轴偏离", 6: "左心室肥大", 7: "T 波倒置", 
#         8: "窦性心律失常", 9: "心房颤动", 10: "ST段压低", 11: "房性早搏"
#     }

#     # 模型验证开始, 修改成预测
#     images = torch.tensor(third_data)
#     images = images.unsqueeze(0)

#     images = images.to(device, non_blocking=True)
#     with torch.cuda.amp.autocast():
#         model = model.float()
#         images = images.float()
#         output = model(images)

#     # 获取预测的概率值（使用sigmoid）并生成二分类标签
#     predicted_prob = torch.sigmoid(output)  # 结果范围是 [0, 1]
    
#     # 判断每个标签的预测类别（> 0.5 为正例，否则为负例）
#     predicted_class = (predicted_prob > 0.5).int()  # 多任务二分类，转换为0或1的标签

#     # 获取每个任务的预测标签
#     predicted_labels = []
#     for i in range(predicted_class.shape[1]):
#         label = label_map[i]
#         predicted_labels.append(f"{label}: {'Positive' if predicted_class[0, i].item() == 1 else 'Negative'}")

#     print("model_predict_results:", predicted_labels)

#     exit(0)
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置默认字体为 SimHei 或者其他字体
rcParams['font.family'] = 'SimHei'  # 或者 'Noto Sans CJK' 等

# 解决负号显示问题
rcParams['axes.unicode_minus'] = False



import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import sklearn.metrics as metrics

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 设置字体路径，指向 NotoSansCJK-Regular.ttc 文件
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'  # 字体文件路径
prop = fm.FontProperties(fname=font_path)

# 配置 Matplotlib 使用该字体
plt.rcParams['font.family'] = prop.get_name()  # 使用指定字体
plt.rcParams['axes.unicode_minus'] = False  # 用于显示负号


# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
# from sklearn import metrics

# def main(args, ds_init):
#     utils.init_distributed_mode(args)

#     if ds_init is not None:
#         utils.create_ds_config(args)

#     device = torch.device(args.device)

#     # 固定随机种子以确保结果可复现
#     seed = args.seed + utils.get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     cudnn.benchmark = True

#     # 读取数据
#     data = np.load('/data/ecg_model_data/ver3/numpy_data/shaoxing_numpy_data/X_test.npy')
#     y = np.load('/data/ecg_model_data/ver3/numpy_data/shaoxing_numpy_data/test_labels.npy')

#     model = get_models(args)
#     model.to(device)

#     # 假设多标签任务的标签映射
#     label_map = {
#         0: "窦性心动过缓", 1: "窦性心律", 2: "心房扑动", 3: "窦性心动过速",
#         4: "T波异常", 5: "左轴偏离", 6: "左心室肥大", 7: "T 波倒置", 
#         8: "窦性心律失常", 9: "心房颤动", 10: "ST段压低", 11: "房性早搏"
#     }

#     # 模型验证开始
#     model.eval()
#     data_tensor = torch.tensor(data).to(device)
#     y_tensor = torch.tensor(y).to(device)

#     with torch.no_grad():
#         output = model(data_tensor.float())

#     # 获取预测的概率值（使用sigmoid）
#     predicted_prob = torch.sigmoid(output).cpu().numpy()

#     # 初始化指标列表
#     tpr_list = []
#     tnr_list = []
#     ppv_list = []
#     accuracy_list = []
#     f1_score_list = []
#     auc_list = []
#     auprc_list = []

#     # 计算每个任务的指标
#     for i in range(predicted_prob.shape[1]):
#         # 获取每个任务的真实标签和预测概率
#         true_labels = y_tensor[:, i].cpu().numpy()
#         pred_probs = predicted_prob[:, i]

#         # 计算混淆矩阵
#         tn, fp, fn, tp = metrics.confusion_matrix(true_labels, pred_probs > 0.5).ravel()

#         # 计算各项指标
#         tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # 真阳性率
#         tnr = tn / (tn + fp) if (tn + fp) > 0 else 0  # 真阴性率
#         ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # 阳性预测值
#         accuracy = (tp + tn) / (tp + tn + fp + fn)  # 准确率
#         f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0  # F1分数

#         # 计算AUC和AUPRC
#         auc = roc_auc_score(true_labels, pred_probs)
#         auprc = average_precision_score(true_labels, pred_probs)

#         # 将指标添加到列表
#         tpr_list.append(tpr)
#         tnr_list.append(tnr)
#         ppv_list.append(ppv)
#         accuracy_list.append(accuracy)
#         f1_score_list.append(f1)
#         auc_list.append(auc)
#         auprc_list.append(auprc)

#     # 定义颜色列表（蓝色和紫色调）
#     colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#9b59b6', '#6a5acd', '#483d8b']

#     # 绘制并保存每个指标的柱状图
#     metrics_list = [tpr_list, tnr_list, ppv_list, accuracy_list, f1_score_list]
#     metrics_names = ['真阳性率 (TPR)', '真阴性率 (TNR)', '阳性预测值 (PPV)', '准确率', 'F1分数']
#     x = np.arange(len(label_map))

#     for metric, metric_name in zip(metrics_list, metrics_names):
#         fig, ax = plt.subplots(figsize=(10, 6))
#         ax.bar(x, metric, color=colors[:len(label_map)])
#         ax.set_xticks(x)
#         ax.set_xticklabels([label_map[i] for i in range(len(label_map))], rotation=45, ha='right')
#         ax.set_title(f'{metric_name} per Task')
#         ax.set_ylabel('值')
#         ax.set_ylim(0, 1)
#         plt.tight_layout()

#         # 保存图像到指定路径
#         save_path = f'/data/tanqiao/result_predict_ecg/{metric_name}.png'
#         plt.savefig(save_path)
#         plt.close()


#     # 计算整个数据集的宏平均指标

#         tpr_list.append(tpr)
#         tnr_list.append(tnr)
#         ppv_list.append(ppv)
#         accuracy_list.append(accuracy)
#         f1_score_list.append(f1)
#         auc_list.append(auc)
#         auprc_list.append(auprc)

#     # 打印宏平均指标
#     macro_tpr = np.mean(tpr_list)
#     macro_tnr = np.mean(tnr_list)
#     macro_ppv = np.mean(ppv_list)
#     macro_accuracy = np.mean(accuracy_list)
#     macro_f1_score = np.mean(f1_score_list)
#     macro_auc = np.mean(auc_list)
#     macro_auprc = np.mean(auprc_list)

#     print(f"宏平均 tpr: {macro_tpr:.4f}")
#     print(f"宏平均 tnr: {macro_tnr:.4f}")
#     print(f"宏平均 ppv: {macro_ppv:.4f}")
#     print(f"宏平均 accuracy: {macro_accuracy:.4f}")
#     print(f"宏平均 f1-score: {macro_f1_score:.4f}")
#     print(f"宏平均 AUC: {macro_auc:.4f}")
#     print(f"宏平均 AUPRC: {macro_auprc:.4f}")

#     # 返回指标字典
#     return {
#         'tpr': tpr_list,
#         'tnr': tnr_list,
#         'ppv': ppv_list,
#         'accuracy': accuracy_list,
#         'f1_score': f1_score_list,
#         'auc': auc_list,
#         'auprc': auprc_list,
#         'macro_auc': macro_auc,
#         'macro_auprc': macro_auprc
#     }
import os
import numpy as np
import torch
import pandas as pd
from sklearn import metrics
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt


import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import numpy as np
import os
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
import pandas as pd

# 假设 ECGDataset 类已定义
class ECGDataset(Dataset):
    def __init__(self, data_file_x, data_file_y, transform=None, normalize=True, standardize=False):
        self.data_x = np.load(data_file_x, allow_pickle=True)
        self.data_y = np.load(data_file_y, allow_pickle=True)
        self.transform = transform
        self.normalize = normalize
        self.standardize = standardize

    def clean_data(self, data):
        if not isinstance(data, torch.Tensor):
            data = torch.tensor(data, dtype=torch.float32)
        data[torch.isnan(data)] = 0
        data[torch.isinf(data)] = 1e6
        return data

    # def normalize_ecg(self, data):
    #     data_min = data.min(axis=-1, keepdims=True)[0]
    #     data_max = data.max(axis=-1, keepdims=True)[0]
    #     return (data - data_min) / (data_max - data_min + 1e-8)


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

    def __getitem__(self, idx):
        ecg_data = self.data_x[idx]
        label = self.data_y[idx]
        ecg_data = self.clean_data(ecg_data)

        if self.normalize:
            ecg_data = self.normalize_ecg(ecg_data)
        if self.standardize:
            ecg_data = self.standardize_ecg(ecg_data)

        if self.transform:
            ecg_data = self.transform(ecg_data)

        return ecg_data, label

    def __len__(self):
        return min(self.data_x.shape[0], self.data_y.shape[0])
 

# def main(args, ds_init):
#     utils.init_distributed_mode(args)

#     if ds_init is not None:
#         utils.create_ds_config(args)

#     device = torch.device(args.device)

#     # 固定随机种子
#     seed = args.seed + utils.get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     cudnn.benchmark = True

#     # 初始化模型
#     model = get_models(args)
#     model.to(device)
#     model.eval()

#     label_map = {
#         0: "窦性心动过缓", 1: "窦性心律", 2: "心房扑动", 3: "窦性心动过速",
#         4: "T波异常", 5: "左轴偏离", 6: "左心室肥大", 7: "T 波倒置",
#         8: "窦性心律失常", 9: "心房颤动", 10: "ST段压低", 11: "房性早搏"
#     }
#     save_dir = "/data/tanqiao/result_predict_ecgshaoxing/"
#     os.makedirs(save_dir, exist_ok=True)

#     args = {
#         'data_file_x': '/data/ecg_model_data/ver3/balance/shaoxing/X_test.npy',
#         'data_file_y': '/data/ecg_model_data/ver3/balance/shaoxing/y_test.npy',
#         'batch_size': 32,
#         'nb_classes': 12,  
#         'device': 'cuda',
#         'seed': 42
#     }

#     # 加载数据集
#     dataset = ECGDataset(
#         data_file_x=args['data_file_x'],
#         data_file_y=args['data_file_y'],
#         normalize=True,  # 或 standardize=True
#         standardize=False
#     )

#     # 创建 DataLoader
#     dataloader = DataLoader(dataset, batch_size=args['batch_size'], shuffle=False)

#     # 执行预测
#     with torch.no_grad():
#         for inputs, labels in dataloader:
#             inputs = inputs.to(device).float()
#             outputs = model(inputs)
            
#             # 获取预测结果和概率（假设多任务二分类输出）
#             predicted_prob = torch.sigmoid(outputs).cpu().numpy()

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
import pandas as pd
import os
# 计算各指标
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import matplotlib.pyplot as plt
import csv
from sklearn.metrics import classification_report

def main(args, ds_init):
    utils.init_distributed_mode(args)

    if ds_init is not None:
        utils.create_ds_config(args)

    device = torch.device(args.device)

 
 
    # 固定随机种子
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # 初始化模型
    model = get_models(args)
    model.to(device)
    model.eval()

    label_map = {
        0: "窦性心动过缓", 1: "窦性心律", 2: "心房扑动", 3: "窦性心动过速",
        4: "T波异常", 5: "左轴偏离", 6: "左心室肥大", 7: "T 波倒置",
        8: "窦性心律失常", 9: "心房颤动", 10: "ST段压低", 11: "房性早搏"
    }
    save_dir = "/data/tanqiao/result_predict_ecgshaoxing/"
    os.makedirs(save_dir, exist_ok=True)

    args = {
        'data_file_x': '/data/ecg_model_data/ver3/balance/shaoxing/X_val.npy',
        'data_file_y': '/data/ecg_model_data/ver3/balance/shaoxing/y_val.npy',
        'batch_size': 32,
        'nb_classes': 12,  
        'device': 'cuda',
        'seed': 42
    }

    # 加载数据集
    dataset = ECGDataset(
        data_file_x=args['data_file_x'],
        data_file_y=args['data_file_y'],
        normalize=True,
        standardize=False
    )

    # 创建 DataLoader
    dataloader = DataLoader(dataset, batch_size=args['batch_size'], shuffle=False)

    # 执行预测
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device).float()
            outputs = model(inputs)
            predicted_prob = torch.sigmoid(outputs).cpu().numpy()
            true_labels = labels.cpu().numpy()
            all_preds.append(predicted_prob)
            all_labels.append(true_labels)

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)


 

    print(classification_report(
        all_labels, 
        all_preds,
        target_names=['Negative', 'Positive'],
        output_dict=False,
        zero_division=0  # 统一设置
    ))

    metrics_per_class = []

    # 各分类指标计算
    for i in range(12):
        y_true = all_labels[:, i]
        y_prob = all_preds[:, i]
        y_pred = (y_prob >= 0.5).astype(int)
        
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        
        tpr = tp / (tp + fn) if (tp + fn) != 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) != 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) != 0 else 0.0
        acc = (tp + tn) / (tp + tn + fp + fn)
        #f1 = f1_score(y_true, y_pred)
        # 在代码1中添加zero_division参数
        f1 = f1_score(y_true, y_pred, zero_division=0)  # 与手动计算保持一致
        
        if len(np.unique(y_true)) < 2:
            auroc = np.nan
            auprc = np.nan
        else:
            try:
                auroc = roc_auc_score(y_true, y_prob)
            except:
                auroc = np.nan
            try:
                auprc = average_precision_score(y_true, y_prob)
            except:
                auprc = np.nan
        
        metrics_per_class.append({
            'Class': label_map[i],
            'TPR': tpr,
            'TNR': tnr,
            'PPV': ppv,
            'Accuracy': acc,
            'F1': f1,
            'AUROC': auroc,
            'AUPRC': auprc
        })

    # 计算整体指标
    y_true_all = all_labels.ravel()
    y_pred_all = (all_preds.ravel() >= 0.5).astype(int)
    y_prob_all = all_preds.ravel()

    tp_all = np.sum((y_pred_all == 1) & (y_true_all == 1))
    tn_all = np.sum((y_pred_all == 0) & (y_true_all == 0))
    fp_all = np.sum((y_pred_all == 1) & (y_true_all == 0))
    fn_all = np.sum((y_pred_all == 0) & (y_true_all == 1))

    tpr_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) !=0 else 0.0
    tnr_all = tn_all / (tn_all + fp_all) if (tn_all + fp_all) !=0 else 0.0
    ppv_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) !=0 else 0.0
    acc_all = (tp_all + tn_all) / (tp_all + tn_all + fp_all + fn_all)
    f1_all = f1_score(y_true_all, y_pred_all)

    if len(np.unique(y_true_all)) < 2:
        auroc_all = np.nan
        auprc_all = np.nan
    else:
        try:
            auroc_all = roc_auc_score(y_true_all, y_prob_all)
        except:
            auroc_all = np.nan
        try:
            auprc_all = average_precision_score(y_true_all, y_prob_all)
        except:
            auprc_all = np.nan

    metrics_per_class.append({
        'Class': 'Overall',
        'TPR': tpr_all,
        'TNR': tnr_all,
        'PPV': ppv_all,
        'Accuracy': acc_all,
        'F1': f1_all,
        'AUROC': auroc_all,
        'AUPRC': auprc_all
    })

    # 保存CSV
    csv_path = os.path.join(save_dir, 'metricsval.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['Class', 'TPR', 'TNR', 'PPV', 'Accuracy', 'F1', 'AUROC', 'AUPRC']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics_per_class:
            writer.writerow(row)

    # 绘制柱状图
    metrics = ['TPR', 'TNR', 'PPV', 'Accuracy', 'F1', 'AUROC', 'AUPRC']
    for metric in metrics:
        plt.figure(figsize=(15, 8))
        classes = [m['Class'] for m in metrics_per_class]
        values = [m[metric] for m in metrics_per_class]
        
        plt.bar(classes, values)
        plt.title(f'{metric} Comparison')
        plt.xlabel('Class')
        plt.ylabel(metric)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{metric}_comparisonval.png'), dpi=300)
        plt.close()


if __name__ == '__main__':
    opts, ds_init = get_args()
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)
    main(opts, ds_init)

