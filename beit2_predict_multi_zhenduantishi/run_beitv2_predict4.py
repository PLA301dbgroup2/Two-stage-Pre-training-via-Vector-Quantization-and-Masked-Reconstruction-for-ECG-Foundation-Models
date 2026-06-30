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
from tqdm import tqdm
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
from scipy.special import expit  # Sigmoid函数
 
 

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
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score, average_precision_score,
    confusion_matrix, roc_curve
)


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
    parser.add_argument('--num_workers', default=0, type=int)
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




    def normalize_ecg(self, data):
        """
        对ECG数据进行标准化，返回标准化后的数据。
        """
 
        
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
    checkpoint = torch.load(args.finetune)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()


    # 新增标签映射字

    label_map = {
            0: "正常心电图", 1: "异位起搏点", 2: "P波高电压/高尖", 3: "P波增宽",
            4: "P波异常", 5: "Q-Tc间期延长",6: "异常Q波", 7: "胚胎r波",
            8: "r波递增不良",9: "J点抬高", 10: "PR间期＜0.12s（预激综合征、交界性早搏）",11: "ST-T改变", 
            12: "ST段抬高", 13: "T波改变", 14: "T波高尖",15: "异常U波", 
            16: "窦性心动过缓", 17: "窦性心动过速",18: "窦性心律不齐", 19: "房性心动过速", 
            20: "交界性心动过速",21: "室性心动过速", 22: "室上性心动过速", 23: "房性期前收缩", 
            24: "室性期前收缩",25: "交界性期前收缩", 26: "心房扑动", 27: "心房颤动",  28:"逸搏心律（但位置不同）",
            29: "房室传导阻滞", 30: "二度房室传导阻滞", 31: "三度房室传导阻滞",  32:"一度房室传导阻滞",
            33: "心肌梗死", 34: "预激综合征", 35: "心电轴右偏", 36: "心电轴左偏",
            37: "逆钟向转位", 38: "顺钟向转位",39: "心室高电压（心室心肌肥厚）", 40: "心房肥大"
           }



    # 创建逆向映射字典（用于混淆矩阵）
    reverse_label_map = {v: k for k, v in label_map.items()}


    save_dir = "/data/szyl/result/results_predict_zhenduantishibalance/"
    os.makedirs(save_dir, exist_ok=True)

    args = {
        'data_file_x': '/data/szyl/balanced_tishi_numpy_4096/balanced_x_test.npy',
        'data_file_y': '/data/szyl/balanced_tishi_numpy_4096/balanced_y_test.npy',
        'batch_size': 512,
        'nb_classes': 41,  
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
    dataloader_test = DataLoader(dataset, batch_size=args['batch_size'], shuffle=False)

    prog_iter_test = tqdm(dataloader_test, desc="Testing", leave=False)


    # 选择阈值优化方法：'f1'（默认，基于 F1 分数）或 'youden'（基于 Youden 指数）
    THRESHOLD_OPTIMIZATION_METHOD = 'f1'

    def compute_best_threshold(y_true, y_pred_prob, method='f1'):
        """
        根据指定方法计算最佳阈值
        :param y_true: 真实标签（一维数组）
        :param y_pred_prob: 对应的预测概率（一维数组）
        :param method: 选择 'f1' 或 'youden'
        :return: 最佳阈值
        """
        if method == 'f1':
            precision, recall, thresholds = precision_recall_curve(y_true, y_pred_prob)
            # 计算 F1 分数（注意 precision、recall 的长度比 thresholds 多 1）
            f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
            # 略过第一个 F1（对应阈值为 0），选择使 F1 最大的阈值
            best_index = np.argmax(f1_scores[1:])
            best_threshold = thresholds[best_index]
        elif method == 'youden':
            fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
            specificity = 1 - fpr
            youden_index = tpr + specificity - 1
            best_index = np.argmax(youden_index)
            best_threshold = thresholds[best_index]
        else:
            best_threshold = 0.5
        return best_threshold

    # ----------------- 推理阶段：收集预测概率和真实标签 -----------------
    all_pred_probs = []
    all_true_labels = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(prog_iter_test):
 
            input_x, input_y = tuple(t.to(device) for t in batch)
            pred = model(input_x)
 
            pred_prob = torch.sigmoid(pred)
  
            all_pred_probs.append(pred_prob.detach().cpu().numpy())
            all_true_labels.append(input_y.detach().cpu().numpy())

 
    all_pred_prob = np.concatenate(all_pred_probs)
    all_true_labels = np.concatenate(all_true_labels)

    print("all_true_labels shape:", all_true_labels.shape)

    # ----------------- 阈值选择（针对多任务或单任务分别处理） -----------------
    if all_true_labels.ndim > 1:
        num_tasks = all_true_labels.shape[1]
        best_thresholds = []
        all_pred = np.zeros_like(all_pred_prob)
        
        for task in range(num_tasks):
            # 检查该任务是否包含正负样本
            if np.unique(all_true_labels[:, task]).size < 2:
                best_threshold = 0.5
                print(f"任务 {task} 数据不全（正/负样本缺失），使用默认阈值 {best_threshold}")
            else:
                best_threshold = compute_best_threshold(
                    all_true_labels[:, task],
                    all_pred_prob[:, task],
                    method=THRESHOLD_OPTIMIZATION_METHOD
                )
                print(f"任务 {task} 的最佳阈值为：{best_threshold} (方法: {THRESHOLD_OPTIMIZATION_METHOD})")
            best_thresholds.append(best_threshold)
            all_pred[:, task] = (all_pred_prob[:, task] > best_threshold).astype(int)
    else:
        if np.unique(all_true_labels).size < 2:
            best_threshold = 0.5
            print("数据不全（正/负样本缺失），使用默认阈值", best_threshold)
        else:
            best_threshold = compute_best_threshold(all_true_labels, all_pred_prob, method=THRESHOLD_OPTIMIZATION_METHOD)
            print("最佳阈值为：", best_threshold)
        all_pred = (all_pred_prob > best_threshold).astype(int)

    # ----------------- 保存预测概率 -----------------
    save_path = '/data/szyl/result/results_predict_zhenduantishibalance/pred_probsave.csv'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
   # np.savetxt(save_path, all_pred_prob.copy(), delimiter=',')


    if all_pred_prob.ndim == 1:
        all_pred_prob = all_pred_prob.reshape(-1, 1)
    if all_true_labels.ndim ==1:
        all_true_labels = all_true_labels.reshape(-1, 1)

    combined = np.concatenate((all_pred_prob, all_true_labels), axis=1)
    np.savetxt(save_path, combined, delimiter=',')




    # 确保保存目录存在
    save_dir = "/data/szyl/result/results_predict_zhenduantishibalance/"
    os.makedirs(save_dir, exist_ok=True)

    # ----------------- 初始化各项指标的列表 -----------------
    auc_scores = []
    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    specificity_scores = []
    auprc_scores = []

    # 针对每个任务计算指标（如果单任务，则 num_tasks=1）
    num_tasks = all_pred.shape[1] if all_pred.ndim > 1 else 1

    for i in range(num_tasks):
        y_true = all_true_labels[:, i] if num_tasks > 1 else all_true_labels
        y_pred_prob = all_pred_prob[:, i] if num_tasks > 1 else all_pred_prob
        y_pred = all_pred[:, i] if num_tasks > 1 else all_pred
        
        # 计算 ROC AUC（仅当两类都存在时）
        if np.unique(y_true).size < 2:
            auc = 0.0
        else:
            auc = roc_auc_score(y_true, y_pred_prob)
        auc_scores.append(auc)
        
        accuracy = accuracy_score(y_true, y_pred)
        accuracy_scores.append(accuracy)
        
        precision_metric = precision_score(y_true, y_pred, zero_division=0)
        precision_scores.append(precision_metric)
        
        recall_metric = recall_score(y_true, y_pred, zero_division=0)
        recall_scores.append(recall_metric)
        
        f1_metric = f1_score(y_true, y_pred, zero_division=0)
        f1_scores.append(f1_metric)
        
        auprc = average_precision_score(y_true, y_pred_prob)
        auprc_scores.append(auprc)
        
        # 计算 specificity（真负率），需使用混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            TN, FP, FN, TP = cm.ravel()
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        else:
            specificity = 0
        specificity_scores.append(specificity)

    # ----------------- 计算宏平均指标 -----------------
    macro_auc = np.mean(auc_scores)
    macro_accuracy = np.mean(accuracy_scores)
    macro_precision = np.mean(precision_scores)
    macro_recall = np.mean(recall_scores)
    macro_f1 = np.mean(f1_scores)
    macro_auprc = np.mean(auprc_scores)
    macro_specificity = np.mean(specificity_scores)

    print("Macro AUC: ", macro_auc)
    print("Macro Accuracy: ", macro_accuracy)
    print("Macro Precision: ", macro_precision)
    print("Macro Recall: ", macro_recall)
    print("Macro F1: ", macro_f1)
    print("Macro AUPRC: ", macro_auprc)
    print("Macro Specificity: ", macro_specificity)

    # ----------------- 构建指标数据结构 -----------------
    # 如果存在 label_map 且其长度与任务数一致，则使用中文标签；否则使用任务索引
    if 'label_map' in globals() and len(label_map) == num_tasks:
        class_metrics = []
        for class_idx in range(num_tasks):
            metrics_dict = {
                'class': label_map[class_idx],
                'auc': auc_scores[class_idx],
                'accuracy': accuracy_scores[class_idx],
                'precision': precision_scores[class_idx],
                'recall': recall_scores[class_idx],
                'f1': f1_scores[class_idx],
                'specificity': specificity_scores[class_idx],
                'auprc': auprc_scores[class_idx]
            }
            class_metrics.append(metrics_dict)
    else:
        class_metrics = []
        for i in range(num_tasks):
            metrics_dict = {
                'class': i,
                'auc': auc_scores[i],
                'accuracy': accuracy_scores[i],
                'precision': precision_scores[i],
                'recall': recall_scores[i],
                'f1': f1_scores[i],
                'specificity': specificity_scores[i],
                'auprc': auprc_scores[i]
            }
            class_metrics.append(metrics_dict)

    macro_metrics = {
        'metric_type': 'macro_avg',
        'auc': macro_auc,
        'accuracy': macro_accuracy,
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1,
        'specificity': macro_specificity,
        'auprc': macro_auprc
    }

    # 保存组合后的指标数据
    df_class = pd.DataFrame(class_metrics)
    df_macro = pd.DataFrame([macro_metrics])
    df_combined = pd.concat([df_class.assign(metric_type='class'), df_macro], ignore_index=True)
    df_combined.to_csv(os.path.join(save_dir, "combined_metrics.csv"), index=False, float_format='%.4f')

    # ----------------- 绘图设置与函数 -----------------
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })

    def plot_single_metric(metric_name, class_data, macro_value, save_dir, label_list=None):
        """绘制单个指标的类别对比图"""
        plt.figure(figsize=(10, 6), dpi=150)
        labels = label_list if label_list is not None else [f"Class {i}" for i in range(len(class_data))]
        bars = plt.bar(labels, class_data, color='#2ca02c', alpha=0.7)
        
        # 添加宏平均参考线
        plt.axhline(y=macro_value, color='#59A14F', linestyle='--', linewidth=2, label=f'Macro Avg ({macro_value:.2f})')
        plt.title(f'{metric_name.upper()} by Class', fontsize=14, pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(np.arange(0, 1.1, 0.1), fontsize=10)
        plt.ylim(0, 1.05)
        plt.grid(axis='y', alpha=0.3)
        
        # 在柱状图上添加数据标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.02, f'{height:.2f}', ha='center', va='bottom', fontsize=11)
        
        # 保存图像
        plt.savefig(os.path.join(save_dir, f"{metric_name}_by_class.png"), bbox_inches='tight', facecolor='white')
        plt.close()

    metrics_to_plot = ['auc', 'accuracy', 'precision', 'recall', 'f1', 'specificity', 'auprc']
    if 'label_map' in globals() and len(label_map) == num_tasks:
        labels_to_use = label_map
    else:
        labels_to_use = [f"Class {i}" for i in range(num_tasks)]

    for metric in metrics_to_plot:
        class_values = df_class[metric].values
        macro_value = macro_metrics[metric]
        plot_single_metric(metric, class_values, macro_value, save_dir, label_list=labels_to_use)


if __name__ == '__main__':
    opts, ds_init = get_args()
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)
    main(opts, ds_init)

