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
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score, average_precision_score
from scipy.special import expit  # Sigmoid函数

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


    # 新增标签映射字典
    label_map = {
        0: "窦性心动过缓", 1: "窦性心律", 2: "心房扑动", 3: "窦性心动过速",
        4: "T波异常", 5: "左轴偏离", 6: "左心室肥大", 7: "T 波倒置",
        8: "窦性心律失常", 9: "心房颤动", 10: "ST段压低", 11: "房性早搏"
    }

    # 创建逆向映射字典（用于混淆矩阵）
    reverse_label_map = {v: k for k, v in label_map.items()}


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
    dataloader_test = DataLoader(dataset, batch_size=args['batch_size'], shuffle=False)

    prog_iter_test = tqdm(dataloader_test, desc="Testing", leave=False)
    all_pred_prob = []
    all_true_labels = []
    all_pred_probsave = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(prog_iter_test):
            input_x, input_y = tuple(t.to(device) for t in batch)
            pred = model(input_x)
            pred_probsave = torch.sigmoid(pred)
            all_pred_probsave.append(pred_probsave.cpu().data.numpy())
            all_pred_prob.append(pred.cpu().data.numpy())
            all_true_labels.append(input_y.cpu().data.numpy())

    # 将预测概率和真实标签合并
    all_pred_prob = np.concatenate(all_pred_prob)
    pred_probsave = np.concatenate(all_pred_probsave) 
 

    # 保存路径
    save_path = '/data/tanqiao/result_predict_ecgshaoxing/pred_probsave.csv'

    # 确保保存路径的目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 保存为 CSV 文件
    np.savetxt(save_path, pred_probsave, delimiter=',')

 
    all_true_labels = np.concatenate(all_true_labels)

    # 将预测值转为二进制标签
    all_pred = (all_pred_prob > 0.5).astype(int)

 
    # 确保保存路径存在
    save_dir = "/data/tanqiao/result_predict_ecgshaoxing/"
    os.makedirs(save_dir, exist_ok=True)

    

    # 初始化列表来存储每个维度的指标
    auc_scores = []
    accuracy_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    specificity_scores = []
    auprc_scores = []





    # 计算混淆矩阵
    def compute_confusion_matrix(true_labels, pred_labels):
        cm = np.zeros((true_labels.shape[1], true_labels.shape[1]))
        for i in range(true_labels.shape[0]):
            true_class = np.argmax(true_labels[i])
            pred_class = np.argmax(pred_labels[i])
            cm[true_class, pred_class] += 1
        return cm

    # 为每个维度计算指标
    for i in range(all_pred.shape[1]):
        # 计算第i个维度的AUC分数
        auc = roc_auc_score(all_true_labels[:, i], all_pred_prob[:, i])
        auc_scores.append(auc)
        
        # 计算第i个维度的准确率
        accuracy = accuracy_score(all_true_labels[:, i], all_pred[:, i])
        accuracy_scores.append(accuracy)
        
        # 计算第i个维度的精确率
        precision = precision_score(all_true_labels[:, i], all_pred[:, i])
        precision_scores.append(precision)
        
        # 计算第i个维度的召回率
        recall = recall_score(all_true_labels[:, i], all_pred[:, i])
        recall_scores.append(recall)
        
        # 计算第i个维度的F1分数
        f1 = f1_score(all_true_labels[:, i], all_pred[:, i])
        f1_scores.append(f1)
        
        # 计算第i个维度的AUPRC
        auprc = average_precision_score(all_true_labels[:, i], all_pred_prob[:, i])
        auprc_scores.append(auprc)

        # 计算第i个维度的特异性
        cm = compute_confusion_matrix(all_true_labels, all_pred)
        TN = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        FP = np.sum(cm[:, i]) - cm[i, i]
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
        specificity_scores.append(specificity)

    # 计算宏平均指标
    macro_auc = np.mean(auc_scores)
    macro_accuracy = np.mean(accuracy_scores)
    macro_precision = np.mean(precision_scores)
    macro_recall = np.mean(recall_scores)
    macro_f1 = np.mean(f1_scores)
    macro_auprc = np.mean(auprc_scores)
    macro_specificity = np.mean(specificity_scores)

    # 输出每个类别的指标
    for i in range(all_pred.shape[1]):
        print(f'维度 {i} 的指标：')
        print(f'AUC分数：{auc_scores[i]:.4f}')
        print(f'准确率：{accuracy_scores[i]:.4f}')
        print(f'精确率：{precision_scores[i]:.4f}')
        print(f'召回率：{recall_scores[i]:.4f}')
        print(f'F1分数：{f1_scores[i]:.4f}')
        print(f'AUPRC：{auprc_scores[i]:.4f}')
        print(f'特异性：{specificity_scores[i]:.4f}')

    # 输出宏平均指标
    print("\n总体宏平均指标：")
    print(f'宏平均AUC分数：{macro_auc:.4f}')
    print(f'宏平均准确率：{macro_accuracy:.4f}')
    print(f'宏平均精确率：{macro_precision:.4f}')
    print(f'宏平均召回率：{macro_recall:.4f}')
    print(f'宏平均F1分数：{macro_f1:.4f}')
    print(f'宏平均AUPRC：{macro_auprc:.4f}')
    print(f'宏平均特异性：{macro_specificity:.4f}')



    # ================ 构建指标数据结构 ================
    # 收集类别指标
    # 修改类别遍历逻辑
    class_metrics = []
    for class_idx in range(len(label_map)):
        class_name = label_map[class_idx]
        metrics = {
            'class': class_name,  # 使用中文标签[6](@ref)
            'auc': auc_scores[class_idx],
            'accuracy': accuracy_scores[class_idx],
            'precision': precision_scores[class_idx],
            'recall': recall_scores[class_idx],
            'f1': f1_scores[class_idx],
            'specificity': specificity_scores[class_idx],
            'auprc': auprc_scores[class_idx]
        }
        class_metrics.append(metrics)
    

    # 收集总体指标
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



    # ================ 构建分类指标数据结构 ================
    # NEW: 创建包含所有类别指标的字典列表
    class_metrics = []
    for i in range(all_pred.shape[1]):
        metrics = {
            'class': i,
            'auc': auc_scores[i],
            'accuracy': accuracy_scores[i],
            'precision': precision_scores[i],
            'recall': recall_scores[i],
            'f1': f1_scores[i],
            'specificity': specificity_scores[i],
            'auprc': auprc_scores[i]
        }
        class_metrics.append(metrics)

 


    # ================ 绘制分类指标柱状图 ================
    # 创建绘图数据
    df_class = pd.DataFrame(class_metrics)
    df_macro = pd.DataFrame([macro_metrics])

    # ================ 构建可视化数据结构 ================
    # 创建分类指标DataFrame
    class_df = pd.DataFrame(class_metrics)
    # 创建宏平均指标Series
    macro_series = pd.Series(macro_metrics)

    # 设置可视化参数
    # plt.style.use('seaborn')  # 使用现代绘图风格
    colors = ['#4E79A7', '#F28E2B', '#E15759']  # 三色方案
    save_dir = "/data/tanqiao/result_predict_ecgshaoxing/"
    os.makedirs(save_dir, exist_ok=True)

    # NEW: 合并分类和总体指标
    df_combined = pd.concat([
        df_class.assign(metric_type='class'),
        pd.DataFrame([macro_metrics])
    ], ignore_index=True)

    # NEW: 保存组合数据
    df_combined.to_csv(
        os.path.join(save_dir, "combined_metrics.csv"),
        index=False,
        float_format='%.4f'
    )

    # 配置绘图参数
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })

 
    metrics = list(metrics.keys())
   



    def plot_single_metric(metric_name, class_data, macro_value):
   
        """绘制单个指标的类别对比图"""
        plt.figure(figsize=(10, 6), dpi=150)
        labels = [label_map[i] for i in range(len(label_map))]

        # 绘制类别指标柱状图
        bars = plt.bar(labels, class_data, color='#2ca02c', alpha=0.7)
        # bars = plt.bar(
        #     x=range(len(class_data)),
        #     height=class_data,
        #     color=colors[:len(class_data)],
        #     alpha=0.8,
        #     edgecolor='black'
        # )
        
        # 添加宏平均参考线
        plt.axhline(
            y=macro_value,
            color='#59A14F',
            linestyle='--',
            linewidth=2,
            label=f'Macro Avg ({macro_value:.2f})'
        )
        
        # 装饰元素
        plt.title(f'{metric_name.upper()} by Class', fontsize=14, pad=20)
        # plt.xticks(
        #     ticks=range(len(class_data)),
        #     labels=[f'Class {i}' for i in class_df['class']],
        #     fontsize=12
        # )
        plt.xticks(rotation=45, ha='right')  #
        plt.yticks(np.arange(0, 1.1, 0.1), fontsize=10)
        plt.ylim(0, 1.05)
        plt.grid(axis='y', alpha=0.3)
        
        # 添加数据标签
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2.,
                height + 0.02,
                f'{height:.2f}',
                ha='center',
                va='bottom',
                fontsize=11
            )
        
        # 保存图像
        plt.savefig(
            os.path.join(save_dir, f"{metric_name}_by_class.png"),
            bbox_inches='tight',
            facecolor='white'
        )
        plt.close()



    # ================ 遍历所有指标生成图像 ================
    metrics_to_plot = ['auc', 'accuracy', 'precision', 
                    'recall', 'f1', 'specificity', 'auprc']

    for metric in metrics_to_plot:
        # 提取数据
        class_values = class_df[metric].values
        macro_value = macro_series[metric]
        
        # 调用绘图函数
        plot_single_metric(metric, class_values, macro_value)

if __name__ == '__main__':
    opts, ds_init = get_args()
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)
    main(opts, ds_init)

