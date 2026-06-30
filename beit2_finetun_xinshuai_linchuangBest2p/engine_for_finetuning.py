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
import math
import sys
from typing import Iterable, Optional

import torch
import torch.nn as nn

from timm.data import Mixup
from timm.utils import accuracy, ModelEma
from sklearn.metrics import classification_report, confusion_matrix

import utils
import numpy as np
from sklearn import metrics
from tensorboardX import SummaryWriter
writer = SummaryWriter('/data/szyl/result/results_finetun_xinshuailinchuangp0/')

def train_class_batch(model, samples, target, criterion):
    outputs = model(samples)
    target = target.to(torch.int64)
    loss = criterion(outputs, target)
    return loss, outputs


def get_loss_scale_for_deepspeed(model):
    optimizer = model.optimizer
    return optimizer.loss_scale if hasattr(optimizer, "loss_scale") else optimizer.cur_scale


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None, log_writer=None,
                    start_steps=None, lr_schedule_values=None, wd_schedule_values=None,
                    num_training_steps_per_epoch=None, update_freq=None):
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    if loss_scaler is None:
        model.zero_grad()
        model.micro_steps = 0
    else:
        optimizer.zero_grad()

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue
        it = start_steps + step  # global training iteration
        # Update LR & WD for the first acc
        if lr_schedule_values is not None or wd_schedule_values is not None and data_iter_step % update_freq == 0:
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    param_group["lr"] = lr_schedule_values[it] * param_group.get("lr_scale", 1.0)
                if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_schedule_values[it]

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if loss_scaler is None:
            samples = samples.half()
            loss, output = train_class_batch(
                model, samples, targets, criterion)
            # print("output111:",output.shape)
        else:
            with torch.cuda.amp.autocast():
                loss, output = train_class_batch(
                    model, samples, targets, criterion)
                # print("output222:",output.shape)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        if loss_scaler is None:
            loss /= update_freq
            model.backward(loss)
            model.step()

            if (data_iter_step + 1) % update_freq == 0:
                # model.zero_grad()
                # Deepspeed will call step() & model.zero_grad() automatic
                if model_ema is not None:
                    model_ema.update(model)
            grad_norm = None
            loss_scale_value = get_loss_scale_for_deepspeed(model)
        else:
            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= update_freq
            grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
                                    parameters=model.parameters(), create_graph=is_second_order,
                                    update_grad=(data_iter_step + 1) % update_freq == 0)
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
            loss_scale_value = loss_scaler.state_dict()["scale"]

        torch.cuda.synchronize()

        if mixup_fn is None:
            class_acc = (output.max(-1)[-1] == targets).float().mean()
            # print("output333:",output.max(-1)[-1].shape)  #torch.Size([128])  
        else:
            class_acc = None
        metric_logger.update(loss=loss_value)
        metric_logger.update(class_acc=class_acc)
        metric_logger.update(loss_scale=loss_scale_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        metric_logger.update(grad_norm=grad_norm)

        if log_writer is not None:
            log_writer.update(loss=loss_value, head="loss")
            log_writer.update(class_acc=class_acc, head="loss")
            log_writer.update(loss_scale=loss_scale_value, head="opt")
            log_writer.update(lr=max_lr, head="opt")
            log_writer.update(min_lr=min_lr, head="opt")
            log_writer.update(weight_decay=weight_decay_value, head="opt")
            log_writer.update(grad_norm=grad_norm, head="opt")

            log_writer.set_step()

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}



 

# @torch.no_grad()
# def evaluate(data_loader, model, device):
#     criterion = torch.nn.CrossEntropyLoss()

#     metric_logger = utils.MetricLogger(delimiter="  ")
#     header = 'Test:'

#     # switch to evaluation mode
#     model.eval()

#     all_pred = []
#     all_labels = []
#     all_pred_prob = []

#     for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
#         images = batch[0]
#         target = batch[-1]
#         images = images.to(device, non_blocking=True)
#         target = target.to(device, non_blocking=True)

#         # compute output
#         with torch.cuda.amp.autocast():
#             output = model(images)
#             target = target.to(torch.int64)
#             loss = criterion(output, target)
            
#             # Store predictions and labels
#             pred_prob = torch.nn.functional.softmax(output, dim=1).cpu().data.numpy()
#             pred = output.argmax(dim=1).cpu().data.numpy()

#             all_pred.append(pred)
#             all_labels.append(target.cpu().data.numpy())
#             all_pred_prob.append(pred_prob)

#         # Acc1, Acc2
#         acc1, acc2 = accuracy(output, target, topk=(1, 2))

#         batch_size = images.shape[0]
#         metric_logger.update(loss=loss.item())
#         metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
#         metric_logger.meters['acc5'].update(acc2.item(), n=batch_size)
    
#     # Flatten lists to compute metrics across all batches
#     all_pred = np.concatenate(all_pred, axis=0)
#     all_labels = np.concatenate(all_labels, axis=0)
#     all_pred_prob = np.concatenate(all_pred_prob, axis=0)

#     # F1-macro score
#     f1ma = metrics.f1_score(all_labels, all_pred, average='macro')
#     print(f"F1-macro: {f1ma:.8f}")

#     # AUC score
#     labels_onehot = np.eye(5)[all_labels]  # assuming 5 classes
#     aucma = metrics.roc_auc_score(labels_onehot, all_pred_prob, average='macro', multi_class='ovo')
#     print(f"AUC-macro: {aucma:.8f}")

#     # Classification report and confusion matrix
#     tmp_report = metrics.classification_report(all_labels, all_pred, output_dict=True)
#     print("Classification report:\n", tmp_report)

#     # Confusion matrix
#     print("Confusion matrix:")
#     print(metrics.confusion_matrix(all_labels, all_pred))

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     print('* Acc@1 {top1.global_avg:.3f} Acc@2 {top2.global_avg:.3f} loss {losses.global_avg:.3f}'
#           .format(top1=metric_logger.acc1, top2=metric_logger.acc5, losses=metric_logger.loss))

#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

# from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
# import torch
# import matplotlib.pyplot as plt
# import numpy as np
# import seaborn as sns
# import matplotlib.font_manager as fm
# from sklearn.preprocessing import label_binarize
# from sklearn import metrics

# class FocalLoss(nn.Module):
#     def __init__(self, alpha=1, gamma=2):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.ce_loss = nn.CrossEntropyLoss(reduction='none')

#     def forward(self, inputs, targets):
#         ce_loss = self.ce_loss(inputs, targets)
#         pt = torch.exp(-ce_loss)
#         focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
#         return focal_loss.mean()

# @torch.no_grad()
# def evaluate(data_loader, model, device):

#     label_map = {
#         0: "NORM 心电图正常", 1: "CD 传导干扰"
#     }

#     font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
#     prop = fm.FontProperties(fname=font_path)
#     plt.rcParams['font.family'] = prop.get_name()
#     plt.rcParams['axes.unicode_minus'] = False

#     criterion = FocalLoss(alpha=1, gamma=2)  # Use Focal Loss
#     metric_logger = utils.MetricLogger(delimiter="  ")
#     header = 'Test:'

#     model.eval()

#     all_pred = []
#     all_labels = []
#     all_pred_prob = []

#     for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
#         images = batch[0]
#         target = batch[-1]
#         images = images.to(device, non_blocking=True)
#         target = target.to(device, non_blocking=True)

#         with torch.cuda.amp.autocast():
#             output = model(images)
#             target = target.to(torch.int64)
#             loss = criterion(output, target)

#             pred_prob = torch.nn.functional.softmax(output, dim=1).cpu().data.numpy()
#             pred = output.argmax(dim=1).cpu().data.numpy()

#             all_pred.append(pred)
#             all_labels.append(target.cpu().data.numpy())
#             all_pred_prob.append(pred_prob)

#         acc1, acc2 = accuracy(output, target, topk=(1, 2))
#         batch_size = images.shape[0]
#         metric_logger.update(loss=loss.item())
#         metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
#         metric_logger.meters['acc5'].update(acc2.item(), n=batch_size)

#     all_pred = np.concatenate(all_pred, axis=0)
#     all_labels = np.concatenate(all_labels, axis=0)
#     all_pred_prob = np.concatenate(all_pred_prob, axis=0)

#     # 使用 zero_division 参数来处理 undefined precision 错误
#     tmp_report = classification_report(all_labels, all_pred, output_dict=True, zero_division=0)
#     print("Classification report:\n", tmp_report)

#     # 计算 AUROC (Area Under ROC Curve) for binary classification
#     auroc = roc_auc_score(all_labels, all_pred_prob[:, 1], average='macro')
#     print(f"AUROC (Macro): {auroc:.8f}")

#     # 计算 AUPRC (Area Under Precision-Recall Curve)
#     auprc = average_precision_score(all_labels, all_pred_prob[:, 1], average='macro')
#     print(f"AUPRC (Macro): {auprc:.8f}")

#     # Confusion Matrix
#     conf_matrix = metrics.confusion_matrix(all_labels, all_pred)
#     print("Confusion matrix:")
#     print(conf_matrix)

#     # 绘制 Confusion Matrix 图像
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=list(label_map.values()), yticklabels=list(label_map.values()))
#     plt.xlabel('Predicted labels')
#     plt.ylabel('True labels')
#     plt.title('Confusion Matrix')
#     plt.tight_layout()
#     plt.savefig('/data/tanqiao/results_finetun_ptb_linchuang/confusion_matrix.png')  
#     plt.close()

#     # 绘制 Precision, Recall, F1-Score 柱状图
#     precision = []
#     recall = []
#     f1_score = []
#     for i in range(len(label_map)):
#         precision.append(tmp_report[str(i)]['precision'])
#         recall.append(tmp_report[str(i)]['recall'])
#         f1_score.append(tmp_report[str(i)]['f1-score'])

#     x_labels = [label_map[i] for i in range(len(label_map))]
#     width = 0.2
#     x = np.arange(len(label_map))  

#     fig, ax = plt.subplots(figsize=(10, 6))

#     ax.bar(x - width, precision, width, label='Precision', color='skyblue')
#     ax.bar(x, recall, width, label='Recall', color='lightgreen')
#     ax.bar(x + width, f1_score, width, label='F1-Score', color='salmon')

#     ax.set_xlabel('类别', fontsize=12)
#     ax.set_ylabel('分数', fontsize=12)
#     ax.set_title('Precision, Recall, F1-Score per Category', fontsize=14)
#     ax.set_xticks(x)
#     ax.set_xticklabels(x_labels, rotation=45, fontsize=10)
#     ax.legend()

#     plt.tight_layout()
#     plt.savefig('/data/tanqiao/results_finetun_ptb_linchuang/precision_recall_f1.png')
#     plt.close()

#     metric_logger.synchronize_between_processes()
#     print('* Acc@1 {top1.global_avg:.3f} Acc@2 {top2.global_avg:.3f} loss {losses.global_avg:.3f}'
#           .format(top1=metric_logger.acc1, top2=metric_logger.acc5, losses=metric_logger.loss))

#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import matplotlib.font_manager as fm
from sklearn.preprocessing import label_binarize
from sklearn import metrics

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

@torch.no_grad()
def evaluate(data_loader, model, device):

 

    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.family'] = prop.get_name()
    plt.rcParams['axes.unicode_minus'] = False

    criterion = FocalLoss(alpha=1, gamma=2)  # Use Focal Loss
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()

    all_pred = []
    all_labels = []
    all_pred_prob = []

    for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        images = batch[0]
        target = batch[-1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            output = model(images)
            target = target.to(torch.int64)
            loss = criterion(output, target)

            pred_prob = torch.nn.functional.softmax(output, dim=1).cpu().data.numpy()
            pred = output.argmax(dim=1).cpu().data.numpy()

            all_pred.append(pred)
            all_labels.append(target.cpu().data.numpy())
            all_pred_prob.append(pred_prob)

        acc1, acc2 = accuracy(output, target, topk=(1, 2))
        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc2.item(), n=batch_size)

    all_pred = np.concatenate(all_pred, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_pred_prob = np.concatenate(all_pred_prob, axis=0)

    # 使用 zero_division 参数来处理 undefined precision 错误
    tmp_report = classification_report(all_labels, all_pred, output_dict=True, zero_division=0)
    print("Classification report:\n", tmp_report)

    # 计算 AUROC (Area Under ROC Curve) for binary classification
    auroc = roc_auc_score(all_labels, all_pred_prob[:, 1], average='macro')
    print(f"AUROC (Macro): {auroc:.8f}")

    # 计算 AUPRC (Area Under Precision-Recall Curve)
    auprc = average_precision_score(all_labels, all_pred_prob[:, 1], average='macro')
    print(f"AUPRC (Macro): {auprc:.8f}")

    # Confusion Matrix
    conf_matrix = metrics.confusion_matrix(all_labels, all_pred)
    print("Confusion matrix:")
    print(conf_matrix)

    # Update metric logger
    metric_logger.meters['auroc'].update(auroc)
    metric_logger.meters['auprc'].update(auprc)


    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@2 {top2.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top2=metric_logger.acc5, losses=metric_logger.loss))

    return {
        k: meter.global_avg for k, meter in metric_logger.meters.items()}

