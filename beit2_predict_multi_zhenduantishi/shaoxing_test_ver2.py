import torch
from torch.utils.data import DataLoader
from resnet import ResNet1D, MyDataset
from datahelper import loadSub
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score, average_precision_score
import numpy as np
from tqdm import tqdm

batch_size = 64

# 设置设备
device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")

# 加载模型
#model = torch.load('/data/ecg_model_train/shaoxing/best_model.pth', map_location=device)
#model = torch.load('/data/liaoll/resnet_result/shaoxing_result/weights/shaoxing_model.pth', map_location=device)
model = torch.load('/data/liaoll/resnet_result/shaoxing_result/weights/shaoxing_model_balanced.pth', map_location=device)
model.to(device)
model.eval()

# 加载数据
#defaultpath = '/data/liaoll/liu_gongkai_data/shaoxing_numpy_data/'
defaultpath = '/data/liaoll/liu_gongkai_data/shaoxing_numpy_data/balanced_shaoxing_numpy_data/'
X_test, Y_test = loadSub(data_filepath=defaultpath)
dataset_test = MyDataset(X_test, Y_test)
dataloader_test = DataLoader(dataset_test, batch_size=batch_size, drop_last=False)

# 推理过程
model.eval()
prog_iter_test = tqdm(dataloader_test, desc="Testing", leave=False)
all_pred_prob = []
all_true_labels = []

with torch.no_grad():
    for batch_idx, batch in enumerate(prog_iter_test):
        input_x, input_y = tuple(t.to(device) for t in batch)
        pred = model(input_x)
        all_pred_prob.append(pred.cpu().data.numpy())
        all_true_labels.append(input_y.cpu().data.numpy())

# 将预测概率和真实标签合并
all_pred_prob = np.concatenate(all_pred_prob)
all_true_labels = np.concatenate(all_true_labels)

# 将预测值转为二进制标签
all_pred = (all_pred_prob > 0.5).astype(int)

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
