



import os
import json
import matplotlib.pyplot as plt

# 文件路径
file_path = '/data/tanqiao/results_finetun_ptb/log.txt'
output_dir = '/data/tanqiao/results_finetun_ptb/img/'

# 修复 JSON 内容
def fix_invalid_json(filepath):
    with open(filepath, 'r') as file:
        content = file.read()
    
    # 替换 Infinity 和 NaN 为合法的 JSON 值
    content_fixed = content.replace("Infinity", "1e10").replace("-Infinity", "-1e10").replace("NaN", "null")
    
    return json.loads(content_fixed)

os.makedirs(output_dir, exist_ok=True)

# 尝试解析日志文件
try:
    data = fix_invalid_json(file_path)
    print("Parsed data:", data)
except json.JSONDecodeError as e:
    print(f"Error decoding JSON: {e}")

# 解析日志文件
train_loss, train_class_acc, test_loss, test_acc1, epochs = [], [], [], [], []
with open(file_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        train_loss.append(float(data["train_loss"]))
        train_class_acc.append(float(data["train_class_acc"]))
        test_loss.append(float(data["test_loss"]))
        test_acc1.append(float(data["test_acc1"]))
        epochs.append(int(data["epoch"]))

# 仅保留前200个 epoch
max_epochs = 200
train_loss = train_loss[:max_epochs]
train_class_acc = train_class_acc[:max_epochs]
test_loss = test_loss[:max_epochs]
test_acc1 = test_acc1[:max_epochs]
epochs = epochs[:max_epochs]

# 绘制图像
def plot_and_save(x, y, xlabel, ylabel, title, filename):
    plt.figure()
    plt.plot(x, y, linestyle='-', color='b')  # 使用线表示
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, filename), dpi=300, transparent=False)
    plt.close()

# 绘制并保存每个图像
plot_and_save(epochs, train_loss, "Epoch", "Train Loss", "Train Loss vs. Epoch", "train_loss_vs_epoch.png")
plot_and_save(epochs, train_class_acc, "Epoch", "Train Class Accuracy", "Train Class Accuracy vs. Epoch", "train_class_acc_vs_epoch.png")
plot_and_save(epochs, test_loss, "Epoch", "Test Loss", "Test Loss vs. Epoch", "test_loss_vs_epoch.png")
plot_and_save(epochs, test_acc1, "Epoch", "Test Accuracy", "Test Accuracy vs. Epoch", "test_acc1_vs_epoch.png")
