


# log文件的存储地址为：/data/tanqiao/results/log.txt
# 存储格式如下：
# {"train_lr": 0.0009750911300121507, "train_min_lr": 0.0009750911300121507, "train_mlm_acc_1": 0.7187810336288653, 
# "train_mlm_acc_2": 0.7188007053334703, "train_loss_1": 1.1411313219109045, "train_loss_2": 1.1409085723552628, 
# "train_loss": 2.2820398843722787, "train_loss_scale": 16384.0, "train_weight_decay": 0.05000000000000016, 
# "train_grad_norm": 2.1825801638456492, "epoch": 6, "n_parameters": 99885400}

# 请写一段python程序，分别绘制rain_mlm_acc_1与rain_mlm_acc_2随着epoch的变化规律；
# 绘制train_loss_1，train_loss_2，train_loss随着epoch的变化规律；

import json
import matplotlib.pyplot as plt

# 定义日志文件路径
log_file_path = '/data/szyl/result/ecg_pre_p64/log.txt'

# 初始化列表来存储数据
epochs = []
train_mlm_acc_1 = []
train_mlm_acc_2 = []
train_loss_1 = []
train_loss_2 = []
train_loss = []

# 读取日志文件中的数据
with open(log_file_path, 'r') as f:
    for line in f:
        data = json.loads(line.strip())
        epochs.append(data['epoch'])
        train_mlm_acc_1.append(data['train_mlm_acc_1'])
        train_mlm_acc_2.append(data['train_mlm_acc_2'])
        train_loss_1.append(data['train_loss_1'])
        train_loss_2.append(data['train_loss_2'])
        train_loss.append(data['train_loss'])

# 绘制 train_mlm_acc_1 与 train_mlm_acc_2 随 epoch 变化的图
plt.figure(figsize=(12, 6))
plt.plot(epochs, train_mlm_acc_1, label='train_mlm_acc_1')
plt.plot(epochs, train_mlm_acc_2, label='train_mlm_acc_2')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('train_mlm_acc_1 and train_mlm_acc_2 over Epochs')
plt.legend()
plt.grid(True)
plt.savefig('/data/szyl/result/ecg_pre_p64/train_mlm_acc_8192_E799_B80.png')  # 保存图像
plt.show()

 


# 绘制 train_loss_1, train_loss_2, train_loss 随 epoch 变化的图
plt.figure(figsize=(12, 6))
plt.plot(epochs, train_loss_1, label='train_loss_1')
plt.plot(epochs, train_loss_2, label='train_loss_2')
plt.plot(epochs, train_loss, label='train_loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('train_loss_1, train_loss_2, and train_loss over Epochs')
plt.legend()
plt.grid(True)
plt.savefig('/data/szyl/result/ecg_pre_p64/train_loss_8192_E799_B80.png')  # 保存图像
plt.show()


 
 


