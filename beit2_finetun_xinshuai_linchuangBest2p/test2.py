import numpy as np

# 读取数据
x_train = np.load('/data/tanqiao/encoder_save/encoder_features_epoch_24.npy')
x_val = np.load('/data/tanqiao/encoder_save/encoder_val_epoch_49.npy')
# 读取数据
y_train = np.load('/data/ecg_model_data/ver3/numpy_data/ptb_numpy_data/y_train.npy')
y_val = np.load('/data/ecg_model_data/ver3/numpy_data/ptb_numpy_data/y_val.npy')

# 打印所有数据的形状
print(f"Shape of x_train: {x_train.shape}")
print(f"Shape of x_val: {x_val.shape}")
print(f"Shape of y_train: {y_train.shape}")
print(f"Shape of y_val: {y_val.shape}")

# # 打印前3条数据的形状
# for i in range(3):
#     print(f"Shape of entry {i+1}: {x_train[i].shape}")
#     print(f"Shape of entry {i+1}: {x_val[i].shape}")

# # 查看标签内容
# print("Label contents of the first 10 entries:")
# print(x_train[:1000])
# print(x_val[:1000])




# # 加载原始的npy文件
# data = np.load('/data/tanqiao/encoder_save/encoder_features_epoch_49.npy')

# # 去掉最后一个元素，得到新的形状
# data_resized = data[:-1]

# # 保存为新的npy文件
# np.save('/data/tanqiao/encoder_save/encoder_val_epoch_49.npy', data_resized)

# # 打印新的形状，确保正确
# print(data_resized.shape)
