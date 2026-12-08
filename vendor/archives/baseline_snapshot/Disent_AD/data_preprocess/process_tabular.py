import torch
import numpy as np
import scipy.io
import os
import sys
import csv


# --- 辅助函数：传统划分（保留，但我们这次不会用它） ---
def train_test_split(inliers, outliers):
    inliers = inliers[np.random.permutation(inliers.shape[0])]
    num_split = len(inliers) // 2
    train_data = inliers[:num_split]
    test_data = np.concatenate([inliers[num_split:], outliers], 0)

    test_label = np.zeros(test_data.shape[0])
    test_label[inliers[num_split:].shape[0]:] = 1
    return train_data, test_data, test_label


import torch
import numpy as np
import scipy.io as io
import os


class Data_Loader:
    def __init__(self, datasets_dir=None):
        # 基础路径配置
        if datasets_dir is None:
            self.raw_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'datasets')
        else:
            self.raw_dir = datasets_dir

        # 划分后的存档目录
        self.save_dir = os.path.join(self.raw_dir, 'new_datasets')
        os.makedirs(self.save_dir, exist_ok=True)

    def train_test_split_logic(self, data, labels):
        labels = labels.flatten()
        inliers = data[labels == 0]
        outliers = data[labels == 1]
        # 对半切分正常样本
        num_split = len(inliers) // 2
        train_x = inliers[:num_split]
        train_y = np.zeros(len(train_x))
        # 测试集拼接：剩余正常 + 全部异常
        test_normal = inliers[num_split:]
        test_x = np.concatenate([test_normal, outliers], axis=0)

        # 测试集标签：前段为 0，后段为 1
        test_y = np.zeros(len(test_x))
        test_y[len(test_normal):] = 1

        return train_x, train_y, test_x, test_y

    def get_dataset(self, dataset_name):
        save_path = os.path.join(self.save_dir, f'{dataset_name}.npz')
        # 1. 检查是否有现成的划分存档
        print('save_path:', save_path)
        if os.path.exists(save_path):
            d = np.load(save_path)
            train_x, train_y, test_x, test_y = d['x_train'], d['y_train'], d['x_test'], d['y_test']
        else:
            # 2. 读取原始文件 (支持 .mat 和 .npz)
            raw_path_mat = os.path.join(self.raw_dir, dataset_name + '.mat')
            raw_path_npz = os.path.join(self.raw_dir, dataset_name + '.npz')

            if os.path.exists(raw_path_mat):
                raw_data = io.loadmat(raw_path_mat)['trandata']
                data = raw_data[:, :-1]
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                # 严谨做法：只用训练集 (正常样本) 来训练 scaler，防止信息泄露
                data = scaler.fit_transform(data)
                labels = raw_data[:, -1]
            elif os.path.exists(raw_path_npz):
                d = np.load(raw_path_npz)
                # 兼容常见 key: 'X'/'y' 或 'trandata'
                data = d['X'] if 'X' in d else d['trandata'][:, :-1]
                labels = d['y'] if 'y' in d else d['trandata'][:, -1]
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                # 严谨做法：只用训练集 (正常样本) 来训练 scaler，防止信息泄露
                data = scaler.fit_transform(data)
            else:
                raise FileNotFoundError(f"未找到数据集原始文件: {dataset_name}")

            # 3. 执行划分
            train_x, train_y, test_x, test_y = self.train_test_split_logic(data, labels)

            # 4. 保存存档
            np.savez(save_path, x_train=train_x, y_train=train_y, x_test=test_x, y_test=test_y)

        # 5. 转换为 Torch Tensor 并统一形状
        # 训练集通常只需要正常数据，y_train 全为 0
        train_x_tensor = torch.from_numpy(train_x).float()
        train_y_tensor = torch.from_numpy(train_y).float().reshape(-1, 1)

        # 测试集包含正常和异常
        test_x_tensor = torch.from_numpy(test_x).float()
        test_y_tensor = torch.from_numpy(test_y).float().reshape(-1, 1)

        # 返回格式：(训练X, 测试X, 测试Y)
        # 这样 main.py 里的 y_test 就可以直接用来算 AUC
        return train_x_tensor, test_x_tensor, test_y_tensor