import os
import csv
import numpy as np
import pandas as pd
from scipy import io
import torch
from torch.utils.data import Dataset
import sklearn.preprocessing


class CsvDataset(Dataset):
    def __init__(self, dataset_name: str, data_dim: int, data_dir: str, preprocess: str, model_config, mode: str = 'train'):
        super(CsvDataset, self).__init__()
        x = []
        labels = []
        path = os.path.join(data_dir, dataset_name+'.csv')
        with (open(path, 'r')) as data_from:
            csv_reader = csv.reader(data_from)
            for i in csv_reader:
                x.append(i[0:data_dim])
                labels.append(i[data_dim])

        for i in range(len(x)):
            for j in range(data_dim):
                x[i][j] = float(x[i][j])
        for i in range(len(labels)):
            labels[i] = float(labels[i])

        data = np.array(x)
        target = np.array(labels)

        inlier_indices = np.where(target == 0)[0]
        outlier_inices = np.where(target == 1)[0]
        train_data, train_label, test_data, test_label = train_test_split(data[inlier_indices], data[outlier_inices], model_config)

        if preprocess == 'standard':
            processor = sklearn.preprocessing.StandardScaler().fit(train_data)
        elif preprocess == 'minmax':
            processor = sklearn.preprocessing.MinMaxScaler().fit(train_data)
        elif preprocess == 'quantile':
            processor = sklearn.preprocessing.QuantileTransformer().fit(train_data)
        elif preprocess == 'none':
            processor = sklearn.preprocessing.FunctionTransformer().fit(train_data)
        train_data = processor.transform(train_data)
        test_data = processor.transform(test_data)

        if mode == 'train':
            self.data = torch.Tensor(train_data)
            self.targets = torch.Tensor(train_label)
        else:
            self.data = torch.Tensor(test_data)
            self.targets = torch.Tensor(test_label)
        print(len(self.data))

    def __getitem__(self, item):
        return self.data[item], self.targets[item]

    def __len__(self):
        return len(self.data)


class MatDataset(Dataset):
    def __init__(self, dataset_name: str, data_dim: int, data_dir: str, preprocess: str, model_config, mode: str = 'train'):
        super(MatDataset, self).__init__()

        # save_dir = os.path.join('..', '..', 'datasets', 'new_datasets')
        save_dir = os.path.join('..', 'contaminated_datasets')

        save_path = os.path.join(save_dir, f'{dataset_name}')

        # 检查文件是否已经存在
        if os.path.exists(save_path):
            print(f"--- 载入已有数据集存档: {save_path} ---")
            loaded_data = np.load(save_path)
            train_data = loaded_data['x_train']
            train_label = loaded_data['y_train']
            test_data = loaded_data['x_test']
            test_label = loaded_data['y_test']
        else:
            print(f"--- 未发现存档，正在从原始文件处理: {dataset_name} ---")

            # 3. 确定原始文件的路径（支持 .mat 或 .npz）
            raw_path_mat = os.path.join(save_dir, dataset_name + '.mat')
            raw_path_npz = os.path.join(save_dir, dataset_name )

            if os.path.exists(raw_path_npz):
                # 读取原始 .npz
                data_dict = np.load(raw_path_npz)
                data = data_dict['X']
                # 使用 astype(int) 确保标签是整数，防止索引报错
                labels = data_dict['y'].astype(int).reshape(-1)
            elif os.path.exists(raw_path_mat):
                # 读取原始 .mat
                samples_mat = io.loadmat(raw_path_mat)
                data = samples_mat['trandata'][:, :-1]
                labels = samples_mat['trandata'][:, -1].astype(int)
                # data = samples_mat['X']
                # 使用 astype(int) 确保标签是整数，防止索引报错
                # labels = samples_mat['y'].astype(int).reshape(-1)
            else:
                print('path', raw_path_mat, 'not exist')
                print('path', raw_path_npz, 'not exist')
            # 4. 提取正常样本和异常样本
            inliers = data[labels == 0]
            outliers = data[labels == 1]

            # 这里的 train_test_split 是你之前定义的函数
            train_data, train_label, test_data, test_label = train_test_split(inliers, outliers)

            scaler = sklearn.preprocessing.StandardScaler()
            train_data = scaler.fit_transform(train_data)
            test_data = scaler.transform(test_data)
            # 确保保存目录存在
            os.makedirs(save_dir, exist_ok=True)
            # 保存到本地
            np.savez(save_path,
                     x_train=train_data, y_train=train_label,
                     x_test=test_data, y_test=test_label)
        # if preprocess == 'minmax':
        #     from sklearn.preprocessing import MinMaxScaler
        #     scaler = MinMaxScaler()
        #     # 注意：只能用训练集 fit，防止信息泄露
        #     train_data = scaler.fit_transform(train_data)
        #     test_data = scaler.transform(test_data)
        # elif preprocess == 'standardize':
        #     print('standardize')
        #     from sklearn.preprocessing import StandardScaler
        #     scaler = StandardScaler()
        #     train_data = scaler.fit_transform(train_data)
        #     test_data = scaler.transform(test_data)
        if mode == 'train':
            self.data = torch.Tensor(train_data)
            self.targets =torch.Tensor(train_label)
        else:
            self.data = torch.Tensor(test_data)
            self.targets = torch.Tensor(test_label)

    def __getitem__(self, item):
        return self.data[item], self.targets[item]

    def __len__(self):
        return len(self.data)

def train_test_split(inliers, outliers):
    num_split = len(inliers) // 2
    train_data = inliers[:num_split]
    train_label = np.zeros(num_split)
    test_data = np.concatenate([inliers[num_split:], outliers], 0)
    test_label = np.zeros(test_data.shape[0])
    test_label[(len(inliers) - num_split):] = 1
    return train_data, train_label, test_data, test_label
