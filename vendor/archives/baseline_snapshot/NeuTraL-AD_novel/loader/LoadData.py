# Neural Transformation Learning for Anomaly Detection (NeuTraLAD) - a self-supervised method for anomaly detection
# Copyright (c) 2022 Robert Bosch GmbH
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
import os

from .utils import *
from .LoadTabular import *
import torch
import torchvision.datasets as dataset
from sklearn.preprocessing import StandardScaler
def CIFAR10_feat(normal_class,path):
    trainset = torch.load(path+'trainset_2048.pt')
    train_data,train_targets = trainset
    testset = torch.load(path+'testset_2048.pt')
    test_data,test_targets = testset
    test_labels = np.ones_like(test_targets)
    test_labels[test_targets==normal_class]=0
    
    train_clean = train_data[train_targets==normal_class]
    train_labels = np.zeros(train_clean.shape[0])

    return train_clean,train_labels,test_data,test_labels

def FMNIST_Dataset(normal_class,path):
    trainset = dataset.FashionMNIST(path, train=True, download=True)
    train_data = np.array(trainset.data)
    train_targets = np.array(trainset.targets)

    testset = dataset.FashionMNIST(path, train=False, download=True)
    test_data = np.array(testset.data)
    test_targets = np.array(testset.targets)
    test_labels = np.ones_like(test_targets)
    test_labels[test_targets==normal_class]=0
    train_clean = train_data[np.where(train_targets == normal_class)]

    train_clean = norm_data(np.asarray(train_clean, dtype='float32'))
    test_data = norm_data(np.asarray(test_data, dtype='float32'))
    train_clean = train_clean[:,np.newaxis]
    test_data = test_data[:,np.newaxis]
    train_labels = np.zeros(train_clean.shape[0])

    return train_clean,train_labels,test_data,test_labels


def split_in_out(train_label, test_label, cls, cls_type):
    if type(cls) is not list:
        cls = [cls]
    labels = np.unique(train_label)

    if cls_type == 'normal':
        train_idx = np.zeros(train_label.shape[0])
        testin_idx = np.zeros(test_label.shape[0])

        for i in cls:
            train_idx = train_idx + (train_label == labels[i]).astype(np.int)
            testin_idx = testin_idx + (test_label == labels[i]).astype(np.int)

    elif cls_type=='abnormal':
        train_idx = np.ones(train_label.shape[0])
        testin_idx = np.ones(test_label.shape[0])

        for i in cls:
            train_idx = train_idx * (train_label != labels[i]).astype(np.int)
            testin_idx = testin_idx * (test_label != labels[i]).astype(np.int)

    train_idx[train_idx > 0] = 1
    testin_idx[testin_idx > 0] = 1

    y_train = np.ones(train_label.shape[0])
    y_train[train_idx==1] = 0
    y_test = np.ones(test_label.shape[0])
    y_test[testin_idx==1] = 0

    return y_train, y_test

def load_data(dataset_name,cls,cls_type):
    raw_dir = os.path.join('..', '..', 'datasets' )
    save_dir = os.path.join('..', '..','datasets', 'new_datasets')
    save_path = os.path.join(save_dir, f'{dataset_name}.npz')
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
        raw_path_mat = os.path.join(raw_dir, dataset_name + '.mat')
        raw_path_npz = os.path.join(raw_dir, dataset_name + '.npz')

        if os.path.exists(raw_path_npz):
            # 读取原始 .npz
            data_dict = np.load(raw_path_npz)
            data = data_dict['X']
            # 使用 astype(int) 确保标签是整数，防止索引报错\
            labels = data_dict['y'].astype(int).reshape(-1)
        elif os.path.exists(raw_path_mat):
            # 读取原始 .mat
            samples_mat = io.loadmat(raw_path_mat)
            data = samples_mat['trandata'][:, :-1]
            labels = samples_mat['trandata'][:, -1].astype(int)
        else:
            print('path', raw_path_mat, 'not exist')
            print('path', raw_path_npz, 'not exist')
        # 4. 提取正常样本和异常样本
        inliers = data[labels == 0]
        outliers = data[labels == 1]

        # 这里的 train_test_split 是你之前定义的函数
        train_data, train_label, test_data, test_label = train_test_split(inliers, outliers)
        scaler = StandardScaler()
        train_data = scaler.fit_transform(train_data)
        test_data = scaler.transform(test_data)
        save_dir = os.path.join('..', '..', 'datasets', 'new_datasets')
        save_path = os.path.join(save_dir, f'{dataset_name}.npz')
        # 确保保存目录存在
        os.makedirs(save_dir, exist_ok=True)
        # 保存到本地
        np.savez(save_path,
                 x_train=train_data, y_train=train_label,
                 x_test=test_data, y_test=test_label)

    trainset = CustomDataset(train_data,train_label)
    testset = CustomDataset(test_data,test_label)
    return [trainset,testset,testset]

