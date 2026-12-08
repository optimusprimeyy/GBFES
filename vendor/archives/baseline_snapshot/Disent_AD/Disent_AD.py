import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time
import copy
from data_preprocess.load_dataset import DatasetBuilder
from network.dis_net import DisNet


def get_scores(model, test_loader, device):
    """
    仅用于在训练结束后提取测试集的异常分数。
    不计算 AUC，不处理标签，避免维度或样本数不匹配的问题。
    """
    model.eval()
    all_scores = []

    with torch.no_grad():
        for sample in test_loader:
            # 兼容字典格式输入
            data = sample['data'].to(device) if isinstance(sample, dict) else sample[0].to(device)

            # 获得模型输出的分数
            anomaly_score = model(data)

            # 移至 CPU 并转为 numpy 数组
            all_scores.append(anomaly_score.detach().cpu().numpy())

    # 将所有 batch 的分数高效拼接为一维数组
    return np.concatenate(all_scores).flatten()


def Disent_AD(train_x_tensor, test_x_tensor, test_y_tensor, config, device):
    """
    精简后的训练函数。
    输入: 划分好的训练数据、测试数据和测试标签 (Tensor)
    """
    # --- 参数解包 ---
    epochs = config.get('epochs', 200)
    lr = config.get('lr', 0.0001)
    batch_size = config.get('batch_size', 512)
    hidden_dim = config.get('hidden_dim', 512)
    n_attr = config.get('n_attr', 18)
    overlap = config.get('overlap', 9)
    norm = config.get('norm', 'none')

    # --- 健壮性检查 ---
    feature_dim = train_x_tensor.shape[1]
    n_attr = min(n_attr, feature_dim)
    overlap = max(0, min(overlap, n_attr - 1))

    # --- 数据准备 ---
    train_x_cpu = train_x_tensor.cpu()
    test_x_cpu = test_x_tensor.cpu()
    test_y_cpu = test_y_tensor.cpu()  # 虽然训练不直接用，但 DatasetBuilder 可能需要

    try:
        # 训练集：50% 正常数据
        train_dataset = DatasetBuilder(data=train_x_cpu, patch_size=n_attr, overlap=overlap, norm=norm)
        # 测试集：另 50% 正常数据 + 全部异常数据
        test_dataset = DatasetBuilder(data=test_x_cpu, patch_size=n_attr, overlap=overlap, norm=norm, label=test_y_cpu)
    except Exception as e:
        print(f"❌ Error building Dataset: {e}")
        return np.zeros(test_x_tensor.shape[0]), 0.0

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    # --- 模型初始化 ---
    model = DisNet(dim=hidden_dim, att_dim=n_attr).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_time = time.time()
    min_loss = np.inf
    best_model_state = None

    print("🚀 开始训练...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for sample in train_loader:
            data = sample['data'].to(device)

            recon_loss, dis_loss = model(data)
            loss = recon_loss + dis_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # 基于训练损耗保存最优模型状态
        if avg_loss < min_loss:
            best_model_state = copy.deepcopy(model.state_dict())
            min_loss = avg_loss

        # 仅打印 Loss，不进行测试以节省时间并避免报错
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1}/{epochs}: Avg Training Loss = {avg_loss:.6f}")

    end_time = time.time()
    total_time = end_time - start_time

    # --- 获取最终分数 ---
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 在测试集上获得分数，用于主程序后续计算 AUC
    final_scores = get_scores(model, test_loader, device)

    return final_scores, total_time