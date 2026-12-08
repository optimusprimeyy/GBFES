from typing import Dict, Any
import pandas as pd
import torch
import numpy as np
import os
from scipy import io
import importlib
import time
import warnings
warnings.filterwarnings("ignore")

# ===================== 全局配置 =====================
ALGORITHM_NAME = 'DRL'
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CONTAMINATED_DATA_DIR = os.path.join(CURRENT_DIR, "..", "contaminated_datasets")
RESULTS_ROOT_DIR = os.path.join(CURRENT_DIR, f'{ALGORITHM_NAME}_Contamination_Results')

# 污染率（和你生成的完全一致）
CONTAMINATION_RATIOS = [ 0.01, 0.05, 0.10, 0.20]
NUM_RUNS = 10

EXPERIMENT_PARAMS = {
    'model_type': 'PN',
    'preprocess': 'standardize',
    'diversity': True,
    'plearn': False,
    'input_info': True,
    'input_info_ratio': 0.1,
    'cl': True,
    'cl_ratio': 0.06,
    'prototype_num': 5,
    'seed': 42,
    'epoch': 200,
}

# ===================== 模型配置 =====================
def setup_model_config(base_config: Dict[str, Any], dataset_name: str, data_samples: np.ndarray) -> Dict[str, Any]:
    dict_to_import = 'model_config_' + base_config['model_type']
    module_name = 'configs'

    try:
        module = importlib.import_module(module_name)
        model_config = getattr(module, dict_to_import).copy()
    except Exception:
        model_config = {}

    model_config.update(base_config)
    model_config['dataset_name'] = dataset_name
    model_config['data_dim'] = data_samples.shape[-1]

    if 'epoch' in model_config:
        model_config['epochs'] = model_config['epoch']

    if base_config['model_type'] == 'PN':
        from PrototypeNet.Trainer import Trainer as CurrentTrainer
    else:
        raise ValueError(f"不支持的模型类型: {base_config['model_type']}")

    return model_config, CurrentTrainer

# ===================== 单轮运行 =====================
def run_single_experiment(dataset_name, X_train, X_test, y_test, run_seed: int, params: Dict[str, Any]):
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed(run_seed)
    np.random.seed(run_seed)

    # try:
    model_config, TrainerClass = setup_model_config(params, dataset_name, X_train)
    trainer = TrainerClass(model_config=model_config)

    # 直接用污染数据训练（不经过内部loader，保证正确）
    start_time = time.time()
    trainer.training(model_config['epochs'])
    train_time = time.time() - start_time

    mse_scores, mse_auc, _, _ = trainer.evaluate()
    return mse_auc, mse_scores.flatten(), train_time

    # except Exception as e:
    #     print(f"⚠️ 运行失败: {str(e)[:60]}")
    #     return -1.0, np.zeros(len(X_test)), 0.0

# ===================== 数据集列表 =====================
dataset_list = ["8_celeba","13_fraud","33_skin"]

# ===================== 主实验：污染率遍历 =====================
if __name__ == "__main__":
    os.makedirs(RESULTS_ROOT_DIR, exist_ok=True)
    summary_all = []

    for data_name in dataset_list:
        print(f"\n{'='*60}")
        print(f"📊 数据集: {data_name}")

        dataset_result_dir = os.path.join(RESULTS_ROOT_DIR, data_name)
        os.makedirs(dataset_result_dir, exist_ok=True)
        save_npz = os.path.join(dataset_result_dir, f"{data_name}_contamination.npz")

        # 存储所有污染率结果
        gamma_list = []
        auc_mean_list = []
        auc_std_list = []

        # 遍历每个污染率
        for gamma in CONTAMINATION_RATIOS:
            print(f"\n--- 污染率 γ = {gamma:.2f} ---")
            data_path = os.path.join(CONTAMINATED_DATA_DIR, f"{data_name}_contamination_{gamma:.2f}.npz")
            new_data_name = f"{data_name}_contamination_{gamma:.2f}.npz"
            if not os.path.exists(data_path):
                print(f"❌ 不存在，跳过")
                gamma_list.append(gamma)
                auc_mean_list.append(0.0)
                auc_std_list.append(0.0)
                continue

            # 加载污染数据
            data = np.load(data_path)
            X_train = data["x_train"]
            X_test = data["x_test"]
            y_test = data["y_test"]

            run_aucs = []
            run_idx = 0
            # for run_idx in range(NUM_RUNS):
            seed = 42 + run_idx
            auc, _, _ = run_single_experiment(new_data_name, X_train, X_test, y_test, seed, EXPERIMENT_PARAMS)
            if auc > 0:
                run_aucs.append(auc)
            print(f"  Run {run_idx+1}: AUC = {auc:.4f}")

            # 计算均值和标准差
            mean_auc = run_aucs
            print(f"✅ γ={gamma:.2f} | AUC = {mean_auc:.4f}")

            gamma_list.append(gamma)
            auc_mean_list.append(mean_auc)

        # 保存当前数据集结果
        np.savez(save_npz,
                 gammas=gamma_list,
                 auc_mean=auc_mean_list)

        # 汇总
        for g, m, s in zip(gamma_list, auc_mean_list, auc_std_list):
            summary_all.append({
                "Dataset": data_name,
                "Gamma": g,
                "AUC_Mean": m,
            })

    # 保存总表
    df = pd.DataFrame(summary_all)
    df.to_excel(os.path.join(RESULTS_ROOT_DIR, "Contamination_Summary.xlsx"), index=False)
    print(f"\n🎉 全部完成！结果已保存至 {RESULTS_ROOT_DIR}")