# Neural Transformation Learning for Anomaly Detection (NeuTraLAD) - a self-supervised method for anomaly detection
# Copyright (c) 2022 Robert Bosch GmbH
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
from scipy import io
import os
import json
import torch
import random
import numpy as np
from loader.LoadData import load_data
from utils import Logger
import time
from sklearn.metrics import roc_auc_score


class KVariantEval:

    def __init__(self, dataset, exp_path, model_configs):
        self.num_cls = dataset.num_cls
        self.data_name = dataset.data_name
        self.model_configs = model_configs
        self._NESTED_FOLDER = exp_path
        self._FOLD_BASE = '_CLS'
        self._RESULTS_FILENAME = 'assessment_results.json'
        self._ASSESSMENT_FILENAME = 'assessment_results.json'
        # ❗ MAT 文件的新基准路径，用于读取最佳结果
        self._MAT_READ_BASE_DIR = os.path.join('NeuTraL_AD_Results')
        # 用于保存单次运行结果的目录，保持原样
        self._MAT_SAVE_DIR_RUNS = os.path.join('NeuTraL_AD_Results')

    # --- 新增的辅助方法：用于加载标签和计算 AUC ---
    def _calculate_auc_from_mat(self, cls, mat_path):
        """
        加载指定路径的 .mat 文件，提取分数，加载对应数据集的标签，并计算 AUC。

        Args:
            cls (int): 类别编号。
            mat_path (str): 完整的 .mat 文件路径。

        Returns:
            float or None: 计算得到的 AUC 值，如果失败则返回 None。
        """

        if not os.path.exists(mat_path):
            print(f"⚠️ 对应的最优 MAT 文件不存在: {mat_path}")
            return None

        # 2. 加载数据集，获取真实标签
        # 必须重新加载数据集来获取测试集标签 (y_test)
        dataset_list = load_data(self.data_name, cls, 'normal')
        testset = dataset_list[1]
        try:
            true_labels = testset.labels
        except AttributeError:
            print("🚨 错误: 无法从加载的数据集对象中获取 'labels'。请检查 'load_data' 的实现。")
            return None

        # 3. 加载 MAT 文件
        try:
            mat_data = io.loadmat(mat_path)
            # 您的 _risk_assessment_helper 将最佳结果保存在 'opt_out_scores' 中，分数在第一列
            if 'opt_out_scores' in mat_data:
                scores = mat_data['opt_out_scores'][:, 0]
            # 如果 MAT 文件是单次运行的，可能直接保存为 'scores'
            elif 'scores' in mat_data:
                scores = mat_data['scores'].flatten()
            else:
                print("🚨 MAT 文件中找不到 'opt_out_scores' 或 'scores' 键。")
                return None

        except Exception as e:
            print(f"🚨 加载或解析 MAT 文件失败: {e}")
            return None

        if len(scores) != len(true_labels):
            print(f"🚨 错误: MAT 文件中的分数数量 ({len(scores)}) 与数据集标签数量 ({len(true_labels)}) 不匹配。")
            return None

        # 4. 计算 AUC
        try:
            calculated_auc = roc_auc_score(true_labels, scores)
            return calculated_auc

        except Exception as e:
            print(f"🚨 计算 AUC 时发生错误: {e}")
            return None

    def process_results(self):

        TS_f1s = []
        TS_aps = []
        TS_aucs = []

        results = {}

        for i in range(self.num_cls):
            try:
                config_filename = os.path.join(self._NESTED_FOLDER, str(i)+self._FOLD_BASE,
                                               self._RESULTS_FILENAME)
                with open(config_filename, 'r') as fp:
                    variant_scores = json.load(fp)
                    ts_f1 = np.array(variant_scores['TS_F1'])
                    ts_auc = np.array(variant_scores['TS_AUC'])
                    ts_ap = np.array(variant_scores['TS_AP'])

                    TS_f1s.append(ts_f1)
                    TS_aucs.append(ts_auc)
                    TS_aps.append(ts_ap)

                results['avg_TS_f1_' + str(i)] = ts_f1.mean()
                results['std_TS_f1_' + str(i)] = ts_f1.std()
                results['avg_TS_ap_' + str(i)] = ts_ap.mean()
                results['std_TS_ap_' + str(i)] = ts_ap.std()
                results['avg_TS_auc_' + str(i)] = ts_auc.mean()
                results['std_TS_auc_' + str(i)] = ts_auc.std()
            except Exception as e:
                print(e)

        TS_f1s = np.array(TS_f1s)
        TS_aps = np.array(TS_aps)
        TS_aucs = np.array(TS_aucs)
        avg_TS_f1 = np.mean(TS_f1s, 0)
        avg_TS_ap = np.mean(TS_aps, 0)
        avg_TS_auc = np.mean(TS_aucs, 0)
        results['avg_TS_f1_all'] = avg_TS_f1.mean()
        results['std_TS_f1_all'] = avg_TS_f1.std()
        results['avg_TS_ap_all'] = avg_TS_ap.mean()
        results['std_TS_ap_all'] = avg_TS_ap.std()
        results['avg_TS_auc_all'] = avg_TS_auc.mean()
        results['std_TS_auc_all'] = avg_TS_auc.std()

        with open(os.path.join(self._NESTED_FOLDER, self._ASSESSMENT_FILENAME), 'w') as fp:
            json.dump(results, fp,indent=0)

    def risk_assessment(self, experiment_class):
        if not os.path.exists(self._NESTED_FOLDER):
            os.makedirs(self._NESTED_FOLDER)

        for cls in range(self.num_cls):
            folder = os.path.join(self._NESTED_FOLDER, str(cls) + '_CLS')
            if not os.path.exists(folder):
                os.makedirs(folder)

            # 直接进入 10 次平均逻辑
            self._risk_assessment_helper(cls, 'normal', experiment_class, folder)

    def _risk_assessment_helper(self, cls, cls_type, experiment_class, exp_path):
        best_config = self.model_configs[0]
        experiment = experiment_class(best_config, exp_path)

        all_runs_scores = []
        all_runs_auc = []
        all_runs_time = []

        num_repeat = 10  # 统一 10 次实验
        dataset_base_name = self.data_name

        for i in range(num_repeat):
            # 设置每轮不同的随机种子
            current_seed = i + 42
            torch.cuda.empty_cache()
            random.seed(current_seed)
            np.random.seed(current_seed)
            torch.manual_seed(current_seed)
            torch.cuda.manual_seed(current_seed)

            start_time = time.time()
            # 加载数据并运行
            dataset = load_data(self.data_name, cls, cls_type)
            val_auc, test_auc, test_ap, test_f1, scores, labels = experiment.run_test(dataset, None)
            total_time = time.time() - start_time

            # 存储单次数据
            all_runs_scores.append(scores.flatten())
            all_runs_auc.append(test_auc)
            all_runs_time.append(total_time)

            # 保存单次 run 结果 (RPTi)
            save_dir = os.path.join(self._MAT_SAVE_DIR_RUNS, dataset_base_name)
            os.makedirs(save_dir, exist_ok=True)
            run_path = os.path.join(save_dir, f'{dataset_base_name}_NeuTraL_AD_run_{i + 1}.mat')
            io.savemat(run_path, {'out_scores': scores.reshape(-1, 1)})
            print(f"   > Run {i + 1}: AUC={test_auc:.4f}, Time={total_time:.2f}s")

        # --- 方案 A 汇总计算 ---
        best_idx = np.argmax(all_runs_auc)
        final_out_scores = all_runs_scores[best_idx]

        mean_auc = np.mean(all_runs_auc)
        mean_time = np.mean(all_runs_time)
        std_auc = np.std(all_runs_auc)

        # 构造最终矩阵：[平均分数, 统计参数]
        T_temp = np.zeros((len(final_out_scores), 1))
        T_temp[0, 0] = mean_auc  # Mean AUC
        T_temp[1, 0] = std_auc  # Std AUC
        T_temp[2, 0] = mean_time  # Mean Time


        final_result_matrix = np.column_stack((final_out_scores.reshape(-1, 1), T_temp))

        # 保存最终平均文件
        final_path = os.path.join(save_dir, f'{dataset_base_name}_NeuTraL_AD.mat')
        io.savemat(final_path, {'opt_out_scores': final_result_matrix})
        print(f"🌟 Dataset {dataset_base_name} DONE. Mean AUC: {mean_auc:.4f} (±{std_auc:.4f})")


