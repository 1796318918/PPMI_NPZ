import logging
from tabulate import tabulate
from sklearn.metrics import roc_auc_score


def log_confusion_matrix(cm):
    """
    使用 tabulate 库将混淆矩阵记录到日志文件中
    :param cm: 混淆矩阵，格式为 [[TN, FP], [FN, TP]]，也可以是多分类的 n x n 矩阵
    """
    # 获取类别数
    n_classes = cm.shape[0]

    # 生成表格的标题行
    headers = ["Actual \\ Predicted"] + [f"Class {i}" for i in range(n_classes)]

    # 生成每一行数据
    table = []
    for i in range(n_classes):
        row = [f"Class {i}"] + cm[i].tolist()  # 每一行是类 i 的真实标签与预测标签的对应
        table.append(row)

    # 记录日志
    logging.info("Confusion Matrix:\n" + tabulate(table, headers=headers, tablefmt="grid"))


import numpy as np


def calculate_metrics(cm):
    """
    计算分类任务的多种评估指标。
    适应二分类和多分类（如三分类），并计算宏平均（Macro-averaging）。
    :param cm: 混淆矩阵，支持 2x2 或 3x3
    :return: 指标字典
    """
    # 获取混淆矩阵的大小
    num_classes = cm.shape[0]

    # 计算分类指标
    if num_classes == 2:
        # 二分类的指标计算
        TN = cm[0, 0]
        FP = cm[0, 1]
        FN = cm[1, 0]
        TP = cm[1, 1]

        accuracy = (TP + TN) / np.sum(cm)
        sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
        balanced_accuracy = (sensitivity + specificity) / 2
        p_o = (TP + TN) / (TP + FP + FN + TN)
        p_e = ((TP + FP) / (TP + FP + FN + TN)) * ((TP + FN) / (TP + FP + FN + TN)) + \
              ((TN + FN) / (TP + FP + FN + TN)) * ((TN + FP) / (TP + FP + FN + TN))
        kappa = (p_o - p_e) / (1 - p_e)
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        precision = TP / (TP + FP) if (TP + FP) != 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0

        return {
            'accuracy': accuracy,
            'balanced_accuracy': balanced_accuracy,
            'kappa': kappa,
            'recall': recall,
            'specificity': specificity,
            'precision': precision,
            'f1': f1
        }
    else:
        # 多分类的指标计算
        accuracies = []
        sensitivities = []
        specificities = []
        precisions = []
        recalls = []
        f1_scores = []

        # 对每个类别计算指标
        for i in range(num_classes):
            # 计算每个类的 TP, FP, TN, FN
            TP = cm[i, i]
            FN = np.sum(cm[i, :]) - TP
            FP = np.sum(cm[:, i]) - TP
            TN = np.sum(cm) - (TP + FP + FN)

            accuracy = (TP + TN) / np.sum(cm)
            sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
            precision = TP / (TP + FP) if (TP + FP) != 0 else 0
            recall = sensitivity
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0

            accuracies.append(accuracy)
            sensitivities.append(sensitivity)
            specificities.append(specificity)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)

        # 计算宏平均（macro-average）
        avg_accuracy = np.mean(accuracies)
        avg_sensitivity = np.mean(sensitivities)
        avg_specificity = np.mean(specificities)
        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)
        avg_f1 = np.mean(f1_scores)

        # 计算观察到的一致性 p_o
        p_o = np.trace(cm) / np.sum(cm)
        # 计算期望一致性 p_e
        row_sums = np.sum(cm, axis=1)
        col_sums = np.sum(cm, axis=0)
        p_e = np.sum((row_sums * col_sums)) / (np.sum(cm) ** 2)
        # 计算 Kappa 系数
        kappa = (p_o - p_e) / (1 - p_e)
        return {
            'accuracy': avg_accuracy,
            'balanced_accuracy': (avg_sensitivity + avg_specificity) / 2,
            'kappa': kappa,
            'recall': avg_recall,
            'precision': avg_precision,
            'specificity': avg_specificity,
            'f1': avg_f1
        }

def compute_auc(all_labels, all_probs):
    """
    兼容二分类 & 多分类的 AUC 计算
    :param all_labels: 1-D numpy array or list, 元素为 0,1,2...
    :param all_probs:  2-D numpy array, shape=(batch_size, n_classes)
    :return: float, macro-average ROC-AUC
    """
    all_labels = np.asarray(all_labels)
    all_probs  = np.asarray(all_probs)

    n_classes = all_probs.shape[1]
    # print(f"Test n_classes:{n_classes}")
    try:
        if n_classes == 2:
            # print("Binary classification")
            # 二分类：取第 1 列作为阳性概率
            auc = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            # 多分类：one-vs-rest macro
            auc = roc_auc_score(all_labels, all_probs,
                                 average='macro', multi_class='ovr')
    except ValueError:
        # 标签只有一类或全 0/1 等极端情况
        auc = 0.0

    return auc