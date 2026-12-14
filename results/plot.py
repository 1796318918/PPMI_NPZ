import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    precision_recall_curve, average_precision_score
)
# 使用示例
# python plot.py --csv NewContrastive_20251211_104031_81.98.csv --task NCvsProdromalvsPD

# -------------------------------------------------
# 1. 根据 task 自动生成 label -> class_name 映射
# -------------------------------------------------
def get_class_mapping(task):
    if task == "NCvsProdromal":
        return {0: "NC", 1: "Prodromal"}

    elif task == "NCvsPD":
        return {0: "NC", 1: "PD"}

    elif task == "ProdromalvsPD":
        return {0: "Prodromal", 1: "PD"}

    elif task == "NCvsProdromalvsPD":
        return {0: "NC", 1: "Prodromal", 2: "PD"}

    elif task == "CNvsEMCI":
        return {0: "CN", 1: "EMCI"}

    elif task == "CNvsLMCI":
        return {0: "CN", 1: "LMCI"}

    elif task == "EMCIvsLMCI":
        return {0: "EMCI", 1: "LMCI"}

    elif task == "CNvsEMCIvsLMCI":
        return {0: "CN", 1: "EMCI", 2: "LMCI"}
    else:
        raise ValueError(f"Unknown task: {task}")


# -------------------------------------------------
# 2. ROC Curve
# -------------------------------------------------
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
def plot_roc(df, task, class_map, save_dir):
    labels = df["label"].values
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    probs = df[prob_cols].values
    num_classes = probs.shape[1]

    plt.figure(figsize=(8, 6))

    if num_classes == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])

        # ✅ Origin 行为
        fpr = np.concatenate(([0.0], fpr, [1.0]))
        tpr = np.concatenate(([0.0], tpr, [1.0]))

        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2,
                 label=f"{class_map[1]} (AUC = {roc_auc:.3f})")

    else:
        for cid in range(num_classes):
            y_true = (labels == cid).astype(int)
            y_score = probs[:, cid]

            fpr, tpr, _ = roc_curve(y_true, y_score)

            # ✅ Origin 行为
            fpr = np.concatenate(([0.0], fpr, [1.0]))
            tpr = np.concatenate(([0.0], tpr, [1.0]))

            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2,
                     label=f"{class_map[cid]} (AUC = {roc_auc:.3f})")

    # 对角线
    plt.plot([0, 1], [0, 1], 'k--', lw=1)

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect('equal', adjustable='box')  # ✅ 强制正方形

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    # plt.title("NC vs. Prodromal vs. PD - ROC Curve")
    plt.title("CN vs. EMCI vs. LMCI - ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{task}_ROC.png"), dpi=300)
    plt.close()

# def plot_roc(df, task, class_map, save_dir):
#     labels = df["label"].values
#     prob_cols = [col for col in df.columns if col.startswith("prob_")]
#     probs = df[prob_cols].values
#     num_classes = probs.shape[1]
#
#     plt.figure(figsize=(8, 6))
#
#     if num_classes == 2:
#         # 二分类对第1类做 ROC
#         fpr, tpr, _ = roc_curve(labels, probs[:, 1])
#         roc_auc = auc(fpr, tpr)
#         cls_name = class_map[1]
#         plt.plot(fpr, tpr, label=f"{cls_name} AUC = {roc_auc:.3f}")
#
#     else:
#         # 多分类逐类 ROC
#         for cid in range(num_classes):
#             fpr, tpr, _ = roc_curve(labels, probs[:, cid], pos_label=cid)
#             roc_auc = auc(fpr, tpr)
#             plt.plot(fpr, tpr, label=f"{class_map[cid]} AUC = {roc_auc:.3f}")
#
#     plt.plot([0, 1], [0, 1], "--")
#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate")
#     # plt.title(f"{task} - ROC Curve")
#     plt.title("NC vs. Prodromal vs. PD - ROC Curve")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(os.path.join(save_dir, f"{task}_ROC.png"))
#     plt.close()


# -------------------------------------------------
# 3. PR Curve
# -------------------------------------------------
def plot_pr(df, task, class_map, save_dir):
    labels = df["label"].values
    prob_cols = [col for col in df.columns if col.startswith("prob_")]
    probs = df[prob_cols].values
    num_classes = probs.shape[1]

    plt.figure(figsize=(8, 6))

    if num_classes == 2:
        precision, recall, _ = precision_recall_curve(labels, probs[:, 1])
        ap = average_precision_score(labels, probs[:, 1])
        cls_name = class_map[1]
        plt.plot(recall, precision, label=f"{cls_name} AP = {ap:.3f}")

    else:
        for cid in range(num_classes):
            bin_label = (labels == cid).astype(int)
            precision, recall, _ = precision_recall_curve(bin_label, probs[:, cid])
            ap = average_precision_score(bin_label, probs[:, cid])
            plt.plot(recall, precision, label=f"{class_map[cid]} AP = {ap:.3f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{task} - PR Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{task}_PR.png"))
    plt.close()


# -------------------------------------------------
# 4. Confusion Matrix
# -------------------------------------------------
def plot_confusion(df, task, class_map, save_dir):
    labels = df["label"].values
    preds = df["pred"].values
    class_ids = sorted(class_map.keys())

    cm = confusion_matrix(labels, preds, labels=class_ids)
    num_classes = cm.shape[0]

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title(f"{task} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # 设置 ticks 为 class 名字
    ticks = list(class_map.values())
    plt.xticks(range(num_classes), ticks)
    # plt.yticks(range(num_classes), ticks)
    plt.yticks([])
    # 数字标注
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, cm[i, j], ha='center', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{task}_Confusion.png"))
    plt.close()


# -------------------------------------------------
# 5. Probability Distribution
# -------------------------------------------------
def plot_prob_hist(df, task, class_map, save_dir):
    prob_cols = [col for col in df.columns if col.startswith("prob_")]
    num_classes = len(prob_cols)

    plt.figure(figsize=(8, 6))

    for cid, col in enumerate(prob_cols):
        plt.hist(df[col], bins=30, alpha=0.6, label=class_map[cid])

    # plt.title("NC vs. Prodromal vs. PD - Probability Distribution")
    plt.title("CN vs. EMCI vs. LMCI - Probability Distribution")
    plt.xlabel("Probability")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{task}_ProbDist.png"))
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./plots")
    args = parser.parse_args()
    import glob
    # 定义要搜索的目录
    search_dir = f"./results/{args.task}"

    # 确保目录存在
    if not os.path.exists(search_dir):
        raise FileNotFoundError(f"目录不存在: {search_dir}")

    # 使用glob搜索匹配的文件
    search_pattern = os.path.join(search_dir, f"{args.model}*.csv")
    csv_files = glob.glob(search_pattern)

    # 检查匹配的文件数量
    if len(csv_files) == 0:
        available_files = glob.glob(os.path.join(search_dir, "*.csv"))
        available_names = [os.path.basename(f) for f in available_files]
        raise FileNotFoundError(
            f"未找到匹配 '{args.model}*.csv' 的文件。目录中可用的CSV文件: {available_names}"
        )
    elif len(csv_files) > 1:
        file_names = [os.path.basename(f) for f in csv_files]
        raise ValueError(
            f"找到 {len(csv_files)} 个匹配的文件，但期望恰好一个:\n" +
            "\n".join([f"  - {name}" for name in file_names])
        )

    # 恰好找到一个匹配的文件
    args.csv = csv_files[0]
    args.save_dir = os.path.join(args.save_dir, args.model)
    os.makedirs(args.save_dir, exist_ok=True)

    df = pd.read_csv(args.csv)

    # 基本字段检查
    if "label" not in df.columns or "pred" not in df.columns:
        raise ValueError("CSV must contain 'label' and 'pred' columns.")

    # 获取 label -> 类名 映射
    class_map = get_class_mapping(args.task)

    # 作图
    plot_roc(df, args.task, class_map, args.save_dir)
    plot_pr(df, args.task, class_map, args.save_dir)
    plot_confusion(df, args.task, class_map, args.save_dir)
    plot_prob_hist(df, args.task, class_map, args.save_dir)

    print(f"All plots saved in: {args.save_dir}")


if __name__ == "__main__":
    main()

