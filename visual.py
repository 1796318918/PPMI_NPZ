# generic_tsne_visualizer.py
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os
import argparse
import importlib
import logging
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from typing import List, Tuple, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def find_model_paths(task: str, args: argparse.Namespace, model_dir: str = './saved_models') -> List[Tuple[int, str]]:
    model_name = args.model_name
    task_dir = os.path.join(model_dir, task)
    if not os.path.exists(task_dir):
        raise FileNotFoundError(f"Task directory {task_dir} not found")

    # 查找匹配的文件
    matching_files = []
    for file in os.listdir(task_dir):
        if file.startswith(model_name) and file.endswith('.pth'):
            # 提取折叠编号
            parts = file.split('_fold_')
            if len(parts) > 1:
                fold_part = parts[1].split('_')[0]
                try:
                    fold_num = int(fold_part)
                    matching_files.append((fold_num, os.path.join(task_dir, file)))
                except ValueError:
                    continue

    if not matching_files:
        raise FileNotFoundError(f"No model files found for task {task}, model_name {model_name}")

    # 按折叠号排序
    matching_files.sort(key=lambda x: x[0])
    return matching_files


def load_dataset(work_type: str, task: str, fold: int, dataset: str):
    # 创建参数对象
    class Args:
        def __init__(self, task, work_type, fold, dataset):
            self.task = task
            self.work_type = work_type
            self.fold = fold
            self.dataset = dataset
    args = Args(task, work_type, fold, dataset)

    from data import ContrastiveDataset, DTIDataset, MRIDataset, CompareDataset, ContrastiveDatasetADNI
    dataset = None
    transform = None
    downsample_pd = 125

    if args.dataset == 'PPMI':
        csv_file = '../data/data.csv'
    else:
        csv_file = '../data/AD_middle_data/tables/ADNIMERGE/ADNIMERGE_26Aug2024.csv'

    if work_type == "Contrastive":
        dataset = ContrastiveDataset(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    elif work_type == "SingleModal":
        dataset = MRIDataset(csv_file, args)
        # dataset = DTIDataset(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    elif work_type == "DoubleModal":
        dataset = CompareDataset(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    elif work_type == "NewContrastive":
        if args.dataset == 'PPMI':
            dataset = ContrastiveDataset(csv_file, args, transform=transform, downsample_pd=downsample_pd)
        else:
            dataset = ContrastiveDatasetADNI(csv_file, args, transform=transform, downsample_pd=downsample_pd)
    return dataset


def load_model(model_path: str, args: argparse.Namespace):
    # 导入模型创建函数
    utils_module = importlib.import_module('models.utils')
    create_model = getattr(utils_module, 'create_model')

    # 创建模型实例
    model = create_model(args)

    # 加载模型权重
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_dict = torch.load(model_path, map_location=device)

    # 处理可能的 'module.' 前缀
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v  # 移除 'module.' 前缀
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.eval()

    return model


class FeatureExtractor:
    """特征提取专用类，支持不同模型架构"""

    def __init__(self, model, work_type, device):
        self.model = model.to(device)
        self.model.eval()
        self.work_type = work_type
        self.device = device

    def get_embeddings(self, outputs, inputs):
        """
        统一处理不同工作模式下的特征提取逻辑
        可以根据需求在这里扩展
        """
        if hasattr(self.model, 'get_embeddings'):
            return self.model.get_embeddings(*inputs)

        # # 根据 work_type 决定取哪一个输出
        # if self.work_type == "NewContrastive":
        #     # 假设 NewContrastive 返回 (fusion_embedding, logit)
        #     return outputs[0]
        # elif isinstance(outputs, (tuple, list)):
        #     return outputs[-2] if len(outputs) > 1 else outputs[0]
        # return outputs


def extract_features(
        model,
        dataset,
        indices: List[int],
        sample_ratio: float = 1.0,
        batch_size: int = 32,
        work_type: str = "NewContrastive"
) -> Tuple[np.ndarray, np.ndarray]:
    # 1. 采样逻辑
    n_samples = int(len(indices) * sample_ratio)
    selected_indices = np.random.choice(indices, n_samples, replace=False)
    subset = Subset(dataset, selected_indices)

    # 2. 使用 DataLoader 加速
    dataloader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=4)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    extractor = FeatureExtractor(model, work_type=work_type, device=device)
    all_features = []
    all_labels = []

    print(f"Extracting features: {n_samples} samples, work_type: {work_type}")

    with torch.no_grad():
        for batch in dataloader:
            # 兼容不同 dataset 的返回格式 (data, label)
            inputs, labels = batch

            # 将输入移动到设备
            if isinstance(inputs, (list, tuple)):
                inputs = [d.to(extractor.device).float() for d in inputs]
                outputs = model(*inputs)
            else:
                inputs = inputs.to(extractor.device).float()
                outputs = model(inputs)
                inputs = [inputs]  # 统一转为 list 方便 extractor 处理

            # 提取特征
            embedding = extractor.get_embeddings(outputs, inputs)
            # print(f"Embedding type:{type(embedding)}")
            # 转换为 Numpy
            cpu_feat = embedding.detach().cpu().numpy()

            # 展平特征 (Batch, C, H, W) -> (Batch, D)
            if cpu_feat.ndim > 2:
                cpu_feat = cpu_feat.reshape(cpu_feat.shape[0], -1)

            all_features.append(cpu_feat)
            all_labels.append(labels.numpy())

    # 合并结果
    features_array = np.vstack(all_features)
    labels_array = np.concatenate(all_labels)

    return features_array, labels_array

def plot_tsne(features: np.ndarray, labels: np.ndarray,
              task: str, save_path: str, fold_num: int = None):
    """
    绘制 t-SNE 图

    Args:
        features: 特征数组
        labels: 标签数组
        task: 任务类型
        save_path: 保存路径
        fold_num: 折叠编号
    """
    logger.info(f"Input features shape for t-SNE: {features.shape}")

    # 使用 t-SNE 降维
    perplexity = min(30, len(features) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    features_2d = tsne.fit_transform(features)

    # 设置颜色和标记
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#CC99FF']
    markers = ['o', 's', '^', 'D', 'v']

    # 标签映射
    if 'PD' in task or 'Prodromal' in task:
        label_names = {
            'NCvsPD': ['NC', 'PD'],
            'NCvsProdromal': ['NC', 'Prodromal'],
            'ProdromalvsPD': ['Prodromal', 'PD'],
            'NCvsProdromalvsPD': ['NC', 'Prodromal', 'PD']
        }
    else:
        label_names = {
            'CNvsEMCI': ['CN', 'EMCI'],
            'CNvsLMCI': ['CN', 'LMCI'],
            'EMCIvsLMCI': ['EMCI', 'LMCI'],
            'CNvsEMCIvsLMCI': ['CN', 'EMCI', 'LMCI']
        }

    # 绘制散点图
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    for i, label in enumerate(unique_labels):
        idx = labels == label
        plt.scatter(features_2d[idx, 0], features_2d[idx, 1],
                    c=colors[i % len(colors)], marker=markers[i % len(markers)],
                    label=label_names[task][i] if task in label_names and i < len(
                        label_names[task]) else f'Class {label}',
                    alpha=0.6)

    # 设置标题和轴标签
    title = f't-SNE Visualization ({task})'
    # if fold_num is not None:
    #     title += f' - Fold {fold_num}'
    plt.title(title, fontsize=16)
    plt.xlabel('t-SNE 1', fontsize=12)
    plt.ylabel('t-SNE 2', fontsize=12)

    # 设置图例
    plt.legend(fontsize=12)

    # 设置网格
    plt.grid(True, linestyle='--', alpha=0.3)

    # 调整布局
    plt.tight_layout()

    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate t-SNE visualizations for trained models.')
    parser.add_argument('--work_type', type=str, default="Contrastive",
                        choices=['Contrastive', 'Graph', 'SingleModal', 'DoubleModal', 'NewContrastive'],
                        help='Type of work/model')
    parser.add_argument('--model_name', type=str, default='NewContrastive',
                        help='Name of the model to use.')
    parser.add_argument('--task', type=str, default='NCvsPD',
                        choices=['NCvsPD', 'ProdromalvsPD', 'NCvsProdromal', 'NCvsProdromalvsPD', "CNvsEMCIvsLMCI", "CNvsEMCI", "CNvsLMCI", "EMCIvsLMCI"],
                        help='Task to visualize')
    parser.add_argument('--fold', type=int, default=None,
                        help='Specific fold to visualize (default: all folds)')
    parser.add_argument('--sample_ratio', type=float, default=0.5,
                        help='Ratio of data to use for visualization (0.0 to 1.0)')
    parser.add_argument('--dataset', type=str, default='PPMI',
                        choices=['PPMI','ADNI'])
    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)

    try:
        # 查找模型路径
        model_paths = find_model_paths(args.task, args)
        logger.info(f"Found {len(model_paths)} model files")

        # 如果指定了特定折，只处理该折
        if args.fold is not None:
            model_paths = [(fold_num, path) for fold_num, path in model_paths if fold_num == args.fold]
            if not model_paths:
                raise ValueError(f"No model found for fold {args.fold}")

        for fold_num, model_path in model_paths:
            logger.info(f"\nProcessing fold {fold_num}: {os.path.basename(model_path)}")

            try:
                # 加载数据集
                dataset = load_dataset(args.work_type, args.task, fold_num, args.dataset)

                # 简化处理，使用全部数据索引
                test_indices = list(range(len(dataset)))

                # 加载模型
                model = load_model(model_path, args)

                # 提取特征
                features, labels = extract_features(model, dataset, test_indices, args.sample_ratio)

                logger.info(f"\nTask {args.task} fold {fold_num} statistics:")
                logger.info(f"Used samples: {len(labels)}")
                if len(labels) > 0:
                    logger.info(f"Samples per class: {np.bincount(labels)}")

                # 绘制 t-SNE 图
                save_dir = f'./visualization/{args.work_type}/{args.task}/{args.model_name}'
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(
                    save_dir,
                    f'tsne_fold_{fold_num}_ratio_{int(args.sample_ratio * 100)}.png'
                )
                plot_tsne(features, labels, args.task, save_path, fold_num)

                logger.info(f"Saved t-SNE plot for fold {fold_num} to {save_path}")

            except Exception as e:
                logger.error(f"Error processing fold {fold_num}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
