# 定义一个BaseDataset基类，加载csv文件和任务类型，GraphDataset和ContrastiveDataset都是重写_getitem方法来加载不同数据
# task有 NCvsPD, NCvsProdromal, ProdromalvsPD，NCvsProdromalvsPD。四种情况
# 加载csv文件的时候根据task筛选指定行，并且根据task修改APPRDX的值，在原数据中APPRDX=1是NC，2是PD，4是Prodromal。
# 我希望根据任务映射，如果是2分类，病情轻的作为0，病情重的作为1。
# NCvsProdromal，NC作为0，Prodromal作为1。
# ProdromalvsPD，Prodromal作为0，PD作为1。
# NCvsPD，NC作为0，PD作为1。
# NCvsProdromalvsPD，NC作为0，Prodromal作为1，PD作为2。
# 这个就是BaseDataset的_filter_samples方法
# csv_file的位置是 ./data/data.csv
# 考虑要不要改成CacheDataset
import torch
import nibabel as nib
import pandas as pd
from torch.utils.data import Dataset
import os
import glob

class ADNIBaseDataset(Dataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        """
        csv_file: 原始 CSV 路径
        args.task: 任务名，如 CNvsEMCI / CNvsEMCIvsLMCI
        """
        # 1. 读取原始 CSV（只读，不会写回）
        self.csv_file = pd.read_csv(csv_file)
        self.task = args.task
        self.transform = transform

        # 数据根目录（按你的实际情况）
        self.root_dir = "../data/AD_middle_data/"

        # 2. 一条数据流，逐步过滤
        data = self.csv_file.copy()

        data = self._filter_samples(data)
        data = self._filter_event_id(data)
        data = self._filter_existing_files(data)

        # 3. 最终 Dataset 使用的数据
        self.data = data.reset_index(drop=True)

        # 4. 常用字段
        self.labels = torch.tensor(self.data['DX_bl'].values, dtype=torch.long)
        self.subject_id = self.data['PTID'].values
        self.event_id = self.data['VISCODE'].values

        # 5. 基本兜底检查
        assert len(self.data) > 0, "过滤后没有任何有效样本，请检查数据路径和命名"

        dup = self.data[['PTID', 'VISCODE']].duplicated().sum()
        assert dup == 0, f"发现 {dup} 个重复的 (PTID, VISCODE)"

    # --------------------------------------------------
    # 过滤 1：按任务筛选 + 标签映射
    # --------------------------------------------------
    def _filter_samples(self, data):
        label_mapping = {
            'CNvsEMCI': {'CN': 0, 'EMCI': 1},
            'CNvsLMCI': {'CN': 0, 'LMCI': 1},
            'EMCIvsLMCI': {'EMCI': 0, 'LMCI': 1},
            'CNvsEMCIvsLMCI': {'CN': 0, 'EMCI': 1, 'LMCI': 2},
            'CNvsAD': {'CN': 0, 'AD': 1},
            'CNvsMCI': {'CN': 0, 'EMCI': 1, 'LMCI': 1},
            'MCIvsAD': {'EMCI': 0, 'LMCI': 0, 'AD': 1},
            'CNvsMCIvsAD': {'CN': 0, 'EMCI': 1, 'LMCI': 1, 'AD':2},
        }

        if self.task not in label_mapping:
            raise ValueError(f"Unsupported task: {self.task}")

        task_mapping = label_mapping[self.task]
        valid_labels = list(task_mapping.keys())

        # 只保留当前任务相关样本
        data = data[data['DX_bl'].isin(valid_labels)].copy()

        # 标签映射
        data['DX_bl'] = data['DX_bl'].map(task_mapping)

        # 统一 PTID（去掉 _S_）
        data['PTID'] = data['PTID'].astype(str).str.replace('_S_', '', regex=False)

        return data

    # --------------------------------------------------
    # 过滤 2：VISCODE → 统一时间点
    # --------------------------------------------------
    def _filter_event_id(self, data):
        mapping = {
            'bl': '0m',
            'm12': '12m',
            'm24': '24m',
        }

        data['VISCODE'] = (
            data['VISCODE']
            .astype(str)
            .str.strip()
            .str.lower()
            .map(mapping)
        )

        # 只保留这三类时间点
        data = data[data['VISCODE'].notna()].copy()

        return data

    # --------------------------------------------------
    # 过滤 3：只保留磁盘中真实存在的样本
    # --------------------------------------------------
    def _filter_existing_files(self, data):
        keep_indices = []

        for idx, row in data.iterrows():
            ptid = row['PTID']
            viscode = row['VISCODE']
            subject_dir = os.path.join(
                self.root_dir,
                "MRI_DTI",
                viscode,
                ptid)

            if os.path.exists(subject_dir):
                keep_indices.append(idx)

        data = data.loc[keep_indices].copy()
        return data

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 返回过滤后的数据（可以根据需要修改这里的返回内容）
        return self.csv_file.iloc[idx]

    def _load_dti(self, idx, modality):
        # 构建文件路径模式
        # file_pattern = f"{self.subject_id[idx]}_{modality}*1mm.nii.gz"
        file_pattern = f"{self.subject_id[idx]}_{modality}*2mm.nii.gz"

        search_path = os.path.join(
            self.root_dir,
            "MRI_DTI",
            self.event_id[idx],
            str(self.subject_id[idx]),
            "standard_space",
            file_pattern
        )
        matched_files = glob.glob(search_path)
        if not matched_files:
            raise FileNotFoundError(f"找不到匹配的文件: {search_path}")
        nii_img = nib.load(matched_files[0])
        data = nii_img.get_fdata()
        data = data[None, ...]  # 等同于 data.reshape(1, 91, 109, 91)
        return data

    def _load_mri(self, idx, modality):
        file_pattern = f"co_{self.subject_id[idx]}*_{modality}.nii.gz"
        search_path = os.path.join(
            self.root_dir,
            "MRI_DTI",
            self.event_id[idx],
            str(self.subject_id[idx]),
            "T1_seg",
            file_pattern
        )
        matched_files = glob.glob(search_path)
        if not matched_files:
            raise FileNotFoundError(f"找不到匹配的文件: {search_path}")
        nii_img = nib.load(matched_files[0])
        data = nii_img.get_fdata()
        if data.shape != (91, 109, 91):
            raise ValueError(f"数据形状不正确,期望(91,109,91),实际{data.shape}")
        data = data[None, ...]  # 等同于 data.reshape(1, 91, 109, 91)
        return data