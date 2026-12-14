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



class BaseDataset(Dataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        self.csv_file = pd.read_csv(csv_file, dtype={'PATNO': 'str'})
        self.task = args.task
        self.downsample_pd = downsample_pd  # 新增参数：指定PD类别要采样到的数量
        self.root_dir = "../data/ppmi_npz/"
        self.transform = transform

        self.filtered_data = self._filter_samples()
        self.labels = torch.tensor(self.filtered_data['APPRDX'].values, dtype=torch.long)
        self.subject_id = self.filtered_data['PATNO'].values
        self.event_id = self.filtered_data['EVENT_ID'].values

    def _filter_samples(self):
        data = self.csv_file.copy()
        label_mapping = {
            'NCvsPD': {2: 0, 1: 1},
            'NCvsProdromal': {2: 0, 4: 1},
            'ProdromalvsPD': {4: 0, 1: 1},
            'NCvsProdromalvsPD': {2: 0, 4: 1, 1: 2}
        }
        if self.task not in label_mapping:
            raise ValueError(f"Unsupported task: {self.task}")
        task_mapping = label_mapping[self.task]
        valid_labels = list(task_mapping.keys())
        data = data[data['APPRDX'].isin(valid_labels)]
        data['APPRDX'] = data['APPRDX'].map(task_mapping)
        
        # 如果指定了降采样数量，且任务中包含PD类别（原始标签为1）
        if self.downsample_pd is not None and 1 in valid_labels:
            # 获取原始数据中PD类别的样本（APPRDX=1）
            pd_data = data[data['APPRDX'].isin([task_mapping[1]])]  # 使用映射后的标签
            other_data = data[~data['APPRDX'].isin([task_mapping[1]])]  # 获取其他类别的数据
            
            # 如果PD样本数量大于指定数量，进行采样
            if len(pd_data) > self.downsample_pd:
                # pd_data = pd_data.sample(n=self.downsample_pd, random_state=42)# 随机采样
                # pd_data = pd_data.head(self.downsample_pd)# 选择前N个
                pd_data = pd_data.tail(self.downsample_pd)# 选择后N个
            # 合并采样后的PD数据和其他类别数据
            data = pd.concat([pd_data, other_data])
            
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
            self.event_id[idx],
            "DTI_Results_GOOD", 
            str(self.subject_id[idx]),
            "standard_space",
            file_pattern
        )
        matched_files = glob.glob(search_path)
        if not matched_files:
            raise FileNotFoundError(f"找不到匹配的文件: {search_path}")
        nii_img = nib.load(matched_files[0])
        data = nii_img.get_fdata()
        # if data.shape != (182, 218, 182):
        #     raise ValueError(f"数据形状不正确,期望(182,218,182),实际{data.shape}")

        data = data[None, ...]  # 等同于 data.reshape(1, 182, 218, 182)
        return data

    def _load_mri(self, idx, modality):
        file_pattern = f"co_{self.subject_id[idx]}*_{modality}.nii.gz"
        search_path = os.path.join(
            self.root_dir,
            self.event_id[idx],
            "DTI_Results_GOOD", 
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