# 继承BaseDataset，重写_getitem方法，加载数据
from data.BaseDataset import BaseDataset
from data.ADNIDataset import ADNIBaseDataset
import torch
class ContrastiveDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])

        # 加载数据
        dti = self._load_dti(idx, 'FA')
        mri = self._load_mri(idx,'GM')

        data = (dti, mri)
        return data, label

class ContrastiveDatasetADNI(ADNIBaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    def __getitem__(self, idx):
        label = int(self.data.iloc[idx]['DX_bl'])

        # 加载数据
        dti = self._load_dti(idx, 'FA')
        mri = self._load_mri(idx,'GM')

        data = (dti, mri)
        return data, label
