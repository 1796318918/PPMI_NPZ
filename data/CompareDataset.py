# 继承BaseDataset，重写_getitem方法，加载数据
from data.BaseDataset import BaseDataset
from data.ADNIDataset import ADNIBaseDataset
import torch
import os
import glob
import nibabel as nib

class CompareDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    def _load_dti(self, idx, modality):
        # 构建文件路径模式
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
        data = data[None, ...]
        return data
    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])

        # 加载数据
        dti = self._load_dti(idx, 'FA')  # 形状 (91, 109, 91)
        mri = self._load_mri(idx, 'GM')  # 形状 (91, 109, 91)
        
        data = torch.zeros(2, 91, 109, 91, dtype=torch.float32)

        data[0] = torch.from_numpy(dti)
        data[1] = torch.from_numpy(mri)
        if self.transform is not None:
            data = self.transform(data)
        return data, label


class CompareDatasetADNI(ADNIBaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)

    def __getitem__(self, idx):
        # label = int(self.filtered_data.iloc[idx]['APPRDX'])
        label = int(self.data.iloc[idx]['DX_bl'])
        # 加载数据
        dti = self._load_dti(idx, 'FA')  # 形状 (91, 109, 91)
        mri = self._load_mri(idx, 'GM')  # 形状 (91, 109, 91)

        data = torch.zeros(2, 91, 109, 91, dtype=torch.float32)

        data[0] = torch.from_numpy(dti)
        data[1] = torch.from_numpy(mri)
        if self.transform is not None:
            data = self.transform(data)
        return data, label