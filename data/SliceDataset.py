# 继承BaseDataset，重写_getitem方法，加载数据
from data.BaseDataset import BaseDataset

class FA_SliceDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)
    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])

        # 加载数据
        dti = self._load_dti(idx, 'FA')# (1, 91, 109, 91)
        mid = dti.size(2)//2
        dti = dti[:,:,mid,:]
        return dti, label
    
class GM_SliceDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)
    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])
        mri = self._load_mri(idx, 'GM')
        mid = mri.size(2)//2
        mri = mri[:,:,mid,:]
        return mri, label