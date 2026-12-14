from data.BaseDataset import BaseDataset

class MRIDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)
    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])
        dti = self._load_dti(idx, 'MD')
        return dti, label
    
class DTIDataset(BaseDataset):
    def __init__(self, csv_file, args, transform=None, downsample_pd=None):
        super().__init__(csv_file, args, transform=transform, downsample_pd=downsample_pd)
    def __getitem__(self, idx):
        label = int(self.filtered_data.iloc[idx]['APPRDX'])
        mri = self._load_mri(idx, 'GM')
        return mri, label