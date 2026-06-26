from torch.utils.data import Dataset
import nibabel as nib
import pandas as pd
import numpy as np
import config
import os

def read_list(file):
    file=open(file,"r")
    S=file.read().split()
    p=list(str(i) for i in S)
    return p

def nifti_to_numpy(file):
    data = nib.load(file).get_fdata()
    data = data.astype(np.float32)
    return data


def min_max_normalize(arr: np.ndarray) -> np.ndarray:
    """单数组 0-1 归一化"""
    arr_min = arr.min()
    arr_max = arr.max()
    # 防止最大值=最小值除零错误
    if arr_max == arr_min:
        return np.zeros_like(arr, dtype=np.float32)
    norm_arr = (arr - arr_min) / (arr_max - arr_min)
    return norm_arr.astype(np.float32)


# This is for the training of the first stage
class OneDataset(Dataset):
    def __init__(self, root_Abeta = config.whole_Abeta, task = config.train, stage = "train"):
        self.root_Abeta = root_Abeta
        self.task = task
        self.images = read_list(self.task)
        self.length_dataset = len(self.images)
        self.len = len(self.images)
        self.stage = stage

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        name = self.images[index % self.len]# + ".nii"
        path_Abeta = os.path.join(self.root_Abeta, name)
        Abeta = nifti_to_numpy(path_Abeta)
        Abeta = min_max_normalize(Abeta)
        return Abeta, name


# This is for the training of the second stage: train_LDM
class TwoDataset(Dataset):
    def __init__(self,root_MRI = config.whole_MRI, root_Abeta = config.whole_Abeta, task = config.train, stage = "train"):
        self.root_Abeta = root_Abeta
        self.root_MRI = root_MRI
        self.task = task
        self.images = read_list(self.task)
        self.length_dataset = len(self.images)
        self.len = len(self.images)
        self.stage = stage
        csv_path = "data_info/data_info_add3feature_normalized.csv"
        self.data = pd.read_csv(csv_path)

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        name = self.images[index % self.len]# + ".nii"

        path_Abeta = os.path.join(self.root_Abeta, name)
        Abeta = nifti_to_numpy(path_Abeta)

        # Only full-resolution PET targets used for validation/test need normalization. Training latent_Abeta not need.
        if self.stage != "train":
            Abeta = min_max_normalize(Abeta)

        path_MRI = os.path.join(self.root_MRI, name)
        MRI = nifti_to_numpy(path_MRI)
        MRI = min_max_normalize(MRI)

        ###### hjx ######

        row = self.data[self.data['filename'] == name] 
        if len(row) == 0:
            raise ValueError(f" {name} no")
            
        label = int(row['label_id'].iloc[0])
        
        cond1 = row['ADAS11'].values[0]
        cond2 = row['MMSE'].values[0]
        cond3 = row['RAVLT_immediate'].values[0]
        cond_vec = np.array([cond1, cond2, cond3], dtype=np.float32)
        ###### hjx ######

        return MRI, Abeta, name, label, cond_vec



