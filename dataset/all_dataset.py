import os
import pickle
import time
from copy import deepcopy

import h5py
import numpy as np
from PIL import Image
import pandas as pd

import torch
from torch.utils.data import Dataset


class ChestXray14(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "test"]
        csv_file = os.path.join("/home/szb/multilabel/", self.mode + "_dataset_8class.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)

        if self.transform is not None:
            if isinstance(self.transform, tuple):
                image1 = self.transform[0](image)
                image2 = self.transform[1](image)
                return {"image_aug_1": image1,
                        "image_aug_2": image2,
                        "target": target,
                        "index": index,
                        "image_id": image_id}
            else:
                image = self.transform(image)
                return {"image": image,
                        "target": target,
                        "index": index,
                        "image_id": image_id}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("/home/szb/ChestXray14/images/image/", image_id)
        image = Image.open(image_path).convert("RGB")
        return image


class ICH(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "test"]
        csv_file = os.path.join("/home/szb/ICH_stage2/ICH_stage2/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("/home/szb/ICH_stage2/ICH_stage2/png185k_512/", image_id)
        image = Image.open(image_path).convert("RGB")
        return image

class ISIC(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid"]
        csv_file = os.path.join("/home/szb/ISIC_2019_Training_Input/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["image"].values
        self.targets = self.file.iloc[0:, 1:-1].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
        self.targets = self.file.iloc[0:, 1:3].values.astype(np.float32)
        for i in range(len(self.labels)):
            if self.labels[i] in [1,3,4,5,6]:
                self.targets[i] = [1., 0.]  # benign
            else:
                self.targets[i] = [0., 1.]  # malignant
        self.labels = np.argmax(self.targets, axis=1)
        # print(self.targets)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index]+'.jpg', self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("/home/szb/ISIC_2019_Training_Input/", image_id)
        image = Image.open(image_path)
        return image


class Adience(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]

        self.dataset = h5py.File('/home/szb/Adience Face/faces_'+self.mode+'_dataset.h5', "r")
        self.images = self.dataset['data_'][()]
        self.targets = self.dataset['labels_'][()]
        self.labels = np.argmax(self.targets, axis=1)
        #

        # with h5py.File('/home/szb/Adience Face/faces_'+self.mode+'_dataset.h5', "r") as original_file:
        #     images = original_file['data_'][()]
        #     targets = original_file['labels_'][()]
        #     labels = np.argmax(targets, axis=1)
        #     # 保留的数据索引
        #     indices_to_keep = np.where(labels != 5)[0]
        #     # 创建一个新的 HDF5 文件
        #     # 临时存储数据
        #     temp_data = {}
        #
        #     for key in original_file.keys():
        #         original_dataset = original_file[key]
        #         data_to_keep = np.array([original_dataset[i] for i in indices_to_keep])
        #         temp_data[key] = data_to_keep
        # original_file.close()
        # # 创建一个新的HDF5文件并写入数据
        # with h5py.File('new'+self.mode+'.h5', 'w') as new_file:
        #     for key, data in temp_data.items():
        #         new_file.create_dataset(key, data=data)
        # new_file.close()
        # self.dataset = h5py.File('new'+self.mode+'.h5', "r")
        # self.images = self.dataset['data_'][()]
        # self.targets = self.dataset['labels_'][()]
        # self.targets = np.hstack((self.targets[:, :5], self.targets[:, 6:]))
        # self.labels = np.argmax(self.targets, axis=1)

    def __getitem__(self, index: int):
        data, target = self.images[index], self.targets[index]
        img = Image.fromarray(data)
        img = self.transform(img)
        return {"image": img,
                "target": target.astype(float)}

    def __len__(self):
        return len(self.images)


class EyePACS(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("/data/Ordinal_datasets/EyePACS/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)
        self.image = []
        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
        # for i in range(len(self.image_list)):
        #     print(i)
        #     self.image.append(self.transform(self.read_image(self.image_list[i])))
        #     self.read_image(self.image_list[i]).close()
        # with open(f'{self.mode}_image.pkl', 'wb') as file:
        #     pickle.dump(self.image, file)

        # with open(f'/data/Ordinal_datasets/EyePACS/{self.mode}_image.pkl', 'rb') as file:
        #     self.image = pickle.load(file)
        # file.close()
    def __getitem__(self, index: int):
        #t0 = time.time()
        image_id, target = self.image_list[index], self.targets[index]
        #t1=time.time()
        #print(t1 - t0)
        image = self.read_image(image_id)
        #t2=time.time()
        #print(image)
        #print('readtime:', t2-t1)
        if self.transform is not None:
            image = self.transform(image)
            #print('transtime:', time.time()-t2)
            return {"image": image,
                    "target": target.astype(float)}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("/data/Ordinal_datasets/EyePACS/train_224/", image_id)
        image = Image.open(image_path)
        return image

    # def __getitem__(self, index: int):
    #     # image_id, target = self.image_list[index], self.targets[index]
    #     target = self.targets[index]
    #     # image = self.read_image(image_id)
    #     if self.transform is not None:
    #         # image = self.transform(image)
    #         # image = self.transform(self.image[index])
    #         return {"image": self.image[index],
    #                 "target": target}
    #
    # def __len__(self):
    #     return len(self.targets)
    #
    # def read_image(self, image_id):
    #     image_path = os.path.join("/data/Ordinal_datasets/EyePACS/train/", image_id)
    #     image = Image.open(image_path)
    #     return image

class APTOS(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("/data/Ordinal_datasets/APTOS2019/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)
        self.image = []
        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target.astype(float)}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("/data/Ordinal_datasets/APTOS2019/train_224/", image_id+'.png')
        image = Image.open(image_path)
        return image

class IDRID(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("/data/Ordinal_datasets/IDRiD/labels/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file, lineterminator='\n')

        self.image_list = self.file["Image Index"].values

        self.targets = self.file.iloc[0:, 1:].values.astype(np.int).astype(np.float32)

        self.labels = np.argmax(self.targets, axis=1)
        if self.mode == "test":
            self.im_fold = "test"
        else:
            self.im_fold = "train"

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id, self.im_fold)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id, im_fold):
        image_path = os.path.join(f"/data/Ordinal_datasets/IDRiD/Images/{im_fold}_image", image_id + ".jpg")
        image = Image.open(image_path).convert("RGB")
        return image
