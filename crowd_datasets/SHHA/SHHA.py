import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import cv2
import glob
import scipy.io as io

from .augmentations import CrowdAugmentation, random_crop_enhanced


class SHHA(Dataset):
    """
    Generic crowd counting dataset loader.

    Loads image/GT point pairs from list files in the format:
        <relative/img/path>  <relative/gt/path>

    GT files are plain text with one point per line:  x y

    Args:
        data_root: root directory that contains the list files and data
        train_list: filename of the training list (relative to data_root)
        eval_list: filename of the evaluation list (relative to data_root)
        transform: torchvision transforms to apply to PIL images
        train: if True, load training split; else load eval split
        patch: if True, use random patch cropping (training)
        flip: if True, use random horizontal flip (training)
    """

    def __init__(self, data_root, transform=None, train=False, patch=False, flip=False,
                 train_list="shanghai_tech_part_a_train.list",
                 eval_list="shanghai_tech_part_a_test.list"):
        self.root_path = data_root
        self.train_lists = train_list
        self.eval_list = eval_list

        # select the correct split
        if train:
            list_files = self.train_lists.split(',')
        else:
            list_files = self.eval_list.split(',')

        self.img_map = {}
        # loads the image/gt pairs
        for list_file in list_files:
            list_file = list_file.strip()
            list_path = os.path.join(self.root_path, list_file)
            if not os.path.exists(list_path):
                raise FileNotFoundError(
                    f"Dataset list file not found: {list_path}\n"
                    f"Please ensure the dataset is properly set up at: {self.root_path}"
                )
            with open(list_path) as fin:
                for line in fin:
                    if len(line) < 2:
                        continue
                    line = line.strip().split()
                    self.img_map[os.path.join(self.root_path, line[0].strip())] = \
                                    os.path.join(self.root_path, line[1].strip())

        self.img_list = sorted(list(self.img_map.keys()))
        # number of samples
        self.nSamples = len(self.img_list)

        self.transform = transform
        self.train = train
        self.patch = patch
        self.flip = flip

        # New augmentation pipeline
        if self.train:
            self.aug_pipeline = CrowdAugmentation(
                crop_size=(128, 128),
                scale_range=(0.7, 1.3),
                enable_color_jitter=True,
                enable_perspective=False,
                enable_erasing=False
            )

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'

        img_path = self.img_list[index]
        gt_path = self.img_map[img_path]
        # load image and ground truth
        img, point = load_data((img_path, gt_path), self.train)

        # Apply enhanced augmentations before tensor conversion
        if self.train:
            img, point = self.aug_pipeline(img, point)

        # apply basic transform (ToTensor, Normalize)
        if self.transform is not None:
            img = self.transform(img)

        # random crop augmentation
        if self.train and self.patch:
            img_np, point_list = random_crop_enhanced(img, point, crop_h=128, crop_w=128, num_patches=4)
            img = torch.Tensor(img_np)
            point = [torch.Tensor(p) for p in point_list]
        else:
            if not self.train:
                point = [point]
            img = torch.Tensor(img).unsqueeze(0) if self.train else torch.Tensor(img)

        # random flipping
        if random.random() > 0.5 and self.train and self.flip:
            # random flip horizontally
            img = torch.flip(img, [3]) if self.patch else torch.flip(img, [2])
            for i, _ in enumerate(point):
                if len(point[i]) > 0:
                    point[i][:, 0] = 128 - point[i][:, 0] if self.patch else img.shape[-1] - point[i][:, 0]

        # pack up related infos
        target = [{} for i in range(len(point))]
        for i, _ in enumerate(point):
            target[i]['point'] = torch.Tensor(point[i]) if not isinstance(point[i], torch.Tensor) else point[i]
            image_id = int(img_path.split('/')[-1].split('.')[0].split('_')[-1])
            image_id = torch.Tensor([image_id]).long()
            target[i]['image_id'] = image_id
            target[i]['labels'] = torch.ones([point[i].shape[0]]).long()

        if not self.train and not self.patch:
            img = img.squeeze(0) if len(img.shape) == 4 else img

        return img, target


def load_data(img_gt_path, train):
    img_path, gt_path = img_gt_path
    # load the images
    img = cv2.imread(img_path)
    img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # load ground truth points
    points = []
    with open(gt_path) as f_label:
        for line in f_label:
            x = float(line.strip().split(' ')[0])
            y = float(line.strip().split(' ')[1])
            points.append([x, y])

    return img, np.array(points)