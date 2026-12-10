"""PyTorch Dataset over dataset_index.csv (made by prepare_dataset.py).

    from car_dataset import CarDataset
    train = CarDataset("~/car_dataset", "train", mode="color", augment=True)
    img, target, sonar = train[0]       # img: float CxHxW in [0,1]
                                        # target: [steer_norm, speed_norm]
                                        # sonar:  [sonar_cm/300, sonar_servo_deg/90]
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CarDataset(Dataset):
    def __init__(self, root, split="train", mode="color", targets=("steer_norm", "speed_norm"),
                 size=None, augment=False):
        self.root = os.path.expanduser(root)
        df = pd.read_csv(os.path.join(self.root, "dataset_index.csv"))
        self.df = df[df.split == split].reset_index(drop=True)
        self.mode, self.targets, self.size, self.augment = mode, list(targets), size, augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        if self.mode == "grey":
            img = cv2.imread(os.path.join(self.root, r.grey_path), cv2.IMREAD_GRAYSCALE)[..., None]
        else:
            img = cv2.cvtColor(cv2.imread(os.path.join(self.root, r.color_path)), cv2.COLOR_BGR2RGB)
        if self.size:
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
            if img.ndim == 2:
                img = img[..., None]
        y = r[self.targets].to_numpy(dtype=np.float32)
        sonar_cm = r.sonar_cm if pd.notna(r.sonar_cm) else 300.0      # no echo = far
        sonar_deg = r.sonar_servo_deg if pd.notna(r.sonar_servo_deg) else 0.0
        sonar = np.array([min(sonar_cm, 300.0) / 300.0, sonar_deg / 90.0], np.float32)

        if self.augment:
            if np.random.rand() < 0.5:     # mirror image => mirror steering & sonar angle
                img = img[:, ::-1]
                if "steer_norm" in self.targets:
                    y[self.targets.index("steer_norm")] *= -1
                sonar[1] *= -1
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.7, 1.3), 0, 255)

        img = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return img, torch.from_numpy(y), torch.from_numpy(sonar)
