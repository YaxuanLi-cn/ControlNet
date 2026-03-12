import json
import cv2
import numpy as np

from torch.utils.data import Dataset
import torch
import numpy as np

class MyDataset(Dataset):
    def __init__(self, prompt_path):
        self.data = []
        with open(prompt_path, 'rt') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        #source_filename = '/home/yaxuan/project1/ControlNet/training/fill50k/' + item['source']
        #target_filename = '/home/yaxuan/project1/ControlNet/training/fill50k/' + item['target']
        source_filename = item['source']
        target_filename = item['target']

        heading_num = np.float32(item['heading_num'])
        range_num = np.float32(item['range_num'])

        source = cv2.imread(source_filename)
        target = cv2.imread(target_filename)

        # Do not forget that OpenCV read images in BGR order.
        source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)

        # Normalize source images to [0, 1].
        source = source.astype(np.float32) / 255.0

        # Normalize target images to [-1, 1].
        target = (target.astype(np.float32) / 127.5) - 1.0

        return dict(jpg=target, heading_num=heading_num, range_num=range_num, hint=source)

