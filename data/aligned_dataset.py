import os.path
import random
import torch
import numpy as np

from data.base_dataset import BaseDataset

class AlignedDataset(BaseDataset):
    def initialize(self, opt):
        self.opt = opt
        self.root = os.path.join(opt.dataroot, opt.phase)
        self.pathlist = os.listdir(self.root)

    def __getitem__(self, index):
        casepath = self.pathlist[index]
        data = np.load(os.path.join(self.root, casepath))
        A = data.take([0, 1], 0)
        B = data[2, :, :]
        B = np.expand_dims(B, 0)

        w_offset = random.randint(0, max(0, self.opt.loadSize - self.opt.fineSize - 1))
        h_offset = random.randint(0, max(0, self.opt.loadSize - self.opt.fineSize - 1))
        A = A[:, h_offset:h_offset + self.opt.fineSize, w_offset:w_offset + self.opt.fineSize]
        B = B[:, h_offset:h_offset + self.opt.fineSize, w_offset:w_offset + self.opt.fineSize]

        A = torch.tensor(A).float()
        B = torch.tensor(B).float()

        return {'A': A, 'B': B, 'A_paths': casepath, 'B_paths': casepath}

    def __len__(self):
        return len(self.pathlist)

    def name(self):
        return 'AlignedDataset'