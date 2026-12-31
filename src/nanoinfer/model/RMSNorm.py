"""

"""

import torch
from torch import nn


class RMSNorm(nn.module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        """
        rsqrt:倒数平方根
        pow:平方
        mean:均值
        eps：最小值，防止除0
        weight:可学习参数
        """
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+self.eps) * self.weight
    

