'''定义了一个基础实验类 Exp_Basic，包含了一些通用的实验设置和方法，如设备获取、模型构建、数据加载等。
这个类是一个抽象基类，具体的模型和实验逻辑需要在子类中实现。'''
import os
import torch
import numpy as np


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            # 尊重外部环境变量 CUDA_VISIBLE_DEVICES，不覆盖
            if 'CUDA_VISIBLE_DEVICES' not in os.environ:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(
                    self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:0')  # 可见设备索引从 0 开始
            print('Use GPU: cuda:0 (external CUDA_VISIBLE_DEVICES respected)')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
