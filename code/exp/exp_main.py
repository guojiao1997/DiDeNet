'''定义了一个具体的实验类 Exp_Main，继承自 Exp_Basic。
该类实现了模型的训练、验证、测试和预测等具体功能，同时还包含了数据加载、优化器选择、损失函数定义等方法。'''
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import DiDeNet,xPatch,PatchMLP,TimeMixer,iTransformer,CyclesMixer,TSMixer,MPCformer_v5,MPCformer_v6,MPCformer_v7,MPCformer_v8,MPCformer_v9,MPCformer_v10,GTR,TimeMosaic,DTAF,MPCformer_freq,MPCformer_norm,MPCformer_kl
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler 

import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'DiDeNet': DiDeNet,
            # MPCformer is the historical internal name of the same model; keep
            # the identifier working for the existing experiment scripts.
            'MPCformer': DiDeNet,
            'xPatch':xPatch,
            'PatchMLP':PatchMLP,
            'TimeMixer':TimeMixer,
            'iTransformer':iTransformer,
            'CyclesMixer':CyclesMixer,
            'TSMixer':TSMixer,
            'MPCformer_v5': MPCformer_v5,
            'MPCformer_v6': MPCformer_v6,
            'MPCformer_v7': MPCformer_v7,
            'MPCformer_v8': MPCformer_v8,
            'MPCformer_v9': MPCformer_v9,
            'MPCformer_v10': MPCformer_v10,
            'GTR': GTR,
            'TimeMosaic': TimeMosaic,
            'DTAF': DTAF,
            'MPCformer_freq': MPCformer_freq,
            'MPCformer_norm': MPCformer_norm,
            'MPCformer_kl': MPCformer_kl
        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        #adam 是训练loss。backward（）算出每个参数该怎么调（梯度），adam 负责按照某种策略真正执行调整，比普通梯度下聪明在每个参数有自适应的学习率、收敛更稳更快。
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)# 把模型里所有需要学习的参数（权重矩阵、偏置等）拿出来，打包给优化器
        return model_optim

    def _select_criterion(self):# 选择损失函数
        # 按 --loss 参数选择：默认 mse（与原版基线口径一致），传 --loss l1 则用 MAE
        if self.args.loss == 'l1':
            criterion = nn.L1Loss()
        else:
            criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):#验证数据集
        total_loss = []#等把每个batch 的loss 存进
        self.model.eval()# 把模型切到评估模型。
        with torch.no_grad():#关闭梯度计算，，与训练集不同。
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()# 未来预测的那段，照她的形状造一块全0的张量，比如（32，96，7）
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)# batch_y前48个点，已知的真实历史，沿着1维时间维度，把两块拼接起来。结果（32，96+48，7）
                # encoder - decoder
                # 模型调用走哪条路，由两个问题决定：Q1: 是 MPCformer/CyclesMixer 吗？ → 是：只给 batch_x    Q2: 不是的话，要输出注意力权重吗？ → 是：返回值加 [0] 取第一项
                if self.args.use_amp:# amp 自动混合精读，pytorch  不用amp 全程float 32 计算，精确但慢。用amp 大部分计算自动生成float16，再转换为float32，再计算梯度。速度快约2倍
                    with torch.cuda.amp.autocast():
                        if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:# MPC fromer 是encoder-only 没有decoder 
                            outputs = self.model(batch_x)#这一大坨 if-else 的核心就一句： MPCformer 用`outputs = self.model(batch_x)` ，其他模型才需要那一堆参数。
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:#不走amp ，直接用float 32 计算
                    if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                        outputs = self.model(batch_x)#这一大坨 if-else 的核心就一句： MPCformer 用`outputs = self.model(batch_x)` ，其他模型才需要那一堆参数。     路线A 
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]    # 路线B    传全部4个参数，且模型返回元组（预测结果，注意权重），用【0】只取预测结果
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)  # 路线C     其他模型 +`output_attention=False` （默认）→ 传全部 4 个参数，模型直接返回预测结果。
                f_dim = -1 if self.args.features == 'MS' else 0#MS 是多变量预测单变量——F_DIM=-1是只留最后一列。
                outputs = outputs[:, -self.args.pred_len:, f_dim:]  # [:,-96:,0:]  -96: :时间维只留最后96个点，因为OUTPUT 可能包含label_len 段，（encoder-decoder 模型输出144点，）
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)# （32，96，7）真实未来

                pred = outputs.detach().cpu()# datch() 切断梯度联系
                true = batch_y.detach().cpu()# 切断梯度联系，把真实值也转到cpu 上。

                loss = criterion(pred, true) # 之前选择的L1loss  LOSS=|预测值 - 真实值| 的平均，对大误差不那么敏感。

                total_loss.append(loss)#JILU 把每个batch 的loss 存进列表
        total_loss = np.average(total_loss)#JILU 对每个batch 的loss 取平均，得到验证集的loss
        self.model.train()# VAIL 是被train调用，干完活把模型切回训练模式，让外层循环训练
        return total_loss#将平均loss 交给train，train拿他来做早停判断。

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)#一轮epoch 要跑多少个batch   8209 %32 约等于256
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)# 监控验证 loss，连续 patience 轮没改善就提前停训。

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
            
        scheduler = lr_scheduler.OneCycleLR(optimizer = model_optim,
                                            steps_per_epoch = train_steps,
                                            pct_start = self.args.pct_start,
                                            epochs = self.args.train_epochs,
                                            max_lr = self.args.learning_rate)

        for epoch in range(self.args.train_epochs):#训练的轮数，每一轮都会把8209个训练的窗口全部过一遍，
            iter_count = 0 # batch 计数器，用于算速度
            train_loss = [] # 空列表，收集本轮所有batch loss 

            self.model.train() # 和vail 里面的eval()不容，告诉，模型是练习，droput 组件开始随机工作。
            epoch_time = time.time()# 记录时间本轮开始计时，跑完算耗时
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):#取一批打乱过的训练数据，擦干净草稿纸（zero_grad），全部搬上 GPU 准备计算"   batch_x 们"在" train_loader 里，是因为 getitem 返回了它们；
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        aux = getattr(self.model, 'aux_loss', None)
                        if aux is not None:
                            loss = loss + self.args.kl_weight * aux
                        train_loss.append(loss.item())
                else:
                    if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                            outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                    # print(outputs.shape,batch_y.shape)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    aux = getattr(self.model, 'aux_loss', None)
                    if aux is not None:
                        loss = loss + self.args.kl_weight * aux
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:#日志打印+速度估算
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:#反向传播，只有train方法中有，val和test方法中没有。
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                    
                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)# 本轮256个batch  的训练loss 求平均
            vali_loss = self.vali(vali_data, vali_loader, criterion)# 调vail 方法，在验证集上跑一遍，求验证集loss
            test_loss = self.vali(test_data, test_loader, criterion) # 同一个vail 方法，但数据换成test_loader 用测试集也测一遍

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)# 把vail _loss 交给早停器，如果vail loss 是历史最低——保存当前模型到checkpoint.pth；如果连续patience 默认是3 轮没创新低——就停止训练，
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':#学习率调整  默认走这个分支
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)# 调用`adjust_learning_rate` ，按 epoch 调整学习率（比如每轮减半）
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))#不在这调——因为 TST 模式下每个 batch 里已经调过了（201–203 行的 scheduler.step()），这里只打印一下当前学习率

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model#准备（数据+工具）→ for epoch：{逐batch训练+反向传播} → 验证+早停判断→ 全部结束后：加载历史最优 checkpoint → 返回模型

    def test(self, setting, test=0):# -get_data(flag='test')
        test_data, test_loader = self._get_data(flag='test')
        
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                            outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                # print(outputs.shape,batch_y.shape)
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs  # outputs.detach().cpu().numpy()  # .squeeze()
                true = batch_y  # batch_y.detach().cpu().numpy()  # .squeeze()

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)# 取本批第0个样本，全部时间点，最后一列特征的历史336个点  gt :把历史和真实未来96点接起来 432点
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)# 把历史和预测未来96点接起来 432点
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))   # 画两个曲线

        if self.args.test_flop:# 默认不开      
            test_params_flop((batch_x.shape[1],batch_x.shape[2]))
            exit()
        preds = np.array(preds) # 把89个batch 的列表转成一个大数组 （89，32，96，7）
        trues = np.array(trues)
        inputx = np.array(inputx)# 模型吃进去的历史窗口，是336个点，

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])# （-1.96，7） 把前两维合并，89*32 =2848 （2848，96，7）
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])#（89，32，96，7）——（2848，96，7）
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])# （2848，336，7）

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}, rse:{}, rmse:{}'.format(mse, mae, rse, rmse))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe,rse, corr]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        np.save(folder_path + 'x.npy', inputx)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'CyclesMixer' in self.args.model or 'MPCformer' in self.args.model or 'DiDeNet' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()  # .squeeze()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
