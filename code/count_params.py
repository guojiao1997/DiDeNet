
import torch
import torch.nn as nn
from models.PatchMLP import Model  # 直接导入你的CrossFormer

# 定义参数量统计函数
def count_parameters(model):
    """统计模型 总参数量 + 可训练参数量 """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("="*50)
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"总参数量 (M): {total_params / 1e6:.2f} M")  # 论文常用单位：百万
    print(f"可训练参数量 (M): {trainable_params / 1e6:.2f} M")
    print("="*50)
    return total_params, trainable_params

# ===================== 1. 构造模型需要的配置 =====================
class Configs:
    def __init__(self):
        # 你训练时用什么参数，这里就填什么
        self.enc_in = 7          # 输入维度（变量数）
        self.seq_len = 96        # 输入序列长度
        self.label_len = 48
        self.pred_len = 96       # 预测长度
        self.d_model = 256       # 模型维度
        self.n_heads = 4         # 注意力头数
        self.d_ff = 512       # FFN维度
        self.e_layers = 3        # Encoder层数
        self.dropout = 0.3
        self.factor = 1
        self.task_name = 'long_term_forecast'  # 任务类型
        self.use_norm = 1
        self.hidden_layer = 512

        # xPatch
        self.patch_len = 16
        self.stride = 8
        self.padding_patch = 'end'
        self.ma_type = 'ema'
        self.alpha = 0.3
        self.beta = 0.3
        self.revin = 1

        # PatchMLP
        self.output_attention = 'store_true'

        # TimeMixer
        self.down_sampling_window = 1
        self.channel_independence = 1
        self.decomp_method = 'moving_avg'
        self.moving_avg = 25
        self.down_sampling_layers = 0
        self.embed = 'timeF'
        self.freq = 'h'

        # iTransformer;PatchTST
        self.activation = 'gelu'

        # TimesNet
        self.top_k = 5
        self.num_kernels = 6
        self.c_out = 7

        # CyclesMixer
        self.cycle_lens = [24]
        self.d_embed = 128

        # DiDeNet
        self.fc_dropout = 0.3
        self.head_dropout = 0
        self.individual = 0
        self.Md = 1
        self.patch_len1 = 8
        self.patch_len2 = 16
        self.patch_len3 = 24
        self.stride1 = 4
        self.stride2 = 8
        self.stride3 = 8
        self.affine = 0
        self.subtract_last = 0
        self.decomposition = 1
        self.kernel_size = 25
        self.decomp_kernel = [17, 49]
        self.output_attention1 = 'store_true'
        self.factor1 = 3
        self.dropout1 = 0.1
        self.n_heads1 = 1
        self.d_ff1 = 32
        self.activation1 = 'gelu'
        self.e_layers1 = 1        




# ===================== 2. 创建模型并统计 =====================
if __name__ == '__main__':
    configs = Configs()
    model = Model(configs)
    
    # 计算参数量
    count_parameters(model)

    # 打印模型所有层（你会看到所有layers都在里面）
    # print(model)  # 想看完整结构打开这句
