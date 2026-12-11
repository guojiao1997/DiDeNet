import argparse
import torch
import numpy as np
from collections import Counter
import os
from typing import Tuple, List, Dict

# 导入TSL的核心数据处理模块
from data_provider.data_factory import data_provider
from utils.timefeatures import time_features

def fft_period_detect(x_single: torch.Tensor, k: int = 5) -> Tuple[List, List]:
    """核心周期检测函数：返回top-k个不同周期及对应振幅（k默认5，保证周期多样性）"""
    T = x_single.shape[1]
    xf = torch.fft.rfft(x_single, dim=1)
    amplitude = abs(xf).mean(0).mean(-1)
    amplitude[0] = 0  # 过滤直流分量
    _, top_freq_idx = torch.topk(amplitude, k)
    
    # 周期+对应振幅（一一对应）
    periods = (T // top_freq_idx).cpu().numpy().tolist()
    period_amplitudes = amplitude[top_freq_idx].cpu().numpy().tolist()
    
    # 过滤无效周期+去重（保留首次出现的周期）
    valid_periods = []
    valid_amplitudes = []
    seen_periods = set()
    for p, a in zip(periods, period_amplitudes):
        if 2 <= p <= T//2 and p not in seen_periods:
            seen_periods.add(p)
            valid_periods.append(p)
            valid_amplitudes.append(a)
    return valid_periods, valid_amplitudes

'''我们先根据振幅大小在每个样本中取出重要的top_k个周期，再根据这些重要周期出现的频率给每个通道提取出target_distinct个主导周期'''
def get_multivariate_topN_periods_with_amplitude(x: torch.Tensor, top_k: int = 5, target_distinct: int = 3) -> Tuple[Dict, Dict]:
    """核心统计函数：返回各通道topN不同主导周期及对应振幅（N=target_distinct）"""
    B, T, C = x.shape
    channel_topN_periods = {}    # {通道索引: [(周期1, 振幅1), (周期2, 振幅2), ..., (周期N, 振幅N)]}
    channel_all_periods = []     # 收集所有通道的有效周期（用于全局统计）
    channel_all_amplitudes = []  # 收集所有通道周期对应的振幅（用于全局统计）
    sample_num = min(B, 2000) # sample_num=2000 是工程优化，不影响周期提取的准确性（主导周期是数据固有模式，2000 个样本足够代表全量）；

    for c in range(C): # 一个通道一个通道的取，每个通道取topk个周期
        # x_channel = x[:sample_num, :, c:c+1] # 直接采样2000个
        sample_idx = torch.randperm(B)[:sample_num] # 随机采样sample_num个样本（无偏）
        x_channel = x[sample_idx, :, c:c+1]  # 而非x[:sample_num, :, c:c+1]
        all_periods = []    # 该通道所有样本的有效周期
        all_amplitudes = [] # 对应周期的振幅

        for b in range(sample_num): # 在这2000个样本中取周期，每个样本中取top_k个主要周期（会被去重）
            periods, amplitudes = fft_period_detect(x_single=x_channel[b:b+1], k=top_k)
            all_periods.extend(periods)
            all_amplitudes.extend(amplitudes)

        # 处理无有效周期的情况
        if not all_periods:
            default_periods = []
            # 生成N个不重复的默认周期（基于序列长度，避免无效值）
            for i in range(target_distinct):
                default_p = T // (4 + i)  # 递增分母，确保不重复
                if 2 <= default_p <= T//2:
                    default_periods.append((default_p, 0.0))
                else:
                    default_p = max(2, T//2 - i)  # 备用默认值（避免小于2）
                    default_periods.append((default_p, 0.0))
            channel_topN_periods[c] = default_periods
            continue

        # 1. 统计该通道周期出现频率，取topN不同周期（按频率排序，自动去重）'''注意，这是按照出现频率取出的全局主导周期。我们先根据振幅大小在每个样本中取出重要的k个周期，再根据这些重要周期出现的频率给每个通道提取出topk个主导周期。
        period_counter = Counter(all_periods)
        topN_periods = [p for p, _ in period_counter.most_common(target_distinct)] # 取频率最高的top_k个周期
        
        # 2. 计算每个top周期的平均振幅
        topN_periods_with_amp = []
        for p in topN_periods:
            amp_list = [a for period, a in zip(all_periods, all_amplitudes) if period == p]
            avg_amp = round(np.mean(amp_list), 6) if amp_list else 0.0
            topN_periods_with_amp.append((p, avg_amp))
        
        # 3. 若不足N个不同周期，补充默认周期（确保凑够N个，且不重复）
        while len(topN_periods_with_amp) < target_distinct:
            default_p = T // (4 + len(topN_periods_with_amp))
            existing_periods = [p for p, _ in topN_periods_with_amp]
            if default_p not in existing_periods and 2 <= default_p <= T//2:
                topN_periods_with_amp.append((default_p, 0.0))
            else:
                # 遍历寻找可用的不重复周期
                for candidate_p in range(T//2, 1, -1):
                    if candidate_p not in existing_periods:
                        topN_periods_with_amp.append((candidate_p, 0.0))
                        break

        # 保存该通道topN周期，并汇总到全局列表
        channel_topN_periods[c] = topN_periods_with_amp
        channel_all_periods.extend(all_periods)
        channel_all_amplitudes.extend(all_amplitudes)

    return channel_topN_periods, (channel_all_periods, channel_all_amplitudes)

'''综合全局来看，计算所有通道下各个主导周期的出现频率，然后取出前target_distinct个周期'''
def get_global_topN_dominant_periods(global_periods: List, global_amplitudes: List, target_distinct: int = 3) -> List[Tuple[int, float]]:
    """全局topN不同主导周期（按频率排序，无重复）"""
    # 1. 统计所有通道周期的出现频率，取前target_distinct个不同周期
    period_counter = Counter(global_periods)
    global_topN_periods = [p for p, _ in period_counter.most_common(target_distinct)]
    
    # 2. 计算每个全局周期的平均振幅（所有通道中该周期的振幅均值）
    global_topN_with_amp = []
    for p in global_topN_periods:
        amp_list = [a for period, a in zip(global_periods, global_amplitudes) if period == p]
        avg_amp = round(np.mean(amp_list), 6) if amp_list else 0.0
        global_topN_with_amp.append((p, avg_amp))
    
    # 3. 若不足N个不同周期，补充默认周期（确保凑够N个）
    T = len(global_periods) // len(global_amplitudes) if global_amplitudes else 96  # 近似序列长度
    while len(global_topN_with_amp) < target_distinct:
        default_p = T // (4 + len(global_topN_with_amp))
        existing_periods = [p for p, _ in global_topN_with_amp]
        if default_p not in existing_periods and 2 <= default_p <= T//2:
            global_topN_with_amp.append((default_p, 0.0))
        else:
            for candidate_p in range(T//2, 1, -1):
                if candidate_p not in existing_periods:
                    global_topN_with_amp.append((candidate_p, 0.0))
                    break
    
    return global_topN_with_amp

def save_results_to_txt(args, channel_topN_periods: Dict, global_topN_periods: List, sampled_num: int):
    """保存结果到TXT（动态适配target_distinct_periods参数）"""
    os.makedirs(args.save_path, exist_ok=True)
    # 修复：将args.target_distinct改为args.target_distinct_periods（参数名一致）
    txt_file = os.path.join(args.save_path, f'{args.data}_seq{args.seq_len}_top{args.target_distinct_periods}_period_results.txt')
    
    with open(txt_file, 'w', encoding='utf-8') as f:
        # 写入参数说明（突出目标周期数）
        f.write("="*80 + "\n")
        f.write(f"TSL多元时序top{args.target_distinct_periods}不同主导周期提取结果\n")
        f.write("="*80 + "\n")
        f.write(f"数据集：{args.data}\n")
        f.write(f"数据路径：{os.path.join(args.root_path, args.data_path)}\n")
        f.write(f"序列长度：{args.seq_len} | 采样样本数：{sampled_num}\n")
        f.write(f"特征模式：{args.features} | 时间编码：{args.embed} | 标准化：{'开启' if args.use_norm else '关闭'}\n")
        f.write(f"top_k参数：{args.top_k} | 目标不同周期数：{args.target_distinct_periods}\n")
        f.write("="*80 + "\n\n")

        # 写入全局topN不同周期（核心结果）
        f.write(f"【全局top{args.target_distinct_periods}不同主导周期】（按出现频率排序，无重复）\n")
        f.write(f"{'排名':<6} {'周期值':<10} {'平均振幅（强度）':<15} {'说明':<20}\n")
        f.write("-"*50 + "\n")
        for i, (p, amp) in enumerate(global_topN_periods, 1):
            f.write(f"{i:<6} {p:<10} {amp:<15} {'全局最显著周期' if i==1 else '次显著周期'}\n")
        f.write("\n")

        # 写入各通道topN不同周期（动态生成列名）
        f.write(f"【各通道top{args.target_distinct_periods}不同主导周期】\n")
        col_names = ["通道索引"] + [f"第{i}周期（振幅）" for i in range(1, args.target_distinct_periods + 1)]
        f.write(f"{' | '.join([name.ljust(15) for name in col_names])}\n")
        f.write("-" * (18 * (args.target_distinct_periods + 1)) + "\n")
        for c in sorted(channel_topN_periods.keys()):
            row_data = [str(c).ljust(15)]
            for (p, amp) in channel_topN_periods[c]:
                row_data.append(f"{p}（{amp}）".ljust(15))
            f.write(f"{' | '.join(row_data)}\n")

    print(f"📄 TXT结果已保存到：{txt_file}")
    return txt_file

def main():
    parser = argparse.ArgumentParser(description='TSL环境专用：超参数调节不同主导周期数量（含振幅）')

    # 参数debug补充
    parser.add_argument('--task_name', type=str, required=False, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--seasonal_patterns', type=str, default='None', help='subset for M4')
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")

    # 1. 数据相关参数
    parser.add_argument('--data', type=str, required=False, default='ETTh1', help='数据集类型：ETTh1/ETTh2/ETTm1/ETTm2/Electricity/Weather/Traffic/Custom')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='数据集根目录')
    parser.add_argument('--data_path', type=str, default='ETT-small/ETTh1.csv', help='数据文件名')
    parser.add_argument('--features', type=str, default='M', help='特征模式：M/S/MS（多元用M）')
    parser.add_argument('--target', type=str, default='OT', help='目标特征（多元模式下无用）')
    parser.add_argument('--freq', type=str, default='h', help='时间频率')
    
    # 2. 序列参数
    parser.add_argument('--seq_len', type=int, default=96, help='输入序列长度')
    parser.add_argument('--label_len', type=int, default=48, help='标签起始长度')
    parser.add_argument('--pred_len', type=int, default=96, help='预测长度')
    
    # 3. data_provider依赖参数
    parser.add_argument('--embed', type=str, default='timeF', help='时间特征编码')
    parser.add_argument('--use_norm', type=int, default=1, help='是否标准化（1=是）')
    parser.add_argument('--decomp_method', type=str, default='moving_avg', help='序列分解方法')
    
    # 4. 周期提取专用参数（核心超参数：target_distinct_periods）
    parser.add_argument('--top_k', type=int, default=5, help='每个样本取top-k个高频周期（建议≥target_distinct_periods，保证多样性）')
    parser.add_argument('--target_distinct_periods', type=int, default=3, help='最终需要的不同主导周期数（分通道 or 全局都用这个参数控制）（超参数，可自由调节）')
    parser.add_argument('--batch_size', type=int, default=32, help='数据加载批次')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程')
    parser.add_argument('--save_path', type=str, default='./period_results/', help='结果保存目录')

    args = parser.parse_args()
    print("="*80)
    print(f"TSL环境 - 超参数调节不同主导周期数量（目标：{args.target_distinct_periods}个）")
    print("="*80)
    print(f"数据集：{args.data} | 数据路径：{os.path.join(args.root_path, args.data_path)}")
    print(f"序列长度：{args.seq_len} | 采样样本数：2000（最大）")
    print(f"特征模式：{args.features} | 目标不同周期数：{args.target_distinct_periods}")
    print(f"top_k参数：{args.top_k} | 结果保存目录：{args.save_path}")
    print("="*80)

    # 校验参数合理性（避免top_k小于目标周期数，导致周期多样性不足）
    if args.top_k < args.target_distinct_periods:
        print(f"⚠️  警告：top_k（{args.top_k}）< 目标不同周期数（{args.target_distinct_periods}），可能导致周期重复")
        print(f"建议将top_k调整为≥{args.target_distinct_periods}（如--top_k {args.target_distinct_periods}）")

    # -------------------------- 加载TSL数据 --------------------------
    try:
        train_set, train_loader = data_provider(args, flag='train')
        print(f"✅ 成功加载训练集，共{len(train_loader)}个批次")
    except Exception as e:
        print(f"❌ 加载数据失败：{str(e)}")
        print("💡 排查建议：1. 确认data_factory路径正确；2. 数据集路径正确；3. 参数与TSL一致")
        return

    # 提取所有训练集数据
    all_train_data = [] # 最后会存储256个（批次数）大小为B(32)的样本（数值以数据集ETTh1举例）
    for batch_idx, (x, y, x_mark, y_mark) in enumerate(train_loader):
        all_train_data.append(x)
        if (batch_idx + 1) % 50 == 0:
            print(f"📥 已加载{batch_idx + 1}/{len(train_loader)}个批次")
    all_train_data = torch.cat(all_train_data, dim=0) # 按照批次数量（256）把这些样本拼在一起，最终形成8449个数据样本（以ETTh1举例）
    B_total, T, C = all_train_data.shape
    print(f"✅ 数据加载完成，形状：(样本数={B_total}, 序列长度={T}, 通道数={C})")
    print("="*80) # 画80个符号“=”，让文本格式好看点。

    # -------------------------- 核心计算 --------------------------
    print(f"🔍 计算各通道top{args.target_distinct_periods}不同主导周期及振幅...")
    channel_topN_periods, (global_periods, global_amplitudes) = get_multivariate_topN_periods_with_amplitude(
        x=all_train_data, # all_train_data.shape: [8449, 96, 7]
        top_k=args.top_k,
        target_distinct=args.target_distinct_periods
    )

    print(f"🌍 计算全局top{args.target_distinct_periods}不同主导周期...")
    global_topN_periods = get_global_topN_dominant_periods(
        global_periods=global_periods,
        global_amplitudes=global_amplitudes,
        target_distinct=args.target_distinct_periods
    )

    # 计算实际采样样本数
    sampled_num = min(2000, B_total) # sample_num=2000 是工程优化，不影响周期提取的准确性（主导周期是数据固有模式，2000 个样本足够代表全量）；

    # -------------------------- 保存结果（npy+TXT） --------------------------
    os.makedirs(args.save_path, exist_ok=True)
    # 修复：文件名中使用args.target_distinct_periods（参数名一致）
    npy_channel_topN = os.path.join(args.save_path, f'{args.data}_seq{args.seq_len}_channel_top{args.target_distinct_periods}_periods.npy')
    npy_global_topN = os.path.join(args.save_path, f'{args.data}_seq{args.seq_len}_global_top{args.target_distinct_periods}_periods.npy')
    np.save(npy_channel_topN, channel_topN_periods)
    np.save(npy_global_topN, global_topN_periods)

    # 保存TXT（人工查看）
    save_results_to_txt(args, channel_topN_periods, global_topN_periods, sampled_num)

    # -------------------------- 打印结果 --------------------------
    print("\n✅ 所有结果提取完成！")
    print(f"\n【核心结果：全局{args.target_distinct_periods}个不同主导周期】")
    print(f"{'排名':<6} {'周期值':<10} {'平均振幅（强度）':<15}")
    print("-"*40)
    for i, (p, amp) in enumerate(global_topN_periods, 1):
        print(f"{i:<6} {p:<10} {amp:<15}")
    
    print(f"\n💾 程序调用文件（npy）：")
    print(f"  - 各通道top{args.target_distinct_periods}周期：{npy_channel_topN}")
    print(f"  - 全局top{args.target_distinct_periods}周期：{npy_global_topN}")
    print(f"\n💡 加载示例：")
    print(f"  import numpy as np")
    print(f"  channel_topN = np.load('{npy_channel_topN}', allow_pickle=True).item()")
    print(f"  global_topN = np.load('{npy_global_topN}', allow_pickle=True).tolist()")
    # 修复：将global_topN改为global_topN_periods（与变量名一致）
    print(f"  # 全局{args.target_distinct_periods}个不同周期：{[p for p, _ in global_topN_periods]}")
    print("="*80)

if __name__ == '__main__':
    main()