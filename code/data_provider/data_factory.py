from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Pred, Dataset_Solar
from torch.utils.data import DataLoader

'''该代码文件时根据传入的参数和标志(如 train, test, pred)来提供相应的数据集和数据加载器。'''
# 定义一个字典，将数据集名称映射到对应的数据集类
data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'Solar': Dataset_Solar,
    'custom': Dataset_Custom,
}

# 定义数据提供函数，根据传入的参数和标志返回数据集和数据加载器
def data_provider(args, flag):
    Data = data_dict[args.data] # args.data是数据集类型，默认值是ETTh1。这段代码是根据“ETTh1”来取得其对应的值，如：Dataset_ETT_hour
    # 判断是否使用时间特征编码
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        '''--------------------------------------------------'''
        shuffle_flag = False # 推测：是否打乱数据顺序
        drop_last = True # 推测：是否随机丢弃神经元
        '''--------------------------------------------------'''
        batch_size = args.batch_size # 批次大小
        freq = args.freq # 时间特征编码的一个参数，默认值为h，代表hourly
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        Data = Dataset_Pred # Dataset_Pred是data_loader.py文件中定义的用于数据预测的类。
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    # 在数据传入模型前，对数据的一些设置。
    data_set = Data( # 注意此时的Data是dataset_pred
        root_path=args.root_path, # root_path: default='./dataset/', help='root path of the data file
        data_path=args.data_path, # data_path: default='ETTh1.csv', help='data file'
        flag=flag, # flag:train,test,pred
        size=[args.seq_len, args.label_len, args.pred_len],
        # seq_len', type=int, default=336, help='input sequence length
        # label_len', type=int, default=48, help='start token length
        # pred_len', type=int, default=96, help='prediction sequence length
        features=args.features, # features:help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
        target=args.target, # target:target feature in S or MS task
        timeenc=timeenc, # 是否使用时间编码
        freq=freq # 时间编码参数
    )
    print(flag, len(data_set))# 打印阶段名和窗口数量，实验时候看到的train 8209 val:2849 test:2849 
    data_loader = DataLoader(# data_set 是仓库，dataloader 是送货员
        data_set,
        batch_size=batch_size,  # 每次取多少个窗口
        shuffle=shuffle_flag,# 取之前洗不洗牌
        num_workers=args.num_workers,# 几个子进程并行加载数据
        drop_last=drop_last)# 末尾不够一个批次的窗口丢不丢
    return data_set, data_loader
# run_longExp 参数 → data_provider 选类、实例化 → Dataset 备好数据
       # → DataLoader 按 batch 送货 → exp_main 训练循环消费



