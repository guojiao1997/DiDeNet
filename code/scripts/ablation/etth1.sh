export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./logs_ablation" ]; then
    mkdir ./logs_ablation
fi

if [ ! -d "./logs_ablation/5_lookback-48" ]; then
    mkdir ./logs_ablation/5_lookback-48
fi
seq_len=48
model_name=PatchMLP

root_path_name=./dataset/
data_path_name=ETTh1.csv
model_id_name=ETTh1
data_name=ETTh1

random_seed=2021


pred_len=96

python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7\
    --e_layers 2 \
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_ablation/5_lookback-48/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



pred_len=720

python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --e_layers 2 \
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_ablation/5_lookback-48/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log