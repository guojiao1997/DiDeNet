export CUDA_VISIBLE_DEVICES=0

if [ ! -d "./logs1" ]; then
    mkdir ./logs1
fi

if [ ! -d "./logs1/timemixer" ]; then
    mkdir ./logs1/timemixer
fi
seq_len=96
model_name=TimeMixer

root_path_name=./dataset/
data_path_name=solar_AL.txt
model_id_name=solar_energy
data_name=Solar

random_seed=2021

pred_len=96

down_sampling_layers=3
down_sampling_window=2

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
    --enc_in 137 \
    --e_layers 2 \
    --use_norm 0 \
    --channel_independence 0 \
    --d_model 16 \
    --d_ff 32 \
    --des 'Exp' \
    --task_name 'long_term_forecast' \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/timemixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



pred_len=192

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
    --enc_in 137 \
    --e_layers 2 \
    --use_norm 0 \
    --channel_independence 0 \
    --d_model 16 \
    --d_ff 32 \
    --des 'Exp' \
    --task_name 'long_term_forecast' \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/timemixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



pred_len=336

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
    --enc_in 137 \
    --use_norm 0 \
    --channel_independence 0 \
    --e_layers 2 \
    --d_model 16 \
    --d_ff 32 \
    --des 'Exp' \
    --task_name 'long_term_forecast' \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/timemixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log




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
    --enc_in 137 \
    --use_norm 0 \
    --channel_independence 0 \
    --e_layers 2 \
    --d_model 16 \
    --d_ff 32 \
    --des 'Exp' \
    --task_name 'long_term_forecast' \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/timemixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log