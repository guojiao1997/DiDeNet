export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./logs1" ]; then
    mkdir ./logs1
fi

if [ ! -d "./logs1/cyclesmixer" ]; then
    mkdir ./logs1/cyclesmixer
fi

seq_len=96
model_name=CyclesMixer

root_path_name=./dataset/
data_path_name=traffic.csv
model_id_name=traffic
data_name=custom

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
    --enc_in 862 \
    --e_layers 2 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --cycle_lens 24 \
    --dropout 0.1 \
    --d_embed 512 \
    --itr 1 --batch_size 8 --learning_rate 0.0001 >logs1/cyclesmixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --enc_in 862 \
    --e_layers 2 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --cycle_lens 24 \
    --dropout 0.1 \
    --d_embed 512 \
    --itr 1 --batch_size 8 --learning_rate 0.0001 >logs1/cyclesmixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 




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
    --enc_in 862 \
    --e_layers 2 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --cycle_lens 24 \
    --dropout 0.1 \
    --d_embed 512 \
    --itr 1 --batch_size 8 --learning_rate 0.0001 >logs1/cyclesmixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 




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
    --enc_in 862 \
    --e_layers 2 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --cycle_lens 24 \
    --dropout 0.1 \
    --d_embed 512 \
    --itr 1 --batch_size 8 --learning_rate 0.0001 >logs1/cyclesmixer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 