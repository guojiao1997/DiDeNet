if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=512
model_name=MPCformer_v6

root_path_name=./dataset/
data_path_name=ETTm2.csv
model_id_name=ETTm2
data_name=ETTm2

random_seed=2021

pred_len=96

CUDA_VISIBLE_DEVICES=1 python -u run_longExp.py \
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
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --lradj 'TST'\
    --pct_start 0.4 \
    --patch_len1 16 \
    --patch_len2 42 \
    --stride1 8 \
    --stride2 24 \
    --hidden_layer 128 \
    --patience 20 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 128 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 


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
    --enc_in 7 \
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --lradj 'TST'\
    --pct_start 0.4 \
    --patch_len1 16 \
    --patch_len2 24 \
    --stride1 8 \
    --stride2 32 \
    --hidden_layer 256 \
    --patience 20 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 128 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --enc_in 7 \
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --lradj 'TST'\
    --pct_start 0.4 \
    --patch_len1 12 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 8 \
    --hidden_layer 256 \
    --patience 20 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 128 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --lradj 'TST'\
    --pct_start 0.4 \
    --patch_len1 16 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 64 \
    --hidden_layer 7 \
    --patience 20 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 128 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 
