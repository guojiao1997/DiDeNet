if [ ! -d "./logsnew" ]; then
    mkdir ./logsnew
fi

if [ ! -d "./logsnew/LongForecasting" ]; then
    mkdir ./logsnew/LongForecasting
fi
seq_len=512
model_name=MPCformer_v6

root_path_name=./dataset/
data_path_name=solar_AL.txt
model_id_name=solar_energy
data_name=Solar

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
    --enc_in 137 \
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --patch_len1 8 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 8 \
    --hidden_layer 128 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --patch_len1 8 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 8 \
    --hidden_layer 1024 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --patch_len1 8 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 8 \
    --hidden_layer 1024 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 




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
    --e_layers 3 \
    --n_heads 16 \
    --d_model 128 \
    --d_ff 256 \
    --dropout 0.2\
    --fc_dropout 0.2\
    --head_dropout 0\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.2\
    --patch_len1 12 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 8 \
    --hidden_layer 512 \
    --channel_mix 1 --checkpoints ./checkpoints_v6/ --itr 1 --batch_size 64 --learning_rate 0.0001 >logs_v6/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log