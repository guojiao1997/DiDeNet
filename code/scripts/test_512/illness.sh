if [ ! -d "./logsnew" ]; then
    mkdir ./logsnew
fi

if [ ! -d "./logsnew/LongForecasting" ]; then
    mkdir ./logsnew/LongForecasting
fi
seq_len=104
model_name=MPCformer

root_path_name=./dataset/
data_path_name=national_illness.csv
model_id_name=national_illness
data_name=custom

random_seed=2021


pred_len=24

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
    --n_heads 4 \
    --d_model 16 \
    --d_ff 128 \
    --dropout 0.3\
    --fc_dropout 0.3\
    --head_dropout 0\
    --patch_len1 24 \
    --patch_len2 32 \
    --stride1 2 \
    --stride2 32 \
    --hidden_layer 16 \
    --patience 100 \
    --des 'Exp' \
    --lradj 'constant'\
    --itr 1 --batch_size 16 --learning_rate 0.0025 >logsnew/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 


pred_len=36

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
    --n_heads 4 \
    --d_model 16 \
    --d_ff 128 \
    --dropout 0.3\
    --fc_dropout 0.3\
    --head_dropout 0\
    --patch_len1 24 \
    --patch_len2 32 \
    --stride1 2 \
    --stride2 32 \
    --hidden_layer 24 \
    --patience 100 \
    --des 'Exp' \
    --lradj 'constant'\
    --itr 1 --batch_size 16 --learning_rate 0.0025 >logsnew/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log


pred_len=48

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
    --n_heads 4 \
    --d_model 16 \
    --d_ff 128 \
    --dropout 0.3\
    --fc_dropout 0.3\
    --head_dropout 0\
    --patch_len1 16 \
    --patch_len2 16 \
    --stride1 8 \
    --stride2 24 \
    --hidden_layer 16 \
    --patience 100 \
    --des 'Exp' \
    --lradj 'constant'\
    --itr 1 --batch_size 16 --learning_rate 0.0025 >logsnew/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log


pred_len=60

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
    --n_heads 4 \
    --d_model 16 \
    --d_ff 128 \
    --dropout 0.3\
    --fc_dropout 0.3\
    --head_dropout 0\
    --patch_len1 24 \
    --patch_len2 64 \
    --stride1 2 \
    --stride2 64 \
    --hidden_layer 1024 \
    --patience 100 \
    --des 'Exp' \
    --lradj 'constant'\
    --itr 1 --batch_size 16 --learning_rate 0.0025 >logsnew/LongForecasting/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log


