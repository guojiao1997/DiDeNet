export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./logs1" ]; then
    mkdir ./logs1
fi

if [ ! -d "./logs1/itransformer" ]; then
    mkdir ./logs1/itransformer
fi
seq_len=96
model_name=iTransformer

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
    --e_layers 2 \
    --d_model 512 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/itransformer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --d_model 512 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/itransformer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --e_layers 2 \
    --d_model 512 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/itransformer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log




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
    --e_layers 2 \
    --d_model 512 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/itransformer/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log