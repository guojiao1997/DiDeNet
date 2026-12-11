export CUDA_VISIBLE_DEVICES=1

if [ ! -d "./logs1" ]; then
    mkdir ./logs1
fi

if [ ! -d "./logs1/patchmlp" ]; then
    mkdir ./logs1/patchmlp
fi
seq_len=512
model_name=PatchMLP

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
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/patchmlp/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/patchmlp/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/patchmlp/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log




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
    --d_model 1024 \
    --d_ff 2048 \
    --des 'Exp' \
    --train_epochs 10\
    --patience 3\
    --hidden_layer 128 \
    --itr 1 --batch_size 64 --learning_rate 0.0001 >logs1/patchmlp/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log