export CUDA_VISIBLE_DEVICES=0
if [ ! -d "./logstestmodel" ]; then
    mkdir ./logstestmodel
fi

if [ ! -d "./logstestmodel/testPatch_num2" ]; then
    mkdir ./logstestmodel/testPatch_num2
fi
seq_len=96
model_name=MPCformer

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=Electricity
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
    --enc_in 321 \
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
    --patch_len1 16 \
    --patch_len2 32 \
    --stride1 8 \
    --stride2 24 \
    --hidden_layer 8 \
    --itr 1 --batch_size 32 --learning_rate 0.0001 >logstestmodel/testPatch_num2/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 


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
    --enc_in 321 \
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
    --patch_len1 16 \
    --patch_len2 32 \
    --stride1 8 \
    --stride2 16 \
    --hidden_layer 256 \
    --itr 1 --batch_size 32 --learning_rate 0.0001 >logstestmodel/testPatch_num2/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 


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
    --enc_in 321 \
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
    --patch_len1 16 \
    --patch_len2 32 \
    --stride1 8 \
    --stride2 16 \
    --hidden_layer 256 \
    --itr 1 --batch_size 32 --learning_rate 0.0001 >logstestmodel/testPatch_num2/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 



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
    --enc_in 321 \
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
    --patch_len1 16 \
    --patch_len2 64 \
    --stride1 8 \
    --stride2 32 \
    --hidden_layer 256 \
    --itr 1 --batch_size 32 --learning_rate 0.0001 >logstestmodel/testPatch_num2/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log 