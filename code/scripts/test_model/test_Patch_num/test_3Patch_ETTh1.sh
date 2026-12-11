export CUDA_VISIBLE_DEVICES=0
if [ ! -d "./logstestmodel" ]; then
    mkdir ./logstestmodel
fi

if [ ! -d "./logstestmodel/testPatch_num3" ]; then
    mkdir ./logstestmodel/testPatch_num3
fi
seq_len=96
model_name=MPCformer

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
  --enc_in 7 \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 16 \
  --d_ff 128 \
  --dropout 0.3\
  --fc_dropout 0.3\
  --head_dropout 0\
  --des 'Exp' \
  --patch_len1 8 \
  --patch_len2 16 \
  --patch_len3 24 \
  --stride1 4 \
  --stride2 8 \
  --stride3 12 \
  --hidden_layer 512 \
  --patience 100 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 >logstestmodel/testPatch_num3/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log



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
  --n_heads 4 \
  --d_model 16 \
  --d_ff 128 \
  --dropout 0.3 \
  --fc_dropout 0.3 \
  --head_dropout 0 \
  --des 'Exp' \
  --patch_len1 8 \
  --patch_len2 16 \
  --patch_len3 24 \
  --stride1 4 \
  --stride2 8 \
  --stride3 12 \
  --hidden_layer 128 \
  --patience 100 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 >logstestmodel/testPatch_num3/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log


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
  --n_heads 4 \
  --d_model 16 \
  --d_ff 128 \
  --dropout 0.3\
  --fc_dropout 0.3\
  --head_dropout 0\
  --des 'Exp' \
  --patch_len1 8 \
  --patch_len2 16 \
  --patch_len3 24 \
  --stride1 4 \
  --stride2 8 \
  --stride3 12 \
  --hidden_layer 1024 \
  --patience 100 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 >logstestmodel/testPatch_num3/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log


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
  --n_heads 4 \
  --d_model 16 \
  --d_ff 128 \
  --dropout 0.3\
  --fc_dropout 0.3\
  --head_dropout 0\
  --des 'Exp' \
  --patch_len1 12 \
  --patch_len2 16 \
  --patch_len3 24 \
  --stride1 8 \
  --stride2 8 \
  --stride3 12 \
  --hidden_layer 1024 \
  --patience 100 \
  --itr 1 --batch_size 128 --learning_rate 0.0001 >logstestmodel/testPatch_num3/$model_name'_'$model_id_name'_'$seq_len'_'$pred_len.log