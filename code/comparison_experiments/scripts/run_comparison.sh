export CUDA_VISIBLE_DEVICES=0

BASE_DIR="/mnt/ha/bd2/4.MPCformer"
EXP_DIR="$BASE_DIR/comparison_experiments"
LOG_DIR="$EXP_DIR/logs"
RESULTS_DIR="$EXP_DIR/results"

mkdir -p $LOG_DIR
mkdir -p $RESULTS_DIR

PYTHON="/mnt/ha/bd2/miniconda3/envs/mygpu/bin/python"

MODELS=("xPatch" "PatchMLP" "iTransformer")

DATASETS=(
    "ETTh1|ETTh1.csv|ETTh1|7"
    "weather|weather.csv|custom|21"
)

SEQ_LENS=(48 96 192 336 512 720)
PRED_LENS=(96 720)

RANDOM_SEED=2021

run_experiment() {
    local model_name=$1
    local model_id_name=$2
    local data_path_name=$3
    local data_name=$4
    local enc_in=$5
    local seq_len=$6
    local pred_len=$7
    local d_model=$8
    local d_ff=$9
    local hidden_layer=${10}
    local e_layers=${11}
    local n_heads=${12}

    local log_file="$LOG_DIR/${model_name}_${model_id_name}_${seq_len}_${pred_len}.log"
    
    if [ -f "$log_file" ]; then
        echo "Skipping $model_name $model_id_name seq_len=$seq_len pred_len=$pred_len (log exists)"
        return
    fi

    echo "Running $model_name $model_id_name seq_len=$seq_len pred_len=$pred_len ..."

    $PYTHON -u $BASE_DIR/run_longExp.py \
        --random_seed $RANDOM_SEED \
        --is_training 1 \
        --root_path $BASE_DIR/dataset/ \
        --data_path $data_path_name \
        --model_id "${model_id_name}_${seq_len}_${pred_len}" \
        --model $model_name \
        --data $data_name \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in $enc_in \
        --e_layers $e_layers \
        --n_heads $n_heads \
        --d_model $d_model \
        --d_ff $d_ff \
        --dropout 0.1 \
        --fc_dropout 0.05 \
        --head_dropout 0 \
        --des 'ComparisonExp' \
        --hidden_layer $hidden_layer \
        --patience 10 \
        --train_epochs 100 \
        --itr 1 \
        --batch_size 64 \
        --learning_rate 0.0001 \
        --label_len 48 \
        --use_norm 1 \
        --revin 1 \
        --affine 0 \
        --subtract_last 0 \
        --decomposition 1 \
        --kernel_size 25 \
        --Md 1 \
        --decomp_kernel 17 \
        --individual 0 \
        --embed_type 0 \
        --embed timeF \
        --activation gelu \
        --distil \
        --lradj type3 \
        --pct_start 0.3 \
        > "$log_file" 2>&1

    echo "Finished $model_name $model_id_name seq_len=$seq_len pred_len=$pred_len"
}

for model_name in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        IFS='|' read -r model_id_name data_path_name data_name enc_in <<< "$dataset"
        
        case $model_name in
            "xPatch")
                d_model=128
                d_ff=256
                hidden_layer=128
                e_layers=2
                n_heads=8
                ;;
            "PatchMLP")
                d_model=1024
                d_ff=2048
                hidden_layer=128
                e_layers=2
                n_heads=8
                ;;
            "iTransformer")
                d_model=512
                d_ff=2048
                hidden_layer=128
                e_layers=2
                n_heads=8
                ;;
        esac

        for seq_len in "${SEQ_LENS[@]}"; do
            for pred_len in "${PRED_LENS[@]}"; do
                run_experiment "$model_name" "$model_id_name" "$data_path_name" "$data_name" "$enc_in" "$seq_len" "$pred_len" "$d_model" "$d_ff" "$hidden_layer" "$e_layers" "$n_heads"
            done
        done
    done
done

echo "All experiments completed!"
