export CUDA_VISIBLE_DEVICES=1,2,3
tasks=("NCvsProdromalvsPD" "CNvsEMCIvsLMCI")
models=("FinalDesign" )
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
    python main.py \
    --work_type NewContrastive \
    --epochs 50 --bs 12 --num_workers 4 --lr 0.0005 \
    --model_name "$model" --task "$task" \
    --debug 0 \
    --k_folds 5 \
    --pick_metric_name accuracy \
    --val_start 10 --val_interval 1 \
    --early_stop_start 20 --patience 10 \
    --dataset PPMI
    done
done

tasks=("NCvsPD" "NCvsProdromal" "ProdromalvsPD" "CNvsEMCI" "CNvsLMCI" "EMCIvsLMCI")
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
    python main.py \
    --work_type NewContrastive \
    --epochs 50 --bs 12 --num_workers 4 --lr 0.0005 \
    --model_name "$model" --task "$task" \
    --debug 0 \
    --k_folds 5 \
    --pick_metric_name accuracy \
    --val_start 10 --val_interval 1 \
    --early_stop_start 20 --patience 10 \
    --dataset ADNI
    done
done
