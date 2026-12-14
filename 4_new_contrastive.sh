export CUDA_VISIBLE_DEVICES=1,2,3
#for PPMI
#tasks=("NCvsProdromalvsPD" "NCvsPD" "NCvsProdromal" "ProdromalvsPD")

#for ADNI
#tasks=(CNvsEMCIvsLMCI "CNvsEMCI" "CNvsLMCI" "EMCIvsLMCI")

# test
tasks=("CNvsEMCIvsLMCI")

models=("NewContrastive" )
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
    python main.py \
    --work_type NewContrastive \
    --epochs 200 --bs 16 --num_workers 4 --lr 0.0005 \
    --model_name "$model" --task "$task" \
    --debug 0 \
    --k_folds 5 \
    --pick_metric_name accuracy \
    --val_start 1 --val_interval 1 \
    --early_stop_start 100 --patience 10 \
    --dataset ADNI
    done
done
