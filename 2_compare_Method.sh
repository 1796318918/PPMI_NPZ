export CUDA_VISIBLE_DEVICES=1,2,3
#for PPMI

models=("UAF" "MSAS" "HAMMF" "ViT" "SwinUNETR" "slowfast" "C3D")

tasks=("NCvsProdromalvsPD")
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
    python main.py \
    --work_type DoubleModal \
    --epochs 50 --bs 16 --num_workers 4 --lr 0.005 \
    --model_name "$model" --task "$task" \
    --debug 0 \
    --transform 1 \
    --k_folds 5 \
    --pick_metric_name accuracy \
    --val_start 10 --val_interval 1 \
    --early_stop_start 10 --patience 10 \
    --dataset PPMI
    done
done


#for ADNI
tasks=("CNvsEMCIvsLMCI")
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
    python main.py \
    --work_type DoubleModal \
    --epochs 50 --bs 16 --num_workers 4 --lr 0.005 \
    --model_name "$model" --task "$task" \
    --debug 0 \
    --transform 1 \
    --k_folds 5 \
    --pick_metric_name accuracy \
    --val_start 10 --val_interval 1 \
    --early_stop_start 10 --patience 10 \
    --dataset ADNI
    done
done