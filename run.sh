export CUDA_VISIBLE_DEVICES=1,2,3

models=("3D_ResNet18" "3D_ResNet10" "3D_ResNet34" "3D_ResNet50")
for model in "${models[@]}"; do
  python main.py \
  --work_type DoubleModal \
  --epochs 50 --bs 12 --num_workers 4 --lr 0.001 \
  --model_name "$model" --task CNvsEMCIvsLMCI \
  --debug 0 \
  --k_folds 4 \
  --pick_metric_name accuracy \
  --val_start 10 --val_interval 1 \
  --early_stop_start 20 --patience 10 \
  --dataset ADNI
  python main.py \
  --work_type DoubleModal \
  --epochs 50 --bs 12 --num_workers 4 --lr 0.001 \
  --model_name "$model" --task NCvsProdromalvsPD \
  --debug 0 \
  --k_folds 4 \
  --pick_metric_name accuracy \
  --val_start 10 --val_interval 1 \
  --early_stop_start 20 --patience 10 \
  --dataset PPMI
done
