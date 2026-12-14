export CUDA_VISIBLE_DEVICES=1,2,3
task="NCvsProdromalvsPD"
model="FinalDesign"
subjects=("003101" "003102" "003104" "003105" "003106" "003107" "003108" "003111")
event="0m"
for subject in "${subjects[@]}"; do
  python nilearn_workflow.py \
  --model_name "$model" --task "$task" \
  --dataset PPMI \
  --subject "$subject" \
  --event "$event" \
  --fold 1
done
