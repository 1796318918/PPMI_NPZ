#for PPMI
#tasks=("NCvsProdromalvsPD" "NCvsPD" "NCvsProdromal" "ProdromalvsPD")

#for ADNI
#tasks=("CNvsEMCIvsLMCI" "CNvsEMCI" "CNvsLMCI" "EMCIvsLMCI")

#work_type=("Contrastive" "Graph" "SingleModal" "DoubleModal" "NewContrastive")
python visual.py --work_type NewContrastive --model_name FinalDesign --task NCvsProdromalvsPD --dataset PPMI --sample_ratio 0.9 #--fold 1
#fold可以不指定，这样就所有折的模型都会可视化，注意同一个模型最好只保留一次权重