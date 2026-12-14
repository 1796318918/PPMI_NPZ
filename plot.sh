#for PPMI
#tasks=("NCvsProdromalvsPD" "NCvsPD" "NCvsProdromal" "ProdromalvsPD")

#for ADNI
#tasks=(CNvsEMCIvsLMCI "CNvsEMCI" "CNvsLMCI" "EMCIvsLMCI")

# test
tasks=("NCvsProdromalvsPD")

#models=("NewContrastive" )
models=("NewContrastive" )
python ./results/plot.py --task ${tasks[0]} --model ${models[0]}