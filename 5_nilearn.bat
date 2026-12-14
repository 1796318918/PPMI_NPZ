@echo off
REM -------------------------------
REM 环境变量设置
REM -------------------------------
set CUDA_VISIBLE_DEVICES=1,2,3

REM -------------------------------
REM 参数配置
REM -------------------------------
set task=NCvsProdromalvsPD
set model=FinalDesign
set event=0m

REM -------------------------------
REM 主体循环
REM -------------------------------
REM 定义 subjects 列表
set subjects=003101 003102 003104 003105 003106 003107 003108 003111 003112 003114

REM 遍历每一个 subject
for %%i in (%subjects%) do (
    echo Subject: %%i
    python nilearn_workflow.py ^
    --model_name %model% ^
    --task %task% ^
    --dataset PPMI ^
    --subject %%i ^
    --event %event% ^
    --fold 1
)

echo Finished
pause