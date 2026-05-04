# 消融：qty_label_skew，仅「无服务器动量」「无不确定性感知损失」；p=0.35 / 0.70，R=50
# 与 run_ablation_label_skew_strong.ps1 可同时开两个终端分别运行。
# Git Bash 请用：bash run_ablation_qty_label_skew.sh  或  ./run_ablation_qty_label_skew.sh
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python main.py -K 20 -C 0.1 -E 3 -B 50 --test_bs 256 --rounds 50 --dataset multiphase_cva --dataset_args test_frac=0.2 --partition qty_label_skew --modality_hetero_p 0.35 --modality_hetero_min_kept 2 --server_lr 1.0 --server_momentum 0 --lr 1e-3 --lambda_u 0.5 --lambda_ut 0.5 --ut_logits phead --seed 0 --num_workers 0 --device cuda:0 --name ab_nomom_qtyls_p035_r50
python main.py -K 20 -C 0.1 -E 3 -B 50 --test_bs 256 --rounds 50 --dataset multiphase_cva --dataset_args test_frac=0.2 --partition qty_label_skew --modality_hetero_p 0.35 --modality_hetero_min_kept 2 --server_lr 1.0 --server_momentum 0.9 --lr 1e-3 --lambda_u 0 --lambda_ut 0 --ut_logits phead --seed 0 --num_workers 0 --device cuda:0 --name ab_nolu_nout_qtyls_p035_r50

python main.py -K 20 -C 0.1 -E 3 -B 50 --test_bs 256 --rounds 50 --dataset multiphase_cva --dataset_args test_frac=0.2 --partition qty_label_skew --modality_hetero_p 0.70 --modality_hetero_min_kept 2 --server_lr 1.0 --server_momentum 0 --lr 1e-3 --lambda_u 0.5 --lambda_ut 0.5 --ut_logits phead --seed 0 --num_workers 0 --device cuda:0 --name ab_nomom_qtyls_p070_r50
python main.py -K 20 -C 0.1 -E 3 -B 50 --test_bs 256 --rounds 50 --dataset multiphase_cva --dataset_args test_frac=0.2 --partition qty_label_skew --modality_hetero_p 0.70 --modality_hetero_min_kept 2 --server_lr 1.0 --server_momentum 0.9 --lr 1e-3 --lambda_u 0 --lambda_ut 0 --ut_logits phead --seed 0 --num_workers 0 --device cuda:0 --name ab_nolu_nout_qtyls_p070_r50

Write-Host "Done: qty_label_skew ablations (4 runs: nomom / nolu_nout x p035 / p070)."
