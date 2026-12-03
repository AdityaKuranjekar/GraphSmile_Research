#!/bin/bash
# p11 smoke: every idea on one modal set for 2 epochs. Usage: p11_smoke.sh <modals> <gpu>
source /DATA/rashmi_2521cs34/miniconda3/etc/profile.d/conda.sh; conda activate graphsmile
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /DATA/rashmi_2521cs34/GS_p11; mkdir -p smoke
m=$1; g=$2
BASE="--classify emotion --dataset IEMOCAP --textf_mode textf0 --loss_type emo_sen_sft --lr 1e-04 --batch_size 16 --hidden_dim 512 --drop 0.2 --l2 1e-3 --heter_n_layers 7 7 7 --shift_win 19 --lambd 1.0 1.0 0.7 --win 17 17"
C="--seed 1 --clean_valid --select_on valid --epochs 2 --modals $m"
BT=smoke/base_$m.pk; DT=smoke/D_$m.pk
run() { n=$1; shift; python -u run.py --gpu $g --port $((19000+RANDOM%900)) $BASE $C "$@" > smoke/${n}_$m.log 2>&1; echo "$n $m exit=$? $(grep -c RESULT_JSON smoke/${n}_$m.log) $(grep AUX_TERMS smoke/${n}_$m.log | tail -1)"; }
run base --dump_teacher $BT
run Dteach --win -1 -1 --dump_teacher $DT
run A --branch_sd 1 --sd_tau 2
run B --depth_sd 0.3 --depth_ce 0.3
run C --rel_kd 1000 --teacher_path $BT
run D --emo_kd 1.0 --emo_kd_tau 2 --teacher_path $DT
run F --emo_kd 1.0 --emo_kd_tau 2 --emo_kd_cw --teacher_path $BT
run LA --logit_adj 1.0
run ABCDF --branch_sd 1 --sd_tau 2 --depth_sd 0.3 --depth_ce 0.3 --rel_kd 1000 --emo_kd 1.0 --emo_kd_tau 2 --emo_kd_cw --teacher_path $DT
