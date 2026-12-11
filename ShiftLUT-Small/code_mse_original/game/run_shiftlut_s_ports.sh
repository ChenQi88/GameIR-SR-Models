#!/bin/bash
# ShiftLUT-S (stack 0) on GameIR x2, official two-stage recipe, 2 GPUs x batch16 = global batch 32.
# Usage: bash game/run_shiftlut_s.sh [TOTAL_ITER]   (default 200000, as in the paper / official scripts)
set -euo pipefail
TOTAL=${1:-200000}
TAG=${TAG:-shiftlut_s_x2}
BASE=/public/sunliang/chenqi/shiftlut
CODE=$BASE/code
RUN=$BASE/runs/$TAG
VENV=/public/sunliang/GameSR-RSI_S1-S5_Pod_20261106/.venv/bin
export CUDA_VISIBLE_DEVICES=${GPUS:-6,7}
export OMP_NUM_THREADS=10
export GAME_CACHE=$BASE/cache
VAL=${VAL:-10000}
PB=${PB:-29610}
COMMON="--trainDir $GAME_CACHE --valDir $GAME_CACHE --model TinyLUTRE --scale 2 --stack 0 --batchSize 16 --cropSize 48 --lr0 5e-3 --lr1 5e-4 \
 --workerNum 4 --totalIter $TOTAL --use_shift --valStep $VAL --saveStep $VAL --msb_base 6 --cnum 16"
mkdir -p $RUN
echo "START $(date -Is) total=$TOTAL gpus=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader

cd $CODE/Net_train/sr
if [ ! -f $RUN/stage1/Model_$(printf %06d $TOTAL).pth ]; then
  $VENV/torchrun --nproc_per_node=2 --master_port=$((PB+1)) train_ddp_stage1.py $COMMON \
    --expDir $RUN/stage1 --logDir $RUN/logs
fi
echo "STAGE1_DONE $(date -Is)"

$VENV/python eval_offset_game.py --weights $RUN/stage1/Model_$(printf %06d $TOTAL).pth \
  --out $RUN/offset_stat --scale 2 --stacks 0 --frames 200
echo "OFFSET_DONE $(date -Is)"

if [ ! -f $RUN/stage2/Model_$(printf %06d $TOTAL).pth ]; then
  $VENV/torchrun --nproc_per_node=2 --master_port=$((PB+2)) train_ddp_stage2.py $COMMON \
    --expDir $RUN/stage2 --logDir $RUN/logs \
    --initModel $RUN/stage1/Model_$(printf %06d $TOTAL).pth --offsetDir $RUN/offset_stat
fi
echo "STAGE2_DONE $(date -Is)"

cd $CODE
$VENV/python net2LUT_game.py --weights $RUN/stage2/Model_$(printf %06d $TOTAL).pth \
  --model_py Net_train/sr/model_2.py --lut_dir $RUN/LUT --scale 2 --stacks 0 --eps 0.50
echo "LUT_DONE $(date -Is)"

SAVE=1021,1484,728,1153,628
$VENV/torchrun --nproc_per_node=2 --master_port=$((PB+3)) game/eval_game.py --mode net --model_py Net_train/sr/model_1.py \
  --weights $RUN/stage1/Model_$(printf %06d $TOTAL).pth --out $RUN/eval_stage1_net
$VENV/torchrun --nproc_per_node=2 --master_port=$((PB+4)) game/eval_game.py --mode net --model_py Net_train/sr/model_2.py \
  --weights $RUN/stage2/Model_$(printf %06d $TOTAL).pth --out $RUN/eval_stage2_net --save_ids $SAVE
$VENV/torchrun --nproc_per_node=2 --master_port=$((PB+5)) game/eval_game.py --mode lut --lut_dir $RUN/LUT \
  --out $RUN/eval_lut --save_ids $SAVE
echo "ALL_DONE $(date -Is)"
