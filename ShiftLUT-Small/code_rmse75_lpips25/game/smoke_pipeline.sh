#!/usr/bin/env bash
set -euo pipefail
BASE=/public/chenqi/shiftlut
CODE=$BASE/code
OP=$(cat "$BASE/operations/latest_restart.txt")
RUN=$OP/smoke
PY=/public/chenqi/GameSR-RSI_S1-S5_Pod_20261106/.venv/bin/python
mkdir -p "$RUN"
trap 'echo "SMOKE_FAILED line=$LINENO"; echo failed > "$RUN/state"' ERR
echo running > "$RUN/state"
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export GAME_CACHE=$BASE/cache TORCH_HOME=$BASE/cache/torch SHIFT_VAL_LIMIT=2 SHIFT_SEED=1234
COMMON=(--trainDir "$GAME_CACHE" --valDir "$GAME_CACHE" --model TinyLUTRE --scale 2 --stack 0 --batchSize 16 --cropSize 48 --lr0 5e-3 --lr1 5e-4 --workerNum 2 --totalIter 2 --startIter 0 --use_shift --valStep 1000 --saveStep 2 --displayStep 1 --msb_base 6 --cnum 16 --logDir "$RUN/logs")
cd "$CODE/Net_train/sr"
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29801 train_ddp_stage1.py "${COMMON[@]}" --expDir "$RUN/stage1"
"$PY" eval_offset_game.py --weights "$RUN/stage1/Model_000002.pth" --out "$RUN/offset_stat" --frames 2 --scale 2 --stacks 0
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29802 train_ddp_stage2.py "${COMMON[@]}" --expDir "$RUN/stage2" --initModel "$RUN/stage1/Model_000002.pth" --offsetDir "$RUN/offset_stat"
cd "$CODE"
"$PY" net2LUT_game.py --weights "$RUN/stage2/Model_000002.pth" --model_py Net_train/sr/model_2.py --lut_dir "$RUN/LUT" --scale 2 --stacks 0 --eps .50
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29803 game/eval_game.py --mode net --model_py Net_train/sr/model_2.py --weights "$RUN/stage2/Model_000002.pth" --out "$RUN/eval_stage2_net" --limit 2
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29804 game/eval_game.py --mode lut --lut_dir "$RUN/LUT" --out "$RUN/eval_lut" --limit 2
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29805 game/benchmark_game.py --mode net --model_py Net_train/sr/model_2.py --weights "$RUN/stage2/Model_000002.pth" --out "$RUN/benchmark_net" --frames 4 --repeats 1 --warmup 1 --min-seconds 1
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29806 game/benchmark_game.py --mode lut --lut_dir "$RUN/LUT" --out "$RUN/benchmark_lut" --frames 4 --repeats 1 --warmup 1 --min-seconds 1
echo completed > "$RUN/state"
echo SMOKE_OK
