"""Detached two-GPU training -> offset -> training -> LUT -> metrics pipeline (RMSE 75% + LPIPS 25%)."""
import argparse
import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from gpu_metrics import Nvml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def summarize_telemetry(run):
    path = run / 'gpu_telemetry.csv'
    if not path.exists():
        return
    groups = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            key = (row['phase'], int(row['physical_gpu']))
            group = groups.setdefault(key, {'first': row, 'last': row, 'samples': 0, 'power_sum': 0.,
                                             'power_peak': 0., 'memory_peak': 0., 'integrated_j': 0.})
            current_power = float(row['power_w'])
            previous = group['last']
            dt = float(row['unix_seconds']) - float(previous['unix_seconds'])
            group['integrated_j'] += dt * (current_power + float(previous['power_w'])) / 2
            group['last'] = row
            group['samples'] += 1
            group['power_sum'] += current_power
            group['power_peak'] = max(group['power_peak'], current_power)
            group['memory_peak'] = max(group['memory_peak'], float(row['memory_used_mib']))
    rows = []
    for (phase, gpu), group in groups.items():
        first, last = group['first'], group['last']
        counter = bool(first['total_energy_j'] and last['total_energy_j'])
        energy = float(last['total_energy_j']) - float(first['total_energy_j']) if counter else group['integrated_j']
        rows.append({'phase': phase, 'physical_gpu': gpu, 'samples': group['samples'],
                     'sampled_window_seconds': float(last['unix_seconds']) - float(first['unix_seconds']),
                     'device_energy_j': energy, 'energy_source': 'nvml_total_energy_counter' if counter else 'power_integral',
                     'power_sample_mean_w': group['power_sum'] / group['samples'], 'power_peak_w': group['power_peak'],
                     'memory_peak_mib': group['memory_peak']})
    if rows:
        with (run / 'gpu_phase_summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (run / 'gpu_phase_summary.json').write_text(json.dumps({'rows': rows,
            'protocol': 'Whole-device gross energy; per-phase sample coverage excludes at most one sampling interval at each boundary; 0.5 second target sampling interval.'}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--iterations', type=int, required=True)
    ap.add_argument('--gpus', required=True)
    ap.add_argument('--port-base', type=int, required=True)
    ap.add_argument('--val-step', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--cache', default='/tmp/shiftlut_cache')
    ap.add_argument('--stacks', type=int, choices=[0, 1, 7], default=0,
                    help='ShiftLUT variant: 0=Small, 1=Medium, 7=Large')
    args = ap.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]
    if len(gpus) != 2 or len(set(gpus)) != 2:
        raise ValueError('Exactly two different physical GPUs are required')
    run = BASE / 'runs' / args.tag
    run.mkdir(parents=True, exist_ok=True)
    lock_handles = []
    for gpu in gpus:
        handle = open(f'/tmp/shiftlut-gpu-{gpu}.lock', 'a')
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_handles.append(handle)
    if (run / 'status.json').exists():
        raise RuntimeError(f'{run} already has a status file; refusing implicit resume')
    env = os.environ.copy()
    env.pop('SHIFT_VAL_LIMIT', None)
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               GAME_CACHE=str(args.cache), SHIFT_SEED=str(args.seed),
               OMP_NUM_THREADS='8', PYTHONUNBUFFERED='1', MPLBACKEND='Agg',
               TORCH_HOME=str(BASE / 'cache' / 'torch'))
    state = {
        'state': 'starting', 'phase': 'setup', 'pid': os.getpid(), 'started_utc': utc(), 'updated_utc': utc(),
        'tag': args.tag, 'physical_gpus': gpus, 'iterations_per_stage': args.iterations, 'seed': args.seed,
        'train_frames': 13440, 'validation_frames_final': 1500, 'validation_frames_monitor': 100,
        'global_batch_size': 32, 'scale': 2, 'stacks': args.stacks, 'eas_epsilon': .5, 'world_size': 2,
        'model_variant': {0: 'Small', 1: 'Medium', 7: 'Large'}[args.stacks],
        'loss': {
            'formula': 'L = 0.75 * RMSE/0.03 + 0.25 * LPIPS_alex/0.10',
            'a_ssim_pct': 0, 'b_lpips_pct': 25, 'rmse_pct': 75,
            'ref_rmse': 0.03, 'ref_lpips': 0.10, 'rmse_eps': 1e-8,
            'lpips_net': 'alex', 'rgb_channels': 3,
        },
        'cache_dir': str(args.cache),
        'code_dir': str(ROOT),
    }
    (run / 'run.pid').write_text(str(os.getpid()))
    (run / 'config.json').write_text(json.dumps(state, indent=2))
    stop = threading.Event()
    child = None
    telemetry_errors = []

    def save_status():
        state['updated_utc'] = utc()
        temporary = run / 'status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(run / 'status.json')

    def telemetry():
        try:
            meter = Nvml(gpus)
            fields = ['timestamp_utc', 'unix_seconds', 'phase', 'physical_gpu', 'power_w', 'total_energy_j',
                      'memory_used_mib', 'gpu_util_pct', 'memory_util_pct']
            with (run / 'gpu_telemetry.csv').open('w', newline='', buffering=1) as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                while not stop.is_set():
                    for gpu in gpus:
                        writer.writerow({'timestamp_utc': utc(), 'unix_seconds': time.time(), 'phase': state['phase'],
                                         'physical_gpu': gpu, **meter.snapshot(gpu)})
                    handle.flush()
                    stop.wait(.5)
            meter.close()
        except Exception as exc:
            telemetry_errors.append(repr(exc))
            print('TELEMETRY_ERROR', repr(exc), flush=True)

    def terminate(signum, frame):
        if child is not None and child.poll() is None:
            child.terminate()
        raise KeyboardInterrupt(f'Received signal {signum}')

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    Nvml(gpus).close()
    monitor = threading.Thread(target=telemetry, daemon=True)
    monitor.start()
    save_status()

    def execute(phase, command, cwd=ROOT):
        nonlocal child
        if telemetry_errors:
            raise RuntimeError(telemetry_errors)
        state.update(state='running', phase=phase, command=command)
        save_status()
        print(f'PHASE_START {utc()} {phase}', flush=True)
        started = time.perf_counter()
        child = subprocess.Popen(command, cwd=cwd, env=env)
        state['child_pid'] = child.pid
        save_status()
        code = child.wait()
        record = {'phase': phase, 'finished_utc': utc(), 'elapsed_seconds': time.perf_counter() - started, 'exit_code': code}
        with (run / 'phases.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        if code:
            raise RuntimeError(f'{phase} failed with exit code {code}')
        if telemetry_errors:
            raise RuntimeError(telemetry_errors)
        print(f'PHASE_DONE {utc()} {phase}', flush=True)

    def distributed(port, script, arguments):
        return [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=2',
                f'--master_port={port}', str(script), *map(str, arguments)]

    common = ['--trainDir', args.cache, '--valDir', args.cache, '--model', 'TinyLUTRE', '--scale', 2,
              '--stack', args.stacks, '--batchSize', 16, '--cropSize', 48, '--lr0', '5e-3', '--lr1', '5e-4',
              '--workerNum', 4, '--totalIter', args.iterations, '--startIter', 0, '--use_shift',
              '--valStep', args.val_step, '--saveStep', args.val_step, '--displayStep', 100,
              '--msb_base', 6, '--cnum', 16, '--logDir', run / 'logs']
    weight1 = run / 'stage1' / f'Model_{args.iterations:06d}.pth'
    weight2 = run / 'stage2' / f'Model_{args.iterations:06d}.pth'
    try:
        execute('train_stage1', distributed(args.port_base + 1, ROOT / 'Net_train/sr/train_ddp_stage1.py',
                common + ['--expDir', run / 'stage1']), ROOT / 'Net_train/sr')
        execute('collect_offsets_train200', [sys.executable, 'eval_offset_game.py', '--weights', str(weight1),
                '--out', str(run / 'offset_stat'), '--scale', '2', '--stacks', str(args.stacks),
                '--frames', '200', '--cache', str(args.cache)], ROOT / 'Net_train/sr')
        execute('train_stage2', distributed(args.port_base + 2, ROOT / 'Net_train/sr/train_ddp_stage2.py',
                common + ['--expDir', run / 'stage2', '--initModel', weight1, '--offsetDir', run / 'offset_stat']), ROOT / 'Net_train/sr')
        execute('export_lut', [sys.executable, 'net2LUT_game.py', '--weights', str(weight2), '--model_py', 'Net_train/sr/model_2.py',
                '--lut_dir', str(run / 'LUT'), '--scale', '2', '--stacks', str(args.stacks), '--eps', '.50'])
        variants = [('stage1_net', ['--mode', 'net', '--model_py', 'Net_train/sr/model_1.py', '--weights', weight1]),
                    ('stage2_net', ['--mode', 'net', '--model_py', 'Net_train/sr/model_2.py', '--weights', weight2]),
                    ('lut', ['--mode', 'lut', '--lut_dir', run / 'LUT'])]
        for k, (name, arguments) in enumerate(variants):
            arguments += ['--scale', 2, '--stacks', args.stacks, '--cache', str(args.cache)]
            execute('quality_' + name, distributed(args.port_base + 3 + k, ROOT / 'game/eval_game.py',
                    arguments + ['--out', run / ('eval_' + name), '--save_ids', '1021,1484,728,1153,628']))
            execute('inference_benchmark_' + name, distributed(args.port_base + 6 + k, ROOT / 'game/benchmark_game.py',
                    arguments + ['--out', run / ('benchmark_' + name)]))
        if telemetry_errors:
            raise RuntimeError(telemetry_errors)
        state.update(state='completed', phase='completed', finished_utc=utc())
        print('ALL_DONE', utc(), flush=True)
    except BaseException as exc:
        state.update(state='failed', error=repr(exc), finished_utc=utc())
        print('PIPELINE_FAILED', repr(exc), flush=True)
        raise
    finally:
        stop.set()
        monitor.join(timeout=5)
        summarize_telemetry(run)
        save_status()


if __name__ == '__main__':
    main()
