"""Remove only the two explicitly requested old runs, retaining a small audit record."""
import json
import shutil
import subprocess
from pathlib import Path

BASE = Path('/public/chenqi/shiftlut')
TAGS = ('shiftlut_s_x2', 'shiftlut_s_x2_50k')


def main():
    assert BASE.resolve() == BASE and (BASE / 'runs').resolve() == BASE / 'runs'
    operation = Path((BASE / 'operations/latest_restart.txt').read_text().strip())
    assert operation.resolve().parent == BASE / 'operations'
    assert (operation / 'preflight_report.json').is_file()
    assert (operation / 'smoke/state').read_text().strip() == 'completed'
    marker = operation / 'old_runs_cleaned.json'
    if marker.exists():
        print('OLD_RUNS_ALREADY_CLEANED; no deletion repeated')
        return
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if active:
        raise RuntimeError(f'GPU compute processes are active; refusing cleanup: {active}')
    processes = subprocess.check_output(['ps', '-eo', 'args'], text=True)
    for line in processes.splitlines():
        if any(token in line for token in ('train_ddp_stage1.py', 'train_ddp_stage2.py', 'game/eval_game.py', 'game/run_pipeline.py')):
            raise RuntimeError(f'Experiment process is active; refusing cleanup: {line}')
    audit = {}
    for tag in TAGS:
        path = BASE / 'runs' / tag
        assert not path.is_symlink() and path.resolve() == BASE / 'runs' / tag
        audit[tag] = {'path': str(path), 'records': {}}
        if path.exists():
            for name in ('stage1/opt.txt', 'stage2/opt.txt', 'eval_stage1_net/summary.json',
                         'eval_stage2_net/summary.json', 'eval_lut/summary.json', 'LUT/storage.json'):
                file = path / name
                if file.is_file():
                    audit[tag]['records'][name] = file.read_text()
        log = BASE / 'logs' / f'{tag}.log'
        if log.is_file():
            audit[tag]['old_log_tail'] = log.read_text(errors='replace')[-18000:]
    (operation / 'previous_run_reference.json').write_text(json.dumps(audit, indent=2))
    for tag in TAGS:
        path = BASE / 'runs' / tag
        if path.exists():
            shutil.rmtree(path)
        assert not path.exists()
        log = BASE / 'logs' / f'{tag}.log'
        if log.exists():
            log.unlink()
    marker.write_text(json.dumps({'deleted_only': [str(BASE / 'runs' / tag) for tag in TAGS],
                                  'preserved': ['cache', 'GameIR', 'shared Python environment', 'other runs', 'source code']}, indent=2))
    print('OLD_RUNS_CLEANED', json.dumps(list(TAGS)), flush=True)


if __name__ == '__main__':
    main()
