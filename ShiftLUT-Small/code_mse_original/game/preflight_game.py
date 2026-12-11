"""Validate cached GameIR pairs, CUDA and metrics dependencies before a rerun."""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from gpu_metrics import Nvml

BASE = Path(__file__).resolve().parents[2]
CACHE = BASE / 'cache'


def main():
    info = json.loads((CACHE / 'cache_info.json').read_text())
    report = {'counts': info['counts'], 'manifest_sha256': info['manifest_sha256'], 'arrays': {}, 'samples': {},
              'torch_version': torch.__version__, 'cuda_devices': torch.cuda.device_count()}
    assert report['counts']['train'] == 13440 and report['counts']['validation'] == 1500
    assert torch.cuda.device_count() == 4
    for split, count in [('train', 13440), ('validation', 1500)]:
        ids = info['splits'][split]['ids']
        assert len(ids) == len(set(ids)) == count
        arrays = {}
        for kind, shape in [('lr', (count, 720, 960, 3)), ('hr', (count, 1440, 1920, 3))]:
            path = CACHE / f'{split}_{kind}.npy'
            array = np.load(path, mmap_mode='r')
            assert tuple(array.shape) == shape and array.dtype == np.uint8
            assert path.stat().st_size == array.offset + array.nbytes
            arrays[kind] = array
            report['arrays'][f'{split}_{kind}'] = {'shape': list(array.shape), 'dtype': str(array.dtype), 'bytes': path.stat().st_size}
        indices = sorted({0, count // 2, count - 1, *np.random.default_rng(1234).integers(0, count, 5).tolist()})
        report['samples'][split] = []
        for index in indices:
            lr = arrays['lr'][index, 320:336, 440:456]
            hr = arrays['hr'][index, 640:672, 880:912]
            assert np.isfinite(lr).all() and np.isfinite(hr).all() and lr.std() > 0 and hr.std() > 0
            report['samples'][split].append({'index': index, 'id': ids[index], 'lr_mean': float(lr.mean()), 'hr_mean': float(hr.mean())})
    assert not set(info['splits']['train']['ids']).intersection(info['splits']['validation']['ids'])
    manifest_path = info['manifest']
    candidates = [Path(manifest_path), Path(manifest_path.replace('/public/sunliang/chenqi/', '/public/chenqi/')),
                  Path(manifest_path.replace('/public/sunliang/GameIR/', '/public/chenqi/GameIR/'))]
    for path in candidates:
        if path.is_file():
            contents = path.read_bytes()
            assert hashlib.sha256(contents).hexdigest() == info['manifest_sha256']
            manifest = json.loads(contents)
            for split in ('train', 'validation'):
                assert [pair['id'] for pair in manifest['pairs'] if pair['split'] == split] == info['splits'][split]['ids']
            report['verified_manifest'] = str(path)
            break
    else:
        report['verified_manifest'] = None
        report['manifest_note'] = 'Historical manifest unavailable; cached IDs, counts, headers, file sizes and sample pixels verified.'
    meter = Nvml(range(4))
    report['gpu_telemetry'] = {gpu: meter.snapshot(gpu) for gpu in range(4)}
    meter.close()
    for path in (BASE / 'code').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    import lpips
    model = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    with torch.inference_mode():
        test = torch.zeros(1, 3, 256, 256, device='cuda')
        result = float(model(test, test))
        assert abs(result) < 1e-6
    report['lpips_self_distance'] = result
    output = Path(os.environ.get('PREFLIGHT_REPORT', str(BASE / 'preflight_report.json')))
    output.write_text(json.dumps(report, indent=2))
    print('PREFLIGHT_OK', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
