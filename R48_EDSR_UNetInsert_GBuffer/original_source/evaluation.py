"""A single post-training validation pass; never feeds training convergence."""
from pathlib import Path
import json
import math
import os
import time
import torch
from .common import read, write, sha, source_identity, utc
from .data import PairedData
from .models import build_model
from .representation import InputRepresentation, auxiliary_modalities
from .metrics import local_ssim,center_crop_for_lpips,_cached_lpips
from .composite import LOSS_NAME, combined_loss, load_alex_lpips, lpips_per_image, objective_db, rmse_from_mse
from .gpu_power import NvidiaSmiPowerSampler
from .runtime import configure_torch,environment,gpu_inventory,ContentionMonitor,_read_process,_same_process
from .resources import resource_contract


class EvaluationPaused(RuntimeError):
    pass


@torch.inference_mode()
def evaluate_once(config_path,candidate_path,output_dir,*,cpu_fixture=False):
    config,candidate = read(config_path),read(candidate_path)
    output = Path(output_dir)
    training = read(output/'training.json')
    candidate_loss = candidate['training']['loss']
    uses_composite = candidate_loss == LOSS_NAME
    if config.get('fixed_loss', candidate_loss) != candidate_loss or (
        uses_composite and training.get('training_loss') != LOSS_NAME
    ):
        raise ValueError('validation candidate and training must match the fixed experiment loss')
    if (not training['started_from_scratch'] or training['validation_calls_during_training'] != 0
        or training['disposition'] != 'loss_plateau'
        or sha(output/'checkpoint.pt') != training['checkpoint_sha256']
        or sha(candidate_path) != training['candidate_sha256']
        or sha(config_path) != training['config_sha256']
        or config['dataset']['manifest_sha256'] != training['dataset_manifest_sha256']
        or training['fixture_not_scientific'] != cpu_fixture
        or source_identity() != training['source_sha256']):
        raise ValueError('final scratch training/source/checkpoint evidence does not match')
    if cpu_fixture and config.get('fixture_not_scientific') is not True:
        raise ValueError('CPU evaluator only for synthetic fixture')
    device = torch.device('cpu' if cpu_fixture else 'cuda:0')
    if not cpu_fixture:
        resources=resource_contract(config)
        if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') != config['resources']['gpu_uuids']:
            raise ValueError('evaluation physical UUID binding mismatch')
        from .runtime import require_idle
        require_idle(resources['gpu_uuids'],expected_ranks=resources['training_ranks'])
    # Exclusive attempt marker: a failed evaluation remains visible and is not silently rerun.
    write(output/'VALIDATION_ATTEMPT.json',{'utc':utc(),'validation_calls':1,
        'checkpoint_sha256':training['checkpoint_sha256'],'checkpoint_policy':'final_last',
        'process_identity':_read_process(os.getpid()) if os.name=='posix' else None},exclusive=True)
    power = None
    monitor = None
    metric = None
    lpips_reason = None
    rows = []
    execution_contract = {}
    if candidate['model'].get('family') in ('unet','conditional_diffusion'):
        from .models_generative import generative_execution_contract
        execution_contract = generative_execution_contract(candidate['model'])
    validation_stream = (output/'validation_frames.jsonl').open('x',encoding='utf-8')
    disposition, failure = 'running', None
    def check_pause():
        if (output.parents[1]/'PAUSED.json').exists():
            raise EvaluationPaused('human pause observed at validation frame boundary')
    def progress(status):
        write(output/'validation_progress.json', {'utc':utc(),'status':status,'validation_calls':1,
            'completed_frames':len(rows),'next_frame_index':len(rows),'checkpoint_sha256':training['checkpoint_sha256']})
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    try:
        progress('running'); check_pause()
        configure_torch()
        model = InputRepresentation(build_model(candidate['model'],base_dir=Path(candidate_path).resolve().parent),candidate.get('representation','rgb')).to(device).eval()
        state = torch.load(output/'checkpoint.pt',map_location=device,weights_only=False)
        model.load_state_dict(state['model'],strict=True)  # own checkpoint only, after SHA binding above
        del state
        data = PairedData(config['dataset']['manifest'], 'validation', config['dataset']['manifest_sha256'],
            config['dataset']['counts'], dataset=config['dataset'], relocation=config.get('dataset_relocation'),
            auxiliary=auxiliary_modalities(candidate.get('representation','rgb')))
        expected = config['dataset']['counts']['validation']
        if len(data) != expected:
            raise ValueError('full validation count changed')
        metric, lpips_reason = None,None
        if uses_composite and not cpu_fixture:
            metric = load_alex_lpips(config, device)
        else:
            try:
                lpips_enabled = config.get('metric_assets', {}).get('lpips_enabled', True)
                metric = _cached_lpips().to(device).eval() if not cpu_fixture and lpips_enabled else None
                if not lpips_enabled:
                    lpips_reason = config['metric_assets']['reason']
                if cpu_fixture:
                    lpips_reason = 'synthetic_cpu_fixture_no_metric_asset'
            except (FileNotFoundError,ValueError,ImportError) as error:
                lpips_reason = str(error)
        if device.type == 'cuda':
            monitor = ContentionMonitor(config['resources']['gpu_uuids'][0]).start()
            power = NvidiaSmiPowerSampler(config['resources']['gpu_uuids'][0]).start()
        _, first,_ = data.pair(0)
        first = first.unsqueeze(0).to(device)
        for _ in range(config['timing']['warmup_forwards']):
            check_pause(); model(first)
        sync()
        for index in range(len(data)):
            check_pause()
            ident,lr,target = data.pair(index)
            lr,target = lr.unsqueeze(0).to(device),target.unsqueeze(0).to(device)
            times = []
            for _ in range(config['timing']['repeats_per_frame']):
                sync(); begin = time.perf_counter()
                prediction = model(lr)
                sync(); times.append((time.perf_counter()-begin)*1000)
            if not bool(torch.isfinite(prediction).all()):
                raise ValueError('nonfinite prediction is an evaluation failure')
            prediction = prediction.clamp(0,1)
            mse = float(torch.nn.functional.mse_loss(prediction,target).item())
            if not math.isfinite(mse):
                raise ValueError('nonfinite frame MSE')
            # Exact match has +infinity PSNR; encode it explicitly rather than nonstandard JSON Infinity.
            psnr = 10*math.log10(1/mse) if mse > 0 else None
            rmse = rmse_from_mse(mse)
            lpips_value = None
            if metric is not None:
                if uses_composite:
                    lpips_value = float(lpips_per_image(metric, prediction, target).item())
                else:
                    a,b = center_crop_for_lpips(prediction,target,256)
                    lpips_value = float(lpips_per_image(metric, a, b).item())
            frame_combined = combined_loss(rmse, lpips_value) if uses_composite and lpips_value is not None else None
            row={'id':ident,'mse':mse,'rmse':rmse,'psnr':psnr,'exact_match':mse==0,
                'ssim':local_ssim(prediction,target),'lpips':lpips_value,
                'combined_loss':frame_combined,
                'gpu_repeats_ms':times if not cpu_fixture else None,
                'cpu_fixture_repeats_ms':times if cpu_fixture else None,
                'forward_mean_ms':sum(times)/len(times)}
            encoded=json.dumps(row,allow_nan=False)
            validation_stream.write(encoded+'\n');validation_stream.flush();rows.append(row);progress('running')
        sync(); check_pause(); disposition='completed'
    except EvaluationPaused as error:
        disposition='human_paused'; failure={'type':type(error).__name__,'message':str(error)}
    except Exception as error:
        disposition='failed'; failure={'type':type(error).__name__,'message':str(error)}
    finally:
        validation_stream.close()
        try:
            power_report = power.stop() if power is not None else {'status':'unavailable','reason':'cpu_fixture_or_not_started','mean_w':None,'max_w':None}
        except Exception as error:
            power_report = {'status':'unavailable','reason':str(error),'mean_w':None,'max_w':None}
        write(output/'power.json',power_report,exclusive=True)
        try:
            contention = monitor.stop() if monitor is not None else {'valid':False,'reason':'cpu_fixture_or_not_started'}
        except Exception as error:
            contention = {'valid':False,'reason':str(error)}
        write(output/'contention.json',contention,exclusive=True)
    valid = disposition=='completed' and not cpu_fixture and contention.get('valid') is True
    if disposition=='completed' and not cpu_fixture and not valid:
        disposition='invalid_timing'; failure={'type':'TimingContention','message':'measurement contention or observer unavailable'}
    terminal={'schema':'qrisp.evaluation-terminal.v1','utc':utc(),'training_disposition':training['disposition'],
        'evaluation_disposition':disposition,'validation_calls':1,'full_validation_count':len(rows),
        'measurement_valid':valid,'failure':failure,'checkpoint_sha256':training['checkpoint_sha256'],
        'candidate_sha256':sha(candidate_path),'training_sha256':sha(output/'training.json'),
        'source_sha256':source_identity(),'fixture_not_scientific':cpu_fixture}
    progress(disposition)
    if failure: write(output/'EVALUATION_FAILURE.json',terminal,exclusive=True)
    if disposition not in ('completed','invalid_timing'):
        write(output/'evaluation.json',terminal,exclusive=True)
        return terminal
    times = sorted(r['forward_mean_ms'] for r in rows)
    finite_psnr = [r['psnr'] for r in rows]
    mean_psnr = sum(finite_psnr)/len(rows) if all(x is not None for x in finite_psnr) else None
    mean_combined = math.fsum(r['combined_loss'] for r in rows) / len(rows) if uses_composite and metric is not None else None
    quality_review_required = mean_psnr is None
    result = {'schema':'qrisp.one-final-validation.v1','validation_calls':1,'full_validation_count':len(rows),
        'psnr':mean_psnr,'psnr_unavailable_reason':None if mean_psnr is not None else 'at_least_one_exact_match_infinite_psnr_requires_explicit_review',
        'ssim':sum(r['ssim'] for r in rows)/len(rows),'lpips':sum(r['lpips'] for r in rows)/len(rows) if metric is not None else None,
        'rmse':math.fsum(r['rmse'] for r in rows)/len(rows), 'combined_loss':mean_combined,
        'objective_db':objective_db(mean_combined) if mean_combined is not None else None,
        'objective_protocol':LOSS_NAME if uses_composite else None,
        'lpips_region':'full_rgb_frame' if uses_composite else 'center256',
        'lpips_backbone_sha256':getattr(metric, 'backbone_sha256', None),
        'lpips_calibration_sha256':getattr(metric, 'calibration_sha256', None),
        'lpips_unavailable_reason':lpips_reason,'gpu_mean_ms':sum(times)/len(times) if not cpu_fixture else None,
        'gpu_p95_ms':times[math.ceil(.95*len(times))-1] if not cpu_fixture else None,
        'gpu_max_ms':times[-1] if not cpu_fixture else None,'per_frame':rows,
        'checkpoint_sha256':training['checkpoint_sha256'],'candidate_sha256':sha(candidate_path),
        'environment':environment(),'source_sha256':source_identity(),'fixture_not_scientific':cpu_fixture,
        'power_mean_w':power_report.get('mean_w'),'power_sample_max_w':power_report.get('max_w'),
        'power_scope':'whole_board_including_metrics_io_idle_and_other_workloads',
        **execution_contract,
        'training_objective':training.get('training_objective'),
        'input_representation':candidate.get('representation','rgb'),
        'quality_protocol':'full_rgb_mean_of_frame_psnr_no_border_shave_clamped_prediction',
        'timing_protocol':config['timing'],'trained_from_scratch':True,
        'training_disposition':training['disposition'],'updates':training['updates'],'draws':training['draws']}
    if device.type == 'cuda':
        active = gpu_inventory()['compute_processes']
        foreign = [p for p in active if p['uuid']==config['resources']['gpu_uuids'][0] and int(p['pid']) != os.getpid()]
        result['foreign_processes_at_end'] = foreign
        result['timing_valid'] = not foreign and contention['valid']
        result['measurement_valid'] = result['timing_valid']
        result['evaluation_disposition'] = 'completed' if result['timing_valid'] else 'invalid_timing'
    else:
        result['timing_valid'] = False
        result['measurement_valid'] = False
        result['evaluation_disposition'] = 'completed'
    if quality_review_required:
        result['measurement_valid']=False
        result['evaluation_disposition']='invalid_quality'
        result['requires_quality_review']=True
        terminal['failure']={'type':'InfinitePSNRRequiresReview',
            'message':'at least one exact-match frame yields infinite arithmetic-mean PSNR; no epsilon or metric convention was substituted'}
        terminal['requires_quality_review']=True
        terminal['psnr_unavailable_reason']=result['psnr_unavailable_reason']
        if not (output/'EVALUATION_FAILURE.json').exists():write(output/'EVALUATION_FAILURE.json',{**terminal,'evaluation_disposition':'invalid_quality','measurement_valid':False},exclusive=True)
    terminal['measurement_valid'] = result['measurement_valid']
    terminal['evaluation_disposition'] = result['evaluation_disposition']
    if terminal['evaluation_disposition']=='invalid_timing' and not terminal['failure']:
        terminal['failure']={'type':'TimingContention','message':'foreign process observed at final snapshot'}
        if not (output/'EVALUATION_FAILURE.json').exists(): write(output/'EVALUATION_FAILURE.json',terminal,exclusive=True)
    progress(terminal['evaluation_disposition'])
    write(output/'evaluation.json',terminal,exclusive=True)
    write(output/'metrics.json',result,exclusive=True)
    return result


def record_interrupted_evaluation(output_dir, error=None):
    """Close a dead/failed attempt as incomplete without opening validation again."""
    output=Path(output_dir)
    if not (output/'VALIDATION_ATTEMPT.json').exists():
        raise ValueError('no validation attempt to classify')
    if (output/'evaluation.json').exists() and error is None:
        return read(output/'evaluation.json')
    attempt=read(output/'VALIDATION_ATTEMPT.json');identity=attempt.get('process_identity')
    if error is None and identity and _same_process(identity,_read_process(identity['pid'])):
        current=_read_process(identity['pid'])
        if current and current['state']!='Z':raise RuntimeError('validation process is still active')
    if error is None and not identity:
        raise RuntimeError('cannot classify interruption without original process identity')
    rows=[]
    if (output/'validation_frames.jsonl').exists():
        for line in (output/'validation_frames.jsonl').read_text(encoding='utf-8').splitlines():
            try:rows.append(json.loads(line))
            except ValueError:break
    training=read(output/'training.json')
    terminal={'schema':'qrisp.evaluation-terminal.v1','utc':utc(),'training_disposition':training['disposition'],
        'evaluation_disposition':'failed','validation_calls':1,'full_validation_count':len(rows),
        'measurement_valid':False,'failure':{'type':type(error).__name__ if error else 'InterruptedEvaluation',
            'message':str(error) if error else 'original validation process exited without a final publication'},
        'checkpoint_sha256':attempt['checkpoint_sha256'],'training_sha256':sha(output/'training.json'),
        'source_sha256':source_identity(),'fixture_not_scientific':training['fixture_not_scientific']}
    if (output/'evaluation.json').exists():
        write(output/'evaluation_before_publication_failure.json',read(output/'evaluation.json'),exclusive=True)
    if not (output/'EVALUATION_FAILURE.json').exists():write(output/'EVALUATION_FAILURE.json',terminal,exclusive=True)
    write(output/'evaluation.json',terminal)
    return terminal
