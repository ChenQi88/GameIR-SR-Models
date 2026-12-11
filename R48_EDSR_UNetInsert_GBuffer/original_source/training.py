"""DDP scratch trainer. This module cannot open validation or call an evaluator."""
from pathlib import Path
import os
import random
import time
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from .common import read, write, sha, source_identity, utc
from .data import PairedData
from .models import build_model, count_parameters
from .representation import InputRepresentation,auxiliary_modalities,compute_training_loss,training_objective_kind
from .composite import LOSS_NAME, load_alex_lpips, reconstruction_loss
from .runtime import configure_torch, environment
from .convergence import FixedTrainingProbeStopper
from .resources import resource_contract,probe_samples_per_rank


class Draws(Dataset):
    def __init__(self, data, count, recipe):
        self.data,self.count,self.recipe = data,count,recipe
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        return self.data.sample(seed=self.recipe['seed'] * 1000000007 + index,
                                patch=self.recipe['patch_size'],augment=self.recipe['augment'])


def _stop_request(output, device, world):
    code = 0
    if (output.parents[1]/'PAUSED.json').exists():
        code = 2
    elif (output/'STOP_REQUEST.json').exists():
        reason = read(output/'STOP_REQUEST.json').get('reason')
        if reason not in ('wall_time_limit', 'human_paused'):
            raise ValueError('unrecognized outer supervisor stop request')
        code = 2 if reason == 'human_paused' else 1
    value = torch.tensor(code, device=device)
    if world > 1:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return {0:None, 1:'wall_time_limit', 2:'human_paused'}[int(value.item())]


def _elapsed(start, device, world):
    value = torch.tensor(time.monotonic()-start,device=device,dtype=torch.float64)
    if world > 1:
        dist.all_reduce(value,op=dist.ReduceOp.MAX)
    return float(value.item())


def _training_loss(model, input_image, target, loss_name, perceptual, *, objective_seed=None):
    if loss_name == LOSS_NAME:
        return reconstruction_loss(model(input_image), target, perceptual)
    return compute_training_loss(model, input_image, target, loss_name, objective_seed=objective_seed)


def _probe_loss(model, samples, device, world, loss_name, perceptual=None, *, seed=17):
    """Repeatable TRAIN loss only. Do not touch optimizer state or sampler RNG."""
    was_training = model.training
    values = []
    model.eval()
    try:
        with torch.no_grad():
            rank = dist.get_rank() if world > 1 else 0
            for index, (lr, target) in enumerate(samples):
                target = target.unsqueeze(0).to(device)
                # A local, per-global-slot generator makes diffusion timestep
                # and noise repeatable without changing the optimizer RNG stream.
                objective_seed = seed * 1000000007 + rank * len(samples) + index
                loss = _training_loss(model, lr.unsqueeze(0).to(device), target, loss_name, perceptual,
                                      objective_seed=objective_seed)
                values.append(loss.detach().to(dtype=torch.float64))
        local = torch.stack(values)
        gathered = [torch.empty_like(local) for _ in range(world)]
        if world > 1:
            dist.all_gather(gathered,local)
        else:
            gathered[0] = local
        raw = torch.cat(gathered).cpu().tolist()
        return math.fsum(raw)/len(raw), raw
    finally:
        model.train(was_training)


def _rank_rng_state(rank, device):
    return {'rank':rank, 'torch_rng':torch.get_rng_state(), 'python_rng':random.getstate(),
            'numpy_rng':np.random.get_state(),
            'cuda_rng_current_device':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}


def train(config_path, candidate_path, output_dir, *, cpu_fixture=False, gpu_fixture=False):
    config,candidate = read(config_path),read(candidate_path)
    if type(cpu_fixture) is not bool or type(gpu_fixture) is not bool or (cpu_fixture and gpu_fixture):
        raise ValueError('CPU/GPU fixture modes must be explicit and mutually exclusive')
    fixture = cpu_fixture or gpu_fixture
    if fixture and config.get('fixture_not_scientific') is not True:
        raise ValueError('engineering fixture mode requires fixture_not_scientific=true')
    if not fixture and config.get('fixture_not_scientific',False) is not False:
        raise ValueError('synthetic/engineering fixture configuration cannot run as research')
    execution_mode = 'cpu_fixture' if cpu_fixture else ('gpu_fixture' if gpu_fixture else 'research')
    from .budget_extension import effective_training
    recipe, update_extension = effective_training(candidate['training'], config)
    if config.get('fixed_loss', recipe['loss']) != recipe['loss']:
        raise ValueError('candidate training loss does not match the fixed experiment loss')
    rank,world = int(os.environ.get('RANK','0')),int(os.environ.get('WORLD_SIZE','1'))
    local_rank = int(os.environ.get('LOCAL_RANK','0'))
    if cpu_fixture:
        device = torch.device('cpu')
        torch.set_num_threads(1)
        if world > 1:
            if world not in (2,4):raise ValueError('distributed CPU fixtures support2 or4 ranks')
            dist.init_process_group('gloo')
    else:
        resources = resource_contract(config,global_batch=recipe['global_batch'])
        if world != resources['training_ranks'] or os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') != resources['gpu_uuids']:
            raise ValueError('configured-rank UUID binding required')
        device = torch.device('cuda',local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group('nccl')
    configure_torch()
    random.seed(recipe['seed']); np.random.seed(recipe['seed']); torch.manual_seed(recipe['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(recipe['seed'])
    output = Path(output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        write(output/'TRAINING_STARTED.json', {'utc':utc(),'initialization':'scratch',
              'candidate_sha256':sha(candidate_path),'source_sha256':source_identity(),
              'fixture_not_scientific':fixture,'execution_mode':execution_mode},exclusive=True)
    if world > 1:
        dist.barrier()
    model = InputRepresentation(build_model(candidate['model'],base_dir=Path(candidate_path).resolve().parent),candidate.get('representation','rgb')).to(device)
    perceptual = load_alex_lpips(config, device) if recipe['loss'] == LOSS_NAME else None
    objective_kind = LOSS_NAME if perceptual is not None else training_objective_kind(model)
    initial_sha = __import__('hashlib').sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    optimizer_class = {'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[recipe['optimizer']]
    optimizer = optimizer_class(model.parameters(),lr=recipe['lr'],betas=tuple(recipe['betas']),weight_decay=recipe['weight_decay'])
    if world > 1:
        model = DistributedDataParallel(model,device_ids=[local_rank] if device.type=='cuda' else None)
    stopping = FixedTrainingProbeStopper(recipe['convergence'])
    train_data = PairedData(config['dataset']['manifest'], 'train', config['dataset']['manifest_sha256'],
        config['dataset']['counts'], dataset=config['dataset'], relocation=config.get('dataset_relocation'),
        auxiliary=auxiliary_modalities(candidate.get('representation','rgb')))
    samples_per_rank = probe_samples_per_rank(config,world,cpu_fixture=cpu_fixture)
    probe_samples, local_probe_records = train_data.fixed_training_probe(rank=rank,world_size=world,
        samples_per_rank=samples_per_rank,seed=recipe['seed'],patch=recipe['patch_size'])
    if objective_kind == 'epsilon_prediction':
        for index, record in enumerate(local_probe_records):
            record['objective_seed'] = recipe['seed'] * 1000000007 + rank * samples_per_rank + index
    probe_records = [None for _ in range(world)] if rank==0 else None
    if world > 1:
        dist.gather_object(local_probe_records,probe_records,dst=0)
    else:
        probe_records = [local_probe_records]
    if rank == 0:
        write(output/'training_probe.json',{'schema':'qrisp.fixed-train-loss-probe.v1',
            'purpose':'training_loss_convergence_only','split':'train','augmentation':False,
            'manifest_sha256':config['dataset']['manifest_sha256'],'loss':recipe['loss'],
            'training_objective':objective_kind,
            'diffusion_probe_noise_timestep':'fixed_per_global_train_crop' if objective_kind=='epsilon_prediction' else None,
            'probe_interval_updates':stopping.interval,'samples_per_rank':samples_per_rank,
            'world_size':world,'global_samples_per_probe':samples_per_rank*world,
            'samples':[row for rows in probe_records for row in rows],
            'not_optimizer_samples':True,'uses_validation':False},exclusive=True)
    max_updates = recipe['convergence']['max_updates']
    draws = Draws(train_data,max_updates*recipe['global_batch'],recipe)
    sampler = DistributedSampler(draws,num_replicas=world,rank=rank,shuffle=False)
    local_batch = recipe['global_batch']//world
    if local_batch < 1 or recipe['global_batch'] % world:
        raise ValueError('global batch must divide configured ranks without changing exposure')
    workers = 0 if cpu_fixture else recipe.get('loader_workers_per_rank',2)
    loader = DataLoader(draws,batch_size=local_batch,sampler=sampler,num_workers=workers,
                        pin_memory=device.type=='cuda',persistent_workers=workers>0)
    start = time.monotonic()
    loss_file = (output/'loss.jsonl').open('x',encoding='utf-8') if rank == 0 else None
    probe_file = (output/'training_probe_losses.jsonl').open('x',encoding='utf-8') if rank==0 else None
    decision = {'action':'continue','reason':'running','converged':False}
    used = 0
    successful_optimizer_updates = 0
    probe_evaluations = 0
    probe_sample_draws = 0
    try:
        model.train()
        for step,(lr_image,target) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            target = target.to(device,non_blocking=True)
            loss = _training_loss(model, lr_image.to(device, non_blocking=True), target, recipe['loss'], perceptual)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),recipe['grad_clip'])
            if not bool(torch.isfinite(grad_norm)):
                loss = loss * float('nan')
            finite = torch.tensor(float(torch.isfinite(loss)),device=device)
            if world > 1:
                dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if finite.item() == 1:
                optimizer.step()
                successful_optimizer_updates += 1
            mean_loss = loss.detach().clone()
            if world > 1:
                dist.all_reduce(mean_loss)
                mean_loss /= world
            value = float(mean_loss.item())
            current_lr = optimizer.param_groups[0]['lr']
            elapsed = _elapsed(start,device,world)
            stop_reason = _stop_request(output,device,world)
            probe_mean, probe_values = None, None
            if stop_reason is None and stopping.needs_probe(step,value,elapsed):
                probe_mean, probe_values = _probe_loss(model, probe_samples, device, world, recipe['loss'],
                                                      perceptual, seed=recipe['seed'])
                probe_evaluations += 1
                probe_sample_draws += len(probe_values)
                elapsed = _elapsed(start,device,world)
                stop_reason = _stop_request(output,device,world)
            decision = stopping.update(step,value,current_lr,elapsed_seconds=elapsed,
                probe_loss=probe_mean,stage=recipe['loss']+'_crop'+str(recipe['patch_size']),stop_reason=stop_reason)
            if decision['action'] == 'reduce_lr':
                for group in optimizer.param_groups:
                    group['lr'] = decision['suggested_lr']
            used = step
            if rank == 0:
                import json
                loss_file.write(json.dumps({'update':step,'update_attempt':step,
                    'optimizer_updates':successful_optimizer_updates,'draws':step*recipe['global_batch'],
                    'loss':value if np.isfinite(value) else None,'lr':current_lr,
                    'probe_loss':probe_mean if probe_mean is not None and math.isfinite(probe_mean) else None,
                    'probe_samples':len(probe_values) if probe_values is not None else 0,
                    'decision':decision},allow_nan=False)+'\n')
                loss_file.flush()
                if probe_values is not None:
                    probe_file.write(json.dumps({'update':step,'loss':recipe['loss'],'lr':current_lr,
                        'probe_loss':probe_mean if math.isfinite(probe_mean) else None,
                        'probe_sample_losses':[v if math.isfinite(v) else None for v in probe_values],
                        'probe_evaluations':probe_evaluations,'probe_sample_draws':probe_sample_draws,
                        'split':'train','uses_validation':False},allow_nan=False)+'\n')
                    probe_file.flush()
                if step > recipe['convergence']['initial_updates'] and (step-recipe['convergence']['initial_updates']) % 1000 == 1:
                    write(output/('loss_extension_%06d.json'%step),{'same_candidate':True,'utc':utc(),
                        'update':step,'weights_optimizer_rng_preserved':True,'validation_calls':0},exclusive=True)
            if step % 500 == 0 or decision['action'] == 'stop':
                local_rng = _rank_rng_state(rank,device)
                rank_rng_states = [None for _ in range(world)] if rank==0 else None
                if world > 1:
                    dist.gather_object(local_rng,rank_rng_states,dst=0)
                else:
                    rank_rng_states = [local_rng]
                if rank == 0:
                    unwrapped = model.module if world > 1 else model
                    temporary = output/'checkpoint.tmp.pt'
                    torch.save({'model':unwrapped.state_dict(),'optimizer':optimizer.state_dict(),
                                'stopper':stopping.state_dict(),'update':successful_optimizer_updates,
                                'update_attempts':step,'draws':step*recipe['global_batch'],
                                'optimizer_draws':successful_optimizer_updates*recipe['global_batch'],
                                'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),
                                'numpy_rng':np.random.get_state(),
                                'rank_rng_states':rank_rng_states,
                                'probe_evaluations':probe_evaluations,
                                'probe_sample_draws':probe_sample_draws},temporary)
                    os.replace(temporary,output/'checkpoint.pt')
            if decision['action'] == 'stop':
                break
        if rank == 0:
            loss_file.flush()
            from .loss_plot import save_loss_svg
            save_loss_svg(output/'loss.jsonl',output/'loss.svg')
            write(output/'training.json',{'schema':'qrisp.scratch-loss-training.v1','started_from_scratch':True,
                'optimizer_fresh':True,'seed':recipe['seed'],'initial_parameter_sha256':initial_sha,
                'world_size':world,'global_batch':recipe['global_batch'],'local_batch':local_batch,
                'checkpoint_policy':'final_last','validation_calls_during_training':0,
                'convergence_monitor':'fixed_training_probe_loss',
                'training_objective':objective_kind,
                'training_loss':recipe['loss'],
                'input_representation':candidate.get('representation','rgb'),
                'training_probe_sha256':sha(output/'training_probe.json'),
                'probe_evaluations':probe_evaluations,'probe_sample_draws':probe_sample_draws,
                'probe_evaluations_used_for_stopping':stopping.probe_evaluations,
                'probe_draws_excluded_from_optimizer_draws':True,
                'checkpoint_rng_scope':'rank_local_state_gathered_from_each_worker',
                'updates':successful_optimizer_updates,'update_attempts':used,
                'draws':used*recipe['global_batch'],
                'optimizer_draws':successful_optimizer_updates*recipe['global_batch'],
                'parameters':count_parameters(model),
                'lr_pixels':used*recipe['global_batch']*recipe['patch_size']**2,
                'elapsed_seconds':time.monotonic()-start,'disposition':decision['reason'],
                'converged':decision.get('converged',False),'final_decision':decision,
                'update_budget_extension':update_extension,
                'checkpoint_sha256':sha(output/'checkpoint.pt'),'environment':environment(),
                'candidate_sha256':sha(candidate_path),'source_sha256':source_identity(),
                'config_sha256':sha(config_path),'dataset_manifest_sha256':config['dataset']['manifest_sha256'],
                'fixture_not_scientific':fixture,'execution_mode':execution_mode},exclusive=True)
    finally:
        if loss_file:
            loss_file.close()
        if probe_file:
            probe_file.close()
        if world > 1:
            dist.destroy_process_group()
