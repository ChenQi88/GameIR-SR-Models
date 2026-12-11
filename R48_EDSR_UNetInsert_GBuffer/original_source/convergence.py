"""Version 2: fixed TRAIN probes, two 1000-update means, one LR reduction.

Legacy v1 is preserved explicitly in convergence_legacy; never auto-convert state.
"""
from dataclasses import dataclass, asdict
from collections import deque
import math
from .convergence_legacy import suggest_training_budget as _legacy_budget

@dataclass(frozen=True)
class LossConfig:
    contract_version: str = 'fixed-train-loss-plateau-v2'
    min_updates: int = 6000
    initial_updates: int = 6000
    max_updates: int = 16000
    max_wall_seconds: float = 5400.0
    window: int = 200
    comparison_updates: int = 1000
    patience: int = 2
    relative_improvement: float = .01
    max_relative_worsening: float = .01
    min_lr: float = 1e-300
    lr_factor: float = .25
    stage_min_updates: int = 2000

    def __post_init__(self):
        if self.contract_version != 'fixed-train-loss-plateau-v2':
            raise ValueError('explicit v2 convergence contract required')
        for key in ('min_updates','initial_updates','max_updates','window','comparison_updates','patience','stage_min_updates'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(key+' must be a positive integer')
        if not self.min_updates <= self.initial_updates <= self.max_updates:
            raise ValueError('require min_updates <= initial_updates <= max_updates')
        if self.comparison_updates % self.window or self.comparison_updates < self.window:
            raise ValueError('comparison windows must contain whole probes')
        for key in ('max_wall_seconds','relative_improvement','max_relative_worsening','min_lr','lr_factor'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<=0:
                raise ValueError(key+' must be finite and positive')
        if self.lr_factor>=1: raise ValueError('lr_factor must be < 1')

DEFAULT_LOSS_CONFIG = asdict(LossConfig())

def suggest_training_budget(calibration, family, **kwargs):
    if family not in ('cnn','transformer','unet','diffusion'):
        raise ValueError('architecture class cnn/transformer/unet/diffusion required')
    if family in ('cnn','transformer'):
        result=_legacy_budget(calibration,{'cnn':'edsr','transformer':'swinir'}[family],**kwargs)
    else:
        # New classes use the same v2 update contract directly. Their measured
        # optimizer update cost is never treated as an EDSR/SwinIR measurement.
        if set(kwargs)-{'expected_ranks','initial_updates_policy'}:
            raise TypeError('unsupported training budget argument')
        ranks=kwargs.get('expected_ranks',4)
        seconds=float(calibration['optimizer_update_seconds'])
        if not math.isfinite(seconds) or seconds<=0:
            raise ValueError('calibrated update cost must be positive and finite')
        if type(ranks) is not int or ranks not in (2,4) or calibration.get('world_size')!=ranks:
            raise ValueError('budget planning requires actual configured-rank calibration')
        policy=kwargs.get('initial_updates_policy','affordability')
        if policy not in ('affordability','preserve_6000'):
            raise ValueError('unsupported initial update budget policy')
        result=dict(calibrated_update_seconds=seconds,calibrated_training_ranks=ranks,
                    initial_updates_policy=policy,
                    convergence_claim='not_inferred_from_throughput_or_parameter_count')
    result['architecture_class']=family
    result.update(DEFAULT_LOSS_CONFIG)
    seconds=float(calibration['optimizer_update_seconds'])
    result.update(estimated_initial_training_seconds=6000*seconds,
                  estimated_max_training_seconds=min(16000*seconds,5400),
                  wall_cap_can_prevent_minimum_updates=6000*seconds>5400)
    return result

class FixedTrainingProbeStopper:
    VERSION=2
    def __init__(self, config=None):
        self.config=config if isinstance(config,LossConfig) else LossConfig(**(config or {}))
        self.interval=self.config.window
        self.last_step=0; self.last_elapsed=0.; self.probe_evaluations=0
        self.terminal=None; self.stage=None; self.reset_step=0; self.last_lr=None
        self.flat_windows=0; self.pending_lr=None; self.reduction_used=False
        self.losses=deque(maxlen=2*self.config.comparison_updates//self.interval)
        self.audit=[]

    def needs_probe(self,step,raw_loss,elapsed_seconds):
        return (not self.terminal and math.isfinite(float(raw_loss)) and
                step<self.config.max_updates and elapsed_seconds<self.config.max_wall_seconds
                and step%self.interval==0)

    def _result(self,action='continue',reason='observing_fixed_training_probe',**extra):
        return dict(action=action,reason=reason,converged=reason=='loss_plateau',
                    validate=action=='stop' and reason=='loss_plateau',step=self.last_step,
                    monitor='fixed_training_probe_loss',contract_version=self.config.contract_version,
                    probe_evaluations=self.probe_evaluations,probe_interval_updates=self.interval,**extra)

    def _stop(self,reason,**extra):
        self.terminal=self._result('stop',reason,**extra); return dict(self.terminal)

    def update(self,step,raw_loss,lr,elapsed_seconds,*,probe_loss=None,stage='default',stop_reason=None):
        if self.terminal: raise RuntimeError('training already terminal; do not extend it')
        if type(step) is not int or step!=self.last_step+1: raise ValueError('actual optimizer updates must be consecutive')
        if not isinstance(stage,str) or not stage: raise ValueError('stage must identify comparable loss/objective/crop')
        elapsed=float(elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed<self.last_elapsed: raise ValueError('elapsed_seconds must be finite and monotonic')
        if not math.isfinite(lr) or lr<=0: raise ValueError('lr must be positive and finite')
        if stop_reason not in (None,'wall_time_limit','human_paused'): raise ValueError('unsupported coordinated stop request')
        self.last_step=step; self.last_elapsed=elapsed
        if stop_reason=='human_paused': return self._stop('human_paused')
        if not math.isfinite(float(raw_loss)): return self._stop('nonfinite_loss',loss_source='optimizer_batch')
        if raw_loss<0: raise ValueError('reconstruction losses must be nonnegative')
        limits=[]
        if step>=self.config.max_updates: limits.append('max_updates')
        if elapsed>=self.config.max_wall_seconds: limits.append('max_wall_seconds')
        if stop_reason=='wall_time_limit': limits.append('supervisor_wall_time_limit')
        if limits: return self._stop('budget_limited',limits=limits)
        changed=self.last_lr is not None and not math.isclose(lr,self.last_lr,rel_tol=1e-8)
        if self.pending_lr is not None and changed and not math.isclose(lr,self.pending_lr,rel_tol=1e-8):
            raise ValueError('requested LR reduction must be applied exactly')
        if self.stage!=stage or changed:
            self.audit.append(dict(event='comparison_reset',step=step,stage=stage,lr=lr))
            self.stage=stage; self.reset_step=step-1; self.losses.clear(); self.flat_windows=0
            if changed: self.pending_lr=None
        self.last_lr=lr
        if step%self.interval:
            if probe_loss is not None: raise ValueError('unexpected probe outside recorded update interval')
            return self._result()
        if probe_loss is None: raise ValueError('fixed TRAIN loss probe required at this update')
        self.probe_evaluations+=1
        if not math.isfinite(float(probe_loss)): return self._stop('nonfinite_loss',loss_source='fixed_training_probe')
        if probe_loss<0: raise ValueError('reconstruction losses must be nonnegative')
        # Discard a partial initial interval after a mid-interval stage/LR change.
        if step-self.reset_step>=self.interval: self.losses.append(float(probe_loss))
        if self.pending_lr is not None: return self._result('reduce_lr','awaiting_lr_reduction',suggested_lr=self.pending_lr)
        since=step-self.reset_step; n=self.config.comparison_updates//self.interval
        # Checks stay on the global 1000-update grid. Both windows must be wholly
        # in the current stage/LR regime; first post-reduction check needs 2000 steps.
        if (step<self.config.min_updates or since<max(2*self.config.comparison_updates,self.config.stage_min_updates)
            or len(self.losses)<2*n or step%self.config.comparison_updates): return self._result()
        values=list(self.losses); old=math.fsum(values[:n])/n; recent=math.fsum(values[n:])/n
        improvement=(old-recent)/max(old,1e-12)
        flat=(recent > old*(1-self.config.relative_improvement) and recent <= old*(1+self.config.max_relative_worsening)) if old>0 else recent==0
        self.flat_windows=self.flat_windows+1 if flat else 0
        evidence=dict(previous_mean_loss=old,mean_loss=recent,relative_improvement=improvement,
                      flat=flat,flat_windows=self.flat_windows,optimizer_update=step,stage=stage,lr=lr)
        self.audit.append(dict(event='loss_window',**evidence))
        # One comparable post-reduction pair confirms the provisional plateau.
        if self.reduction_used and flat: return self._stop('loss_plateau',evidence=evidence)
        if not self.reduction_used and self.flat_windows>=self.config.patience:
            self.reduction_used=True
            self.pending_lr=max(self.config.min_lr,lr*self.config.lr_factor)
            if self.pending_lr>=lr: raise ValueError('LR floor prevents required single reduction')
            return self._result('reduce_lr','provisional_loss_plateau',suggested_lr=self.pending_lr,evidence=evidence)
        return self._result(reason='loss_window_checked',evidence=evidence)

    def state_dict(self):
        return dict(version=self.VERSION,kind='fixed_training_probe',config=asdict(self.config),
                    **{k:getattr(self,k) for k in ('last_step','last_elapsed','probe_evaluations','terminal','stage','reset_step','last_lr','flat_windows','pending_lr','reduction_used','audit')},losses=list(self.losses))

    @classmethod
    def from_state_dict(cls,state):
        if state.get('version')!=cls.VERSION or state.get('kind')!='fixed_training_probe':
            raise ValueError('legacy loss monitor state rejected; use explicit convergence_legacy')
        obj=cls(state['config'])
        for key in ('last_step','last_elapsed','probe_evaluations','terminal','stage','reset_step','last_lr','flat_windows','pending_lr','reduction_used','audit'): setattr(obj,key,state[key])
        obj.losses.extend(state['losses']); return obj

# Recipe validation historically imports this symbol; raw-loss v1 exists only in
# convergence_legacy. V2 training always calls update with a fixed TRAIN probe.
LossStopper=FixedTrainingProbeStopper
