"""FixedTrainingProbeStopper (fixed-train-loss-plateau-v2) matching the official R48 run."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class LossConfig:
    contract_version: str = "fixed-train-loss-plateau-v2"
    min_updates: int = 38000
    initial_updates: int = 38000
    max_updates: int = 48000
    max_wall_seconds: float = 14400.0
    window: int = 200
    comparison_updates: int = 1000
    patience: int = 2
    relative_improvement: float = 0.01
    max_relative_worsening: float = 0.01
    min_lr: float = 1e-300
    lr_factor: float = 0.25
    stage_min_updates: int = 2000


class FixedTrainingProbeStopper:
    VERSION = 2

    def __init__(self, config: LossConfig | dict | None = None):
        self.config = config if isinstance(config, LossConfig) else LossConfig(**(config or {}))
        self.interval = self.config.window
        self.last_step = 0
        self.last_elapsed = 0.0
        self.probe_evaluations = 0
        self.terminal = None
        self.stage = None
        self.reset_step = 0
        self.last_lr = None
        self.flat_windows = 0
        self.pending_lr = None
        self.reduction_used = False
        self.losses: deque[float] = deque(maxlen=2 * self.config.comparison_updates // self.interval)
        self.audit: list[dict] = []

    def needs_probe(self, step: int, raw_loss: float, elapsed_seconds: float) -> bool:
        return (
            not self.terminal
            and math.isfinite(float(raw_loss))
            and step < self.config.max_updates
            and elapsed_seconds < self.config.max_wall_seconds
            and step % self.interval == 0
        )

    def _result(self, action: str = "continue", reason: str = "observing_fixed_training_probe", **extra) -> dict:
        return dict(
            action=action,
            reason=reason,
            converged=(reason == "loss_plateau"),
            step=self.last_step,
            probe_evaluations=self.probe_evaluations,
            **extra,
        )

    def _stop(self, reason: str, **extra) -> dict:
        self.terminal = self._result("stop", reason, **extra)
        return dict(self.terminal)

    def update(self, step: int, raw_loss: float, lr: float, elapsed_seconds: float, *, probe_loss: float | None = None, stage: str = "default") -> dict:
        if self.terminal:
            raise RuntimeError("training already terminal")
        self.last_step = step
        self.last_elapsed = float(elapsed_seconds)
        if not math.isfinite(float(raw_loss)):
            return self._stop("nonfinite_loss", loss_source="optimizer_batch")
        limits = []
        if step >= self.config.max_updates:
            limits.append("max_updates")
        if elapsed_seconds >= self.config.max_wall_seconds:
            limits.append("max_wall_seconds")
        if limits:
            return self._stop("budget_limited", limits=limits)

        changed = self.last_lr is not None and not math.isclose(lr, self.last_lr, rel_tol=1e-8)
        if self.stage != stage or changed:
            self.audit.append(dict(event="comparison_reset", step=step, stage=stage, lr=lr))
            self.stage = stage
            self.reset_step = step - 1
            self.losses.clear()
            self.flat_windows = 0
            if changed:
                self.pending_lr = None
        self.last_lr = lr

        if step % self.interval:
            return self._result()
        if probe_loss is None:
            raise ValueError("probe_loss required at probe interval")
        self.probe_evaluations += 1
        if not math.isfinite(float(probe_loss)):
            return self._stop("nonfinite_loss", loss_source="fixed_training_probe")
        if step - self.reset_step >= self.interval:
            self.losses.append(float(probe_loss))
        if self.pending_lr is not None:
            return self._result("reduce_lr", "awaiting_lr_reduction", suggested_lr=self.pending_lr)

        since = step - self.reset_step
        n = self.config.comparison_updates // self.interval
        if (
            step < self.config.min_updates
            or since < max(2 * self.config.comparison_updates, self.config.stage_min_updates)
            or len(self.losses) < 2 * n
            or step % self.config.comparison_updates
        ):
            return self._result()

        values = list(self.losses)
        old = math.fsum(values[:n]) / n
        recent = math.fsum(values[n:]) / n
        improvement = (old - recent) / max(old, 1e-12)
        flat = (
            recent > old * (1.0 - self.config.relative_improvement)
            and recent <= old * (1.0 + self.config.max_relative_worsening)
            if old > 0
            else recent == 0
        )
        self.flat_windows = self.flat_windows + 1 if flat else 0
        evidence = dict(
            previous_mean_loss=old,
            mean_loss=recent,
            relative_improvement=improvement,
            flat=flat,
            flat_windows=self.flat_windows,
            optimizer_update=step,
            stage=stage,
            lr=lr,
        )
        self.audit.append(dict(event="loss_window", **evidence))
        if self.reduction_used and flat:
            return self._stop("loss_plateau", evidence=evidence)
        if not self.reduction_used and self.flat_windows >= self.config.patience:
            self.reduction_used = True
            self.pending_lr = max(self.config.min_lr, lr * self.config.lr_factor)
            return self._result("reduce_lr", "provisional_loss_plateau", suggested_lr=self.pending_lr, evidence=evidence)
        return self._result(reason="loss_window_checked", evidence=evidence)

    def state_dict(self) -> dict:
        return dict(
            version=self.VERSION,
            kind="fixed_training_probe",
            config=asdict(self.config),
            last_step=self.last_step,
            last_elapsed=self.last_elapsed,
            probe_evaluations=self.probe_evaluations,
            terminal=self.terminal,
            stage=self.stage,
            reset_step=self.reset_step,
            last_lr=self.last_lr,
            flat_windows=self.flat_windows,
            pending_lr=self.pending_lr,
            reduction_used=self.reduction_used,
            audit=self.audit,
            losses=list(self.losses),
        )
