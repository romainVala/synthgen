"""Adaptive stochastic gradient descent (ASGD, Klein et al. 2009), the default optimiser of Elastix."""
from typing import Optional

import torch


class AdaptiveStochasticGradientDescent:
    """``theta <- theta - gamma(t) * g``, with the gain ``gamma(t) = a / (t + A) ** alpha``. The time ``t`` only
    advances when successive gradients are not aligned: ``t <- max(0, t + f(-g_k . g_{k-1}))`` with the
    sigmoid ``f`` going from ``f_min < 0`` (consistent gradients: the step stays large, t decreases) to
    ``f_max > 0`` (gradients that oppose each other: noise around the optimum, t increases, the step
    shrinks). The steps are taken on the scaled parameters ``theta * scales``.

    The state (time, previous gradient) is kept in tensors on the device of ``scales`` and `step` only runs
    tensor operations: no value is read back to Python, so the iterations can be queued on a GPU (and
    captured in a CUDA graph) without waiting for it.

    Args:
        scales: physical shift per unit of each parameter (see `Transform.parameter_scales`).
        a, A, alpha: gain parameters (``a`` is set by `estimate_gain`).
        omega: width of the sigmoid, in units of squared (scaled) gradient.
        max_step: largest step (norm in the scaled parameters, i.e. in mm); larger steps are shortened.
    """

    def __init__(self, scales: torch.Tensor, a: float, A: float = 20.0, alpha: float = 1.0, omega: float = 1.0,
                 f_max: float = 1.0, f_min: float = -0.8, max_step: float = float("inf")):
        self.scales, self.a, self.A, self.alpha, self.omega = scales, a, A, alpha, omega
        self.f_max, self.f_min, self.max_step = f_max, f_min, max_step
        self._time = torch.zeros((), dtype=scales.dtype, device=scales.device)
        self._previous = torch.zeros_like(scales)
        self._has_previous = torch.zeros((), dtype=torch.bool, device=scales.device)

    @property
    def time(self) -> float:
        return float(self._time)

    @property
    def gain(self) -> float:
        return float(self._gain())

    def _gain(self) -> torch.Tensor:
        return self.a / (self._time + self.A) ** self.alpha

    def _sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        e = torch.exp((-x / self.omega).clamp(-50.0, 50.0))
        return self.f_min + (self.f_max - self.f_min) / (1 - (self.f_max / self.f_min) * e)

    def step(self, parameters: torch.Tensor, gradient: torch.Tensor,
             valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """New parameters. ``valid`` (a boolean tensor) set to False leaves the parameters and the state
        unchanged (the gradient could not be measured)."""
        scaled = gradient / self.scales
        move = self._gain() * scaled                   # step in the scaled parameters (mm)
        if self.max_step != float("inf"):              # a noisy gradient must not throw the image away
            move = move * (self.max_step / move.norm().clamp_min(1e-30)).clamp_max(1.0)
        updated = parameters - move / self.scales
        time = (self._time + self._sigmoid(-(scaled * self._previous).sum())).clamp_min(0.0)
        time = torch.where(self._has_previous, time, self._time)
        if valid is not None:
            updated = torch.where(valid, updated, parameters)
            time = torch.where(valid, time, self._time)
            scaled = torch.where(valid, scaled, self._previous)
        self._time.copy_(time)
        self._previous.copy_(scaled)
        self._has_previous.copy_(self._has_previous | (True if valid is None else valid))
        return updated


def estimate_gain(gradient_norm: float, max_step_length: float, A: float = 20.0, alpha: float = 1.0) -> float:
    """``a`` such that the first step moves the image by about ``max_step_length`` (mm) for a gradient of the
    typical norm (in the scaled parameters): ``gamma(0) * |g| = max_step_length``."""
    return max_step_length * A ** alpha / max(gradient_norm, 1e-12)
