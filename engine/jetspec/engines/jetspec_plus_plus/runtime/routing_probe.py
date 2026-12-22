"""Inference-only H29 routing scores."""
import torch
from torch import nn


def probability_scores(hidden, accept, scores, logp, w, alpha, gap_weight=None, position_weight=None):
    """Return (accept + hidden @ w, scores + scale * logp).

    ``scale`` is ``alpha``, optionally increased by a term in the drafter's
    log-probability gap and by a per-position weight.
    """
    scale = alpha
    if gap_weight is not None:
        # The alternatives arrive in descending drafter order with the held token
        # removed, so this is the gap between the two best alternatives.
        gap = (logp[..., 0] - logp[..., 1]).tanh()
        scale = scale + gap_weight * gap.unsqueeze(-1)
    if position_weight is not None:
        scale = scale + position_weight[:scores.shape[-2]].unsqueeze(-1)
    return accept + hidden.float() @ w, scores + scale * logp


class ProbabilityRoutingHead(nn.Module):
    """Fitted weights for ``probability_scores``, held as FP32 buffers.

    ``_apply`` is overridden so the buffers stay FP32 when the surrounding
    drafter is cast to BF16.
    """
    def __init__(self, state, width, positions, device):
        super().__init__()
        self.margin_count = state['margin_count']
        if self.margin_count not in (4, 8) or state['positions'] != positions:
            raise ValueError('Incompatible routing margin or proposal count')
        self.positions = positions
        for key, shape in [('w', (width,)), ('alpha', ()), ('gap_weight', ()), ('position_weight', (positions,))]:
            value = state.get(key)
            if value is None and key in ('gap_weight', 'position_weight'):
                self.register_buffer(key, None, persistent=False)
                continue
            if not isinstance(value, torch.Tensor) or value.shape != shape or not torch.isfinite(value).all():
                raise ValueError('Invalid probability-head weight: ' + key)
            self.register_buffer(key, value.to(device=device, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse=True):
        saved = dict(self.named_buffers(recurse=False))
        super()._apply(fn, recurse)
        for key, value in saved.items():
            current = getattr(self, key)
            if current.dtype != torch.float32:
                setattr(self, key, value.to(device=current.device, dtype=torch.float32))
        return self

    def forward(self, hidden, accept, scores, logp):
        return probability_scores(hidden, accept, scores, logp, self.w, self.alpha,
                                  self.gap_weight, self.position_weight)
