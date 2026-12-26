import torch
import torch.nn as nn
import torch.nn.functional as F


def profile_loss(logits, target, min_total=1e-4, pseudocount=1e-6):
    """KL divergence between observed and predicted profiles on active stages."""
    total = target.sum(-1)
    active = total > min_total
    observed = (target + pseudocount) / (total.unsqueeze(-1) + pseudocount * target.shape[-1]).clamp_min(pseudocount)
    kl = (observed * (observed.clamp_min(pseudocount).log() - F.log_softmax(logits, dim=-1))).sum(-1)
    return kl[active].mean() if active.any() else logits.sum() * 0


def count_loss(predicted_log_total, target, inactive_weight=0.25):
    """Weighted SmoothL1 loss on log1p total signal."""
    target_log_total = torch.log1p(target.sum(-1))
    weights = torch.where(
        target_log_total > 1e-4,
        torch.ones_like(target_log_total),
        torch.full_like(target_log_total, inactive_weight),
    )
    element_loss = F.smooth_l1_loss(predicted_log_total, target_log_total, reduction="none")
    return (element_loss * weights).sum() / weights.sum().clamp_min(1e-8)


def activity_loss(logits, target, threshold=1.0):
    active = (target.sum(-1) > threshold).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, active)


class ProfileCountLoss(nn.Module):
    def __init__(self, count_weight=0.5, activity_weight=0.1, inactive_weight=0.25):
        super().__init__()
        self.count_weight = count_weight
        self.activity_weight = activity_weight
        self.inactive_weight = inactive_weight

    def forward(self, profile_logits, predicted_log_total, activity_logits, target):
        if profile_logits.shape != target.shape:
            raise ValueError(f"profile 形状不一致: {profile_logits.shape} != {target.shape}")
        profile = profile_loss(profile_logits, target)
        count = count_loss(predicted_log_total, target, self.inactive_weight)
        activity = activity_loss(activity_logits, target)
        total = profile + self.count_weight * count + self.activity_weight * activity
        return total, profile, count, activity

    def predicted_log_total(self, count_output, activity_logits):
        return count_output
