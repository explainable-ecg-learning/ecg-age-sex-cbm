"""Masked concept losses (soft BCE, heteroscedastic Gaussian NLL, periodic angular loss) and task losses."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.concepts.schema import ConceptSchema


class ConceptLoss(nn.Module):
    """Typed, mask-aware concept loss supporting presence fractions, continuous z, and circular angles."""

    def __init__(self, schema: ConceptSchema, var_reg_weight: float = 1e-3) -> None:
        super().__init__()
        self.schema = schema
        self.var_reg_weight = float(var_reg_weight)
        self.register_buffer(
            "is_presence",
            torch.tensor([s.kind == "presence" for s in schema.specs], dtype=torch.bool),
        )
        self.register_buffer(
            "is_continuous",
            torch.tensor([s.kind == "continuous" for s in schema.specs], dtype=torch.bool),
        )
        self.register_buffer(
            "is_angle",
            torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
        )

    def forward(
        self,
        c_raw: torch.Tensor,
        c_act: torch.Tensor,
        c_logvar: torch.Tensor,
        target_norm: torch.Tensor,
        mask: torch.Tensor,
        angle_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c_raw = c_raw.float()
        c_act = c_act.float()
        c_logvar = c_logvar.float()
        target_norm = target_norm.float()
        mask = mask.float()
        losses = torch.zeros_like(c_raw, dtype=torch.float32)

        if self.is_presence.any():
            p = self.is_presence
            bce = F.binary_cross_entropy_with_logits(
                c_raw[:, p], torch.clamp(target_norm[:, p], 0.0, 1.0), reduction="none"
            )
            losses[:, p] = bce

        if self.is_continuous.any():
            c = self.is_continuous
            lv = c_logvar[:, c]
            sq = (c_act[:, c] - target_norm[:, c]) ** 2
            nll = 0.5 * (torch.exp(-lv) * sq + lv) + self.var_reg_weight * (lv ** 2)
            losses[:, c] = nll

        if self.is_angle.any():
            a = self.is_angle
            lv = c_logvar[:, a]
            # Smooth periodic angular error: 1 - cos(theta_hat - theta_gt) in [0, 2]
            ang_err = 1.0 - torch.cos(c_act[:, a] - target_norm[:, a])
            nll_a = torch.exp(-lv) * ang_err + 0.5 * lv + self.var_reg_weight * (lv ** 2)
            losses[:, a] = nll_a

        masked = losses * mask
        denom = torch.clamp(mask.sum(), min=1.0)
        total = masked.sum() / denom

        # Mild neutral prior on unobserved continuous slots so missingness does not drift unboundedly
        if self.is_continuous.any():
            c = self.is_continuous
            unobs = (1.0 - mask[:, c])
            if float(unobs.sum().item()) > 0.5:
                prior_pen = 0.05 * ((c_act[:, c] ** 2) * unobs).sum() / torch.clamp(unobs.sum(), min=1.0)
                total = total + prior_pen

        # Keep unconstrained (sin, cos) vector near the unit circle for numerical stability
        if angle_vec is not None and self.is_angle.any():
            norm_sq = (angle_vec.float() ** 2).sum(dim=-1)
            unit_reg = 1e-3 * ((norm_sq - 1.0) ** 2).mean()
            total = total + unit_reg

        return total


class TaskLoss(nn.Module):
    """Task loss for continuous standardized Age, binary Sex, and optional 6-class Age bins."""

    def __init__(
        self,
        task: str = "both",
        age_bins: bool = True,
        w_age: float = 1.0,
        w_sex: float = 1.0,
        w_age_bins: float = 0.3,
        var_reg_weight: float = 1e-3,
    ) -> None:
        super().__init__()
        self.task = task
        self.age_bins = bool(age_bins and task in {"age", "both"})
        self.w_age = float(w_age)
        self.w_sex = float(w_sex)
        self.w_age_bins = float(w_age_bins)
        self.var_reg_weight = float(var_reg_weight)

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        age_norm: torch.Tensor,
        sex: torch.Tensor,
        age_bin: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = torch.zeros((), device=age_norm.device, dtype=torch.float32)
        parts: Dict[str, float] = {}

        if "age_mu_norm" in out:
            mu = out["age_mu_norm"].float()
            lv = out["age_logvar_norm"].float()
            age_n = age_norm.float()
            huber = F.smooth_l1_loss(mu, age_n, beta=0.5)
            nll = 0.5 * torch.mean(torch.exp(-lv) * ((mu - age_n) ** 2) + lv)
            reg = self.var_reg_weight * torch.mean(lv ** 2)
            l_age = 0.5 * huber + 0.5 * nll + reg
            total = total + self.w_age * l_age
            parts["loss_age"] = float(l_age.detach().item())

        if "sex_logit" in out:
            l_sex = F.binary_cross_entropy_with_logits(out["sex_logit"].float(), sex.float())
            total = total + self.w_sex * l_sex
            parts["loss_sex"] = float(l_sex.detach().item())

        if "age_bin_logits" in out and self.age_bins:
            l_bins = F.cross_entropy(out["age_bin_logits"].float(), age_bin.long())
            total = total + self.w_age_bins * l_bins
            parts["loss_age_bins"] = float(l_bins.detach().item())

        return total, parts
