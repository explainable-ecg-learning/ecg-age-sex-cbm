"""Six ECG Age/Sex model families: cbm_independent, cbm_sequential, cbm_joint, continuous cem, multitask, blackbox."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.concepts.schema import ConceptSchema
from src.models.encoder import TemporalEncoder1D
from src.utils import AGE_BIN_LABELS, NUM_AGE_BINS, AgeNormalizer

MODEL_TYPES: Tuple[str, ...] = ("cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask", "blackbox")
MODEL_TYPE_ALIASES: Dict[str, str] = {"cbm_detached": "cbm_sequential"}


def normalize_model_type(model_type: str) -> str:
    """Map legacy model identifiers (e.g. `cbm_detached`) to canonical `cbm_sequential`."""
    m = str(model_type)
    return MODEL_TYPE_ALIASES.get(m, m)


class ConceptHead(nn.Module):
    """Heteroscedastic concept prediction head `(mu/logit, log_var)` aligned with `ConceptSchema`."""

    def __init__(self, latent_dim: int, schema: ConceptSchema) -> None:
        super().__init__()
        self.schema = schema
        K = schema.num_concepts
        self.proj = nn.Sequential(
            nn.Linear(latent_dim, max(latent_dim // 2, 128)),
            nn.GELU(),
        )
        hdim = max(latent_dim // 2, 128)
        self.mu_head = nn.Linear(hdim, K)
        self.logvar_head = nn.Linear(hdim, K)
        self.n_angles = len(schema.angle_indices)
        self.angle_vec_head: Optional[nn.Linear] = (
            nn.Linear(hdim, 2 * self.n_angles) if self.n_angles > 0 else None
        )

        self.register_buffer(
            "is_presence",
            torch.tensor([s.kind == "presence" for s in schema.specs], dtype=torch.bool),
        )
        self.register_buffer(
            "is_angle",
            torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
        )

    def forward_with_angles(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h = self.proj(z)
        raw = self.mu_head(h)
        logvar = torch.clamp(self.logvar_head(h), min=-6.0, max=4.0)

        # Activated concept vector for downstream bottleneck & interpretability:
        # presence -> sigmoid in [0, 1], angle_deg -> atan2(sin, cos) in (-pi, pi], continuous -> linear z
        act = raw.clone()
        if self.is_presence.any():
            act[:, self.is_presence] = torch.sigmoid(raw[:, self.is_presence])
        angle_vec: Optional[torch.Tensor] = None
        if self.is_angle.any() and self.angle_vec_head is not None:
            angle_vec = self.angle_vec_head(h).view(h.shape[0], self.n_angles, 2)
            # Small epsilon prevents NaN gradient at exact (0, 0)
            u_sin = angle_vec[..., 0]
            u_cos = angle_vec[..., 1] + 1e-6 * (angle_vec[..., 1].abs() < 1e-6).to(angle_vec.dtype)
            act[:, self.is_angle] = torch.atan2(u_sin, u_cos)
        return raw, act, logvar, angle_vec

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw, act, logvar, _ = self.forward_with_angles(z)
        return raw, act, logvar


class ConceptEmbeddingLayer(nn.Module):
    """Non-saturating Continuous + Presence Concept Embedding Layer."""

    def __init__(self, latent_dim: int, schema: ConceptSchema, emb_size: int = 16) -> None:
        super().__init__()
        self.schema = schema
        self.K = schema.num_concepts
        self.emb_size = int(emb_size)

        self.emb_net = nn.Sequential(
            nn.Linear(latent_dim, max(latent_dim // 2, self.K * self.emb_size)),
            nn.GELU(),
            nn.Linear(max(latent_dim // 2, self.K * self.emb_size), 2 * self.K * self.emb_size),
        )
        # Learnable linear residual weights so extreme continuous z values never saturate
        self.w_cont = nn.Parameter(torch.randn(self.K, self.emb_size) * 0.05)

        self.register_buffer(
            "is_presence",
            torch.tensor([s.kind == "presence" for s in schema.specs], dtype=torch.bool),
        )
        self.register_buffer(
            "is_angle",
            torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
        )

    def get_pair_embeddings(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        raw = self.emb_net(z).view(B, self.K, 2, self.emb_size)
        return raw[:, :, 0, :], raw[:, :, 1, :]

    def mix(
        self,
        c_pos: torch.Tensor,
        c_neg: torch.Tensor,
        c_act: torch.Tensor,
    ) -> torch.Tensor:
        """Mix concept embeddings given activated concepts `(B, K)` (presence [0,1], cont z, angle rad)."""
        pres = self.is_presence  # (K,)
        ang = self.is_angle      # (K,)
        pres_b = pres.unsqueeze(0)
        ang_b = ang.unsqueeze(0)

        gate_cont = torch.sigmoid(c_act)
        gate_ang = 0.5 * (1.0 + torch.cos(c_act))
        gate = torch.where(pres_b, c_act, torch.where(ang_b, gate_ang, gate_cont)).unsqueeze(-1)
        mixed = gate * c_pos + (1.0 - gate) * c_neg

        if (~pres).any():
            lin_ang = torch.sin(c_act)
            lin_val = torch.where(ang_b, lin_ang, c_act)
            cont_scale = torch.where(pres_b, torch.zeros_like(c_act), lin_val).unsqueeze(-1)
            mixed = mixed + cont_scale * self.w_cont.unsqueeze(0)

        return mixed.reshape(c_act.shape[0], self.K * self.emb_size)


class TaskHead(nn.Module):
    """Configurable prediction head for `age`, `sex`, or `both` (+ optional 6-class `age_bins`)."""

    def __init__(
        self,
        in_dim: int,
        task: str = "both",
        age_bins: bool = True,
        hidden_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if task not in {"age", "sex", "both"}:
            raise ValueError(f"Unsupported task '{task}'")
        self.task = task
        self.age_bins = bool(age_bins and task in {"age", "both"})
        self.hidden_dim = int(hidden_dim)

        if self.hidden_dim > 0:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            feat_dim = self.hidden_dim
        else:
            self.trunk = nn.Identity()
            feat_dim = in_dim

        self.age_head = nn.Linear(feat_dim, 2) if task in {"age", "both"} else None
        self.sex_head = nn.Linear(feat_dim, 1) if task in {"sex", "both"} else None
        self.age_bin_head = nn.Linear(feat_dim, NUM_AGE_BINS) if self.age_bins else None

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(x)
        out: Dict[str, torch.Tensor] = {}
        if self.age_head is not None:
            age_out = self.age_head(h)
            out["age_mu_norm"] = age_out[:, 0]
            out["age_logvar_norm"] = torch.clamp(age_out[:, 1], min=-6.0, max=4.0)
        if self.sex_head is not None:
            out["sex_logit"] = self.sex_head(h).squeeze(-1)
        if self.age_bin_head is not None:
            out["age_bin_logits"] = self.age_bin_head(h)
        return out


class ECGModel(nn.Module):
    """Unified wrapper for all 5 ECG Age/Sex model families."""

    def __init__(
        self,
        model_type: str,
        schema: ConceptSchema,
        task: str = "both",
        age_bins: bool = True,
        in_channels: int = 12,
        base_channels: int = 64,
        emb_size: int = 16,
        dropout: float = 0.2,
        mc_dropout_rate: float = 0.1,
        rand_int_prob: float = 0.25,
        input_sr: int = 100,
    ) -> None:
        super().__init__()
        model_type = normalize_model_type(model_type)
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model_type '{model_type}', expected one of {MODEL_TYPES}")

        self.model_type = model_type
        self.schema = schema
        self.task = task
        self.age_bins = bool(age_bins and task in {"age", "both"})
        self.emb_size = int(emb_size)
        self.rand_int_prob = float(rand_int_prob)
        self.input_sr = int(input_sr)

        self.encoder = TemporalEncoder1D(
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
            mc_dropout_rate=mc_dropout_rate,
            input_sr=self.input_sr,
        )
        latent_dim = self.encoder.latent_dim

        self.concept_head: Optional[ConceptHead] = (
            None if model_type == "blackbox" else ConceptHead(latent_dim, schema)
        )
        self.cem_layer: Optional[ConceptEmbeddingLayer] = (
            ConceptEmbeddingLayer(latent_dim, schema, emb_size=emb_size)
            if model_type == "cem"
            else None
        )

        self.register_buffer(
            "_linear_is_angle",
            torch.tensor([s.kind == "angle_deg" for s in schema.specs], dtype=torch.bool),
            persistent=False,
        )
        cbm_in_dim = schema.num_concepts + len(schema.angle_indices)

        if model_type in {"cbm_independent", "cbm_sequential", "cbm_joint"}:
            self.task_head = TaskHead(cbm_in_dim, task=task, age_bins=self.age_bins, hidden_dim=0)
        elif model_type == "cem":
            self.task_head = TaskHead(
                schema.num_concepts * emb_size, task=task, age_bins=self.age_bins, hidden_dim=0
            )
        else:  # multitask | blackbox
            self.task_head = TaskHead(latent_dim, task=task, age_bins=self.age_bins, hidden_dim=128, dropout=dropout)

    def expand_concepts_for_linear(self, c_used: torch.Tensor) -> torch.Tensor:
        """Expand (B, K) concepts into smooth linear task features with (sin θ, cos θ) for angles."""
        if not self._linear_is_angle.any():
            return c_used
        parts = []
        for k, spec in enumerate(self.schema.specs):
            col = c_used[:, k]
            if spec.kind == "angle_deg":
                parts.append(torch.sin(col).unsqueeze(-1))
                parts.append(torch.cos(col).unsqueeze(-1))
            else:
                parts.append(col.unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        gt_concepts_norm: Optional[torch.Tensor] = None,
        gt_concept_mask: Optional[torch.Tensor] = None,
        interventions: Optional[torch.Tensor] = None,
        intervention_mask: Optional[torch.Tensor] = None,
        use_gt_concepts: bool = False,
        mc_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        z = self.encoder(x, mc_dropout=mc_dropout)
        out: Dict[str, torch.Tensor] = {"latent": z}

        if self.model_type == "blackbox":
            out.update(self.task_head(z))
            return out

        assert self.concept_head is not None
        c_raw, c_act, c_logvar, angle_vec = self.concept_head.forward_with_angles(z)
        out["c_raw"] = c_raw
        out["c_act"] = c_act
        out["c_logvar"] = c_logvar
        if angle_vec is not None:
            out["angle_vec"] = angle_vec

        if self.model_type == "multitask":
            out.update(self.task_head(z))
            return out

        # Bottleneck mixing for cbm_independent, cbm_sequential, cbm_joint, cem
        c_used = c_act
        if self.model_type in {"cbm_independent", "cbm_sequential"}:
            c_used = c_used.detach()
        elif self.training and gt_concept_mask is not None:
            # Prevent task gradients from smuggling waveform features through unsupervised (mask == 0) slots
            c_used = torch.where(gt_concept_mask > 0.5, c_used, c_used.detach())

        if use_gt_concepts and gt_concepts_norm is not None:
            if gt_concept_mask is not None:
                c_used = torch.where(gt_concept_mask > 0.5, gt_concepts_norm, c_used)
            else:
                c_used = gt_concepts_norm
        elif interventions is not None and intervention_mask is not None:
            c_used = torch.where(intervention_mask > 0.5, interventions, c_used)
        elif (
            self.training
            and self.model_type in {"cbm_joint", "cem"}
            and self.rand_int_prob > 0.0
            and gt_concepts_norm is not None
            and gt_concept_mask is not None
        ):
            rand_m = (torch.rand_like(gt_concept_mask) < self.rand_int_prob) & (gt_concept_mask > 0.5)
            c_used = torch.where(rand_m, gt_concepts_norm, c_used)

        out["c_used"] = c_used

        if self.model_type == "cem":
            assert self.cem_layer is not None
            c_pos, c_neg = self.cem_layer.get_pair_embeddings(z)
            e_flat = self.cem_layer.mix(c_pos, c_neg, c_used)
            out["c_pos"] = c_pos
            out["c_neg"] = c_neg
            out["cem_embeddings"] = e_flat
            out.update(self.task_head(e_flat))
        else:
            out.update(self.task_head(self.expand_concepts_for_linear(c_used)))

        return out

    @torch.no_grad()
    def predict_with_mc_uncertainty(
        self,
        x: torch.Tensor,
        age_stats: Optional[AgeNormalizer] = None,
        n_mc: int = 10,
        interventions: Optional[torch.Tensor] = None,
        intervention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run BatchNorm-safe MC-Dropout passes to decompose aleatoric & epistemic uncertainty."""
        was_training = self.training
        self.eval()

        age_mus, age_vars = [], []
        sex_probs = []
        c_acts, c_vars = [], []
        age_bin_probs = []

        for _ in range(max(1, n_mc)):
            out = self.forward(
                x,
                interventions=interventions,
                intervention_mask=intervention_mask,
                mc_dropout=(n_mc > 1),
            )
            if "age_mu_norm" in out:
                mu_norm = out["age_mu_norm"]
                var_norm = torch.exp(out["age_logvar_norm"])
                if age_stats is not None:
                    mu_yr = mu_norm * age_stats.std_ + age_stats.mean_
                    var_yr = var_norm * (age_stats.std_ ** 2)
                else:
                    mu_yr = mu_norm
                    var_yr = var_norm
                age_mus.append(mu_yr)
                age_vars.append(var_yr)
            if "sex_logit" in out:
                sex_probs.append(torch.sigmoid(out["sex_logit"]))
            if "age_bin_logits" in out:
                age_bin_probs.append(torch.softmax(out["age_bin_logits"], dim=-1))
            if "c_act" in out:
                c_acts.append(out["c_act"])
                c_vars.append(torch.exp(out["c_logvar"]))

        if was_training:
            self.train()

        res: Dict[str, torch.Tensor] = {}
        if age_mus:
            mu_stk = torch.stack(age_mus, dim=0)
            var_stk = torch.stack(age_vars, dim=0)
            res["age_pred"] = mu_stk.mean(dim=0)
            res["age_epistemic_std"] = mu_stk.std(dim=0, unbiased=False)
            res["age_aleatoric_std"] = torch.sqrt(var_stk.mean(dim=0))
            res["age_total_std"] = torch.sqrt(var_stk.mean(dim=0) + mu_stk.var(dim=0, unbiased=False))
        if sex_probs:
            sp_stk = torch.stack(sex_probs, dim=0)
            p_mean = sp_stk.mean(dim=0)
            ale_var = (sp_stk * (1.0 - sp_stk)).mean(dim=0)
            res["sex_prob"] = p_mean
            res["sex_epistemic_std"] = sp_stk.std(dim=0, unbiased=False)
            res["sex_aleatoric_std"] = torch.sqrt(torch.clamp(ale_var, min=0.0))
            res["sex_total_std"] = torch.sqrt(torch.clamp(p_mean * (1.0 - p_mean), min=0.0))
        if age_bin_probs:
            res["age_bin_probs"] = torch.stack(age_bin_probs, dim=0).mean(dim=0)
        if c_acts:
            ca_stk = torch.stack(c_acts, dim=0)
            cv_stk = torch.stack(c_vars, dim=0)
            ale_var = cv_stk.mean(dim=0)
            c_mean = ca_stk.mean(dim=0)
            epi_var = ca_stk.var(dim=0, unbiased=False)
            if self.concept_head is not None and self.concept_head.is_presence.any():
                pres = self.concept_head.is_presence
                p_stk = torch.clamp(ca_stk[..., pres], 0.0, 1.0)
                ale_var = ale_var.clone()
                ale_var[..., pres] = (p_stk * (1.0 - p_stk)).mean(dim=0)
            if self.concept_head is not None and self.concept_head.is_angle.any():
                ang = self.concept_head.is_angle
                sin_m = torch.sin(ca_stk[..., ang]).mean(dim=0)
                cos_m = torch.cos(ca_stk[..., ang]).mean(dim=0)
                r_bar = torch.clamp(torch.sqrt(sin_m * sin_m + cos_m * cos_m), max=1.0)
                c_mean = c_mean.clone()
                c_mean[..., ang] = torch.atan2(sin_m, cos_m)
                epi_var = epi_var.clone()
                epi_var[..., ang] = 2.0 * (1.0 - r_bar)
            res["c_act"] = c_mean
            res["c_epistemic_std"] = torch.sqrt(torch.clamp(epi_var, min=0.0))
            res["c_aleatoric_std"] = torch.sqrt(torch.clamp(ale_var, min=0.0))
            res["c_total_std"] = torch.sqrt(torch.clamp(ale_var + epi_var, min=0.0))
        return res


def build_model(cfg: dict, schema: ConceptSchema) -> ECGModel:
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("training", {})
    dcfg = cfg.get("data", {})
    input_sr = int(mcfg.get("input_sr", dcfg.get("sampling_rate", 100)))
    return ECGModel(
        model_type=normalize_model_type(str(mcfg.get("type", "cbm_sequential"))),
        schema=schema,
        task=str(tcfg.get("task", "both")),
        age_bins=bool(tcfg.get("age_bins", True)),
        in_channels=int(mcfg.get("in_channels", 12)),
        base_channels=int(mcfg.get("base_channels", 64)),
        emb_size=int(mcfg.get("emb_size", 16)),
        dropout=float(mcfg.get("dropout", 0.2)),
        mc_dropout_rate=float(mcfg.get("mc_dropout_rate", 0.1)),
        rand_int_prob=float(mcfg.get("rand_int_prob", 0.25)),
        input_sr=input_sr,
    )
