"""Training CLI for ECG Age & Sex CBMs, CEMs, Multi-Task, and Black-Box baselines.

Supports `--task age|sex|both`, `--age-bins`, `--concept-set minimal|minimal_subset|rich`,
2-stage Independent (`cbm_independent`) and Sequential (`cbm_sequential`) CBMs
(with optional `--init-stage1-from` Stage-1 checkpoint reuse), BF16/TF32, and early stopping.

Usage:
    .venv/bin/python -m src.train --config configs/dev.yaml --task both --age-bins --concept-set rich --model-type cbm_sequential --run-dir runs/smoke_both
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score

from src.concepts.schema import ConceptNormalizer, get_schema
from src.data.datasets import ECGAgeSexDataset, create_dataloader
from src.models.cbm import MODEL_TYPE_ALIASES, MODEL_TYPES, ECGModel, build_model, normalize_model_type
from src.models.losses import ConceptLoss, TaskLoss
from src.utils import AgeNormalizer, set_seed


def _move_batch(batch: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


@torch.no_grad()
def _evaluate_split(
    model: ECGModel,
    loader,
    concept_loss_fn: Optional[ConceptLoss],
    task_loss_fn: TaskLoss,
    age_stats: AgeNormalizer,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    t_loss_sum = 0.0
    t_sample_cnt = 0
    c_loss_sum = 0.0
    c_obs_cnt = 0.0
    age_preds, age_gts = [], []
    sex_probs, sex_gts = [], []

    for raw_batch in loader:
        b = _move_batch(raw_batch, device)
        bs = int(b["signal"].shape[0])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(b["signal"])
            t_loss, _ = task_loss_fn(out, b["age_norm"], b["sex"], b["age_bin"])
            if concept_loss_fn is not None and "c_raw" in out:
                c_loss = concept_loss_fn(
                    out["c_raw"], out["c_act"], out["c_logvar"], b["concepts_norm"], b["concept_mask"],
                    angle_vec=out.get("angle_vec"),
                )
                obs_w = float(torch.clamp(b["concept_mask"].float().sum(), min=1.0).item())
                c_loss_sum += float(c_loss.item()) * obs_w
                c_obs_cnt += obs_w
        t_loss_sum += float(t_loss.item()) * bs
        t_sample_cnt += bs

        if "age_mu_norm" in out:
            mu_yr = age_stats.inverse_transform(out["age_mu_norm"].float().cpu().numpy())
            age_preds.append(mu_yr)
            age_gts.append(b["age"].float().cpu().numpy())
        if "sex_logit" in out:
            sp = torch.sigmoid(out["sex_logit"].float()).cpu().numpy()
            sex_probs.append(sp)
            sex_gts.append(b["sex"].float().cpu().numpy())

    metrics: Dict[str, float] = {
        "val_task_loss": float(t_loss_sum / max(t_sample_cnt, 1)),
        "val_concept_loss": float(c_loss_sum / max(c_obs_cnt, 1.0)) if c_obs_cnt > 0.0 else 0.0,
    }
    if age_preds:
        yp = np.concatenate(age_preds)
        yt = np.concatenate(age_gts)
        metrics["val_age_mae"] = float(np.mean(np.abs(yp - yt)))
    if sex_probs:
        sp = np.concatenate(sex_probs)
        st = np.concatenate(sex_gts)
        if len(np.unique(st)) > 1:
            metrics["val_sex_auroc"] = float(roc_auc_score(st, sp))
        metrics["val_sex_acc"] = float(np.mean((sp >= 0.5) == (st >= 0.5)))
    return metrics


@torch.no_grad()
def _evaluate_gt_task_split(
    model: ECGModel,
    loader,
    task_loss_fn: TaskLoss,
    age_stats: AgeNormalizer,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate TaskHead directly on ground-truth standardized concepts (Independent CBM validation)."""
    model.eval()
    t_loss_sum = 0.0
    t_sample_cnt = 0
    age_preds, age_gts = [], []
    sex_probs, sex_gts = [], []

    for raw_batch in loader:
        b = _move_batch(raw_batch, device)
        bs = int(b["signal"].shape[0])
        c_gt = b["concepts_norm"] * (b["concept_mask"] > 0.5).to(b["concepts_norm"].dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            c_lin = model.expand_concepts_for_linear(c_gt)
            out = model.task_head(c_lin)
            t_loss, _ = task_loss_fn(out, b["age_norm"], b["sex"], b["age_bin"])
        t_loss_sum += float(t_loss.item()) * bs
        t_sample_cnt += bs

        if "age_mu_norm" in out:
            mu_yr = age_stats.inverse_transform(out["age_mu_norm"].float().cpu().numpy())
            age_preds.append(mu_yr)
            age_gts.append(b["age"].float().cpu().numpy())
        if "sex_logit" in out:
            sp = torch.sigmoid(out["sex_logit"].float()).cpu().numpy()
            sex_probs.append(sp)
            sex_gts.append(b["sex"].float().cpu().numpy())

    metrics: Dict[str, float] = {
        "val_gt_task_loss": float(t_loss_sum / max(t_sample_cnt, 1)),
    }
    if age_preds:
        yp = np.concatenate(age_preds)
        yt = np.concatenate(age_gts)
        metrics["val_gt_age_mae"] = float(np.mean(np.abs(yp - yt)))
    if sex_probs:
        sp = np.concatenate(sex_probs)
        st = np.concatenate(sex_gts)
        if len(np.unique(st)) > 1:
            metrics["val_gt_sex_auroc"] = float(roc_auc_score(st, sp))
        metrics["val_gt_sex_acc"] = float(np.mean((sp >= 0.5) == (st >= 0.5)))
    return metrics


def _load_stage1_from(model: ECGModel, init_stage1_from: Path, device: torch.device) -> Path:
    """Copy frozen Stage-1 encoder + concept_head weights from an existing run or checkpoint."""
    ckpt_p = (init_stage1_from / "best_model.pt") if init_stage1_from.is_dir() else init_stage1_from
    if not ckpt_p.exists():
        raise FileNotFoundError(f"--init-stage1-from checkpoint not found: {ckpt_p}")
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    ckpt_cs = str(ckpt.get("concept_set", ""))
    ckpt_sr = int(ckpt.get("input_sr", 100))
    if ckpt_cs != model.schema.name or ckpt_sr != int(model.input_sr):
        raise ValueError(
            f"--init-stage1-from mismatch: checkpoint has concept_set={ckpt_cs}, input_sr={ckpt_sr}, "
            f"expected concept_set={model.schema.name}, input_sr={model.input_sr}"
        )
    src_state = ckpt["model_state"]
    s1_state = {
        k: v
        for k, v in src_state.items()
        if k.startswith("encoder.") or k.startswith("concept_head.")
    }
    if not s1_state:
        raise ValueError(f"No encoder/concept_head weights found in {ckpt_p}")
    missing, unexpected = model.load_state_dict(s1_state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("task_head.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"Unexpected Stage-1 load mismatch: missing={bad_missing}, unexpected={unexpected}")
    return ckpt_p


def _save_checkpoint(
    path: Path,
    model: ECGModel,
    cfg: dict,
    normalizer: ConceptNormalizer,
    age_stats: AgeNormalizer,
    epoch: int,
    metrics: Dict[str, float],
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg,
            "concept_set": model.schema.name,
            "model_type": model.model_type,
            "input_sr": int(model.input_sr),
            "task": model.task,
            "age_bins": model.age_bins,
            "normalizer": normalizer.to_dict(),
            "age_stats": age_stats.to_dict(),
            "best_epoch": int(epoch),
            "val_metrics": metrics,
        },
        path,
    )


def train_from_config(
    cfg: dict,
    run_dir: Path,
    device: torch.device,
    init_stage1_from: Optional[Path] = None,
) -> Dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    ccfg = cfg["concepts"]
    dcfg = cfg["data"]

    set_seed(int(tcfg.get("seed", 42)))

    cache_dir = Path(dcfg["cache_dir"])
    concept_set = str(ccfg["concept_set"])
    model_type = normalize_model_type(str(mcfg["type"]))
    mcfg["type"] = model_type
    task = str(tcfg["task"])
    age_bins = bool(tcfg.get("age_bins", True) and task in {"age", "both"})

    schema = get_schema(concept_set)
    norm42 = ConceptNormalizer.load(cache_dir / "normalizer_42.json")
    norm_sliced = norm42.slice_to_schema(schema)
    age_stats = AgeNormalizer.load(cache_dir / "age_stats.json")

    norm_sliced.save(run_dir / "normalizer.json")
    age_stats.save(run_dir / "age_stats.json")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    train_ds = ECGAgeSexDataset(cache_dir / "ptbxl_train.h5", concept_set, norm42, age_stats, augment=True)
    val_ds = ECGAgeSexDataset(cache_dir / "ptbxl_val.h5", concept_set, norm42, age_stats, augment=False)

    bs = int(tcfg.get("batch_size", 128))
    nw = int(tcfg.get("num_workers", 4))
    train_loader = create_dataloader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = create_dataloader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    model = build_model(cfg, schema).to(device)
    if train_ds.sampling_rate != model.input_sr or val_ds.sampling_rate != model.input_sr:
        raise ValueError(
            f"Sampling rate mismatch: model expects {model.input_sr} Hz, "
            f"but train_ds={train_ds.sampling_rate} Hz and val_ds={val_ds.sampling_rate} Hz."
        )
    use_amp = (device.type == "cuda") and bool(tcfg.get("bf16", True))

    var_reg = float(tcfg.get("var_reg_weight", 1e-3))
    concept_loss_fn = None if model_type == "blackbox" else ConceptLoss(schema, var_reg_weight=var_reg).to(device)
    task_loss_fn = TaskLoss(
        task=task,
        age_bins=age_bins,
        w_age=float(tcfg.get("w_age", 1.0)),
        w_sex=float(tcfg.get("w_sex", 1.0)),
        w_age_bins=float(tcfg.get("w_age_bins", 0.3)),
        var_reg_weight=var_reg,
    ).to(device)

    history: List[Dict[str, float]] = []
    ckpt_path = run_dir / "best_model.pt"
    t0 = time.time()

    stage1_reused_from: Optional[str] = None
    if model_type in {"cbm_sequential", "cbm_independent"}:
        # Stage 1: Train encoder + concept_head on ConceptLoss (or load frozen Stage 1 checkpoint)
        s1_epochs = int(tcfg.get("stage1_epochs", 35))
        s2_epochs = int(tcfg.get("stage2_epochs", 25))
        patience = int(tcfg.get("early_stopping_patience", 10))

        assert model.concept_head is not None and concept_loss_fn is not None
        if init_stage1_from is not None:
            resolved_s1 = _load_stage1_from(model, init_stage1_from, device)
            stage1_reused_from = str(resolved_s1)
            print(f"[S1] Reusing Stage-1 encoder + concept_head from {resolved_s1}")
        else:
            s1_params = list(model.encoder.parameters()) + list(model.concept_head.parameters())
            opt1 = torch.optim.AdamW(s1_params, lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(s1_epochs, 1), eta_min=1e-5)

            best_c_loss = float("inf")
            best_s1_state = copy.deepcopy(model.state_dict())
            wait = 0

            for ep in range(1, s1_epochs + 1):
                model.train()
                tr_c_sum = 0.0
                tr_c_obs = 0.0
                for raw_batch in train_loader:
                    b = _move_batch(raw_batch, device)
                    opt1.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = model(b["signal"])
                        loss = concept_loss_fn(
                            out["c_raw"], out["c_act"], out["c_logvar"], b["concepts_norm"], b["concept_mask"],
                            angle_vec=out.get("angle_vec"),
                        )
                    loss.backward()
                    nn.utils.clip_grad_norm_(s1_params, 2.0)
                    opt1.step()
                    obs_w = float(torch.clamp(b["concept_mask"].float().sum(), min=1.0).item())
                    tr_c_sum += float(loss.item()) * obs_w
                    tr_c_obs += obs_w
                sched1.step()

                vm = _evaluate_split(model, val_loader, concept_loss_fn, task_loss_fn, age_stats, device, use_amp)
                vm["stage"] = 1
                vm["epoch"] = ep
                vm["train_concept_loss"] = float(tr_c_sum / max(tr_c_obs, 1.0))
                history.append(vm)
                print(f"[S1 {ep:02d}/{s1_epochs}] tr_c={vm['train_concept_loss']:.4f} val_c={vm['val_concept_loss']:.4f}")
                if vm["val_concept_loss"] < best_c_loss - 1e-5:
                    best_c_loss = vm["val_concept_loss"]
                    best_s1_state = copy.deepcopy(model.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"[S1] Early stopping at epoch {ep}")
                        break

            model.load_state_dict(best_s1_state)

        # Stage 2: Freeze encoder & concept_head, train transparent task_head
        # - cbm_sequential (Sequential CBM): trained on predicted c_act.detach()
        # - cbm_independent (Independent CBM): trained strictly on GT concepts b["concepts_norm"]
        for p in model.encoder.parameters():
            p.requires_grad = False
        for p in model.concept_head.parameters():
            p.requires_grad = False

        s2_params = list(model.task_head.parameters())
        opt2 = torch.optim.AdamW(s2_params, lr=float(tcfg.get("stage2_lr", 3e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(s2_epochs, 1), eta_min=1e-5)

        best_t_loss = float("inf")
        best_metrics: Dict[str, float] = {}
        wait = 0

        for ep in range(1, s2_epochs + 1):
            model.eval()
            model.task_head.train()
            tr_t_sum = 0.0
            tr_t_cnt = 0
            for raw_batch in train_loader:
                b = _move_batch(raw_batch, device)
                bs_cur = int(b["signal"].shape[0])
                opt2.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if model_type == "cbm_independent":
                        c_gt = b["concepts_norm"] * (b["concept_mask"] > 0.5).to(b["concepts_norm"].dtype)
                        out = model.task_head(model.expand_concepts_for_linear(c_gt))
                    else:
                        out = model(b["signal"])
                    loss, _ = task_loss_fn(out, b["age_norm"], b["sex"], b["age_bin"])
                loss.backward()
                nn.utils.clip_grad_norm_(s2_params, 2.0)
                opt2.step()
                tr_t_sum += float(loss.item()) * bs_cur
                tr_t_cnt += bs_cur
            sched2.step()

            vm = _evaluate_split(model, val_loader, concept_loss_fn, task_loss_fn, age_stats, device, use_amp)
            if model_type == "cbm_independent":
                gt_vm = _evaluate_gt_task_split(model, val_loader, task_loss_fn, age_stats, device, use_amp)
                vm.update(gt_vm)
                sel_loss = gt_vm["val_gt_task_loss"]
            else:
                sel_loss = vm["val_task_loss"]
            vm["stage"] = 2
            vm["epoch"] = ep
            vm["train_task_loss"] = float(tr_t_sum / max(tr_t_cnt, 1))
            history.append(vm)
            age_str = f" mae={vm['val_age_mae']:.2f}" if "val_age_mae" in vm else ""
            sex_str = f" auroc={vm['val_sex_auroc']:.4f}" if "val_sex_auroc" in vm else ""
            gt_str = f" gt_t={vm['val_gt_task_loss']:.4f}" if "val_gt_task_loss" in vm else ""
            print(f"[S2 {ep:02d}/{s2_epochs}] tr_t={vm['train_task_loss']:.4f} val_t={vm['val_task_loss']:.4f}{gt_str}{age_str}{sex_str}")
            if sel_loss < best_t_loss - 1e-5:
                best_t_loss = sel_loss
                best_metrics = vm
                _save_checkpoint(ckpt_path, model, cfg, norm_sliced, age_stats, ep, vm)
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"[S2] Early stopping at epoch {ep}")
                    break

    else:
        # Single-stage joint training (cbm_joint, cem, multitask, blackbox)
        epochs = int(tcfg.get("epochs", 50))
        patience = int(tcfg.get("early_stopping_patience", 10))
        lam_start = float(tcfg.get("lambda_concept_start", 1.0))
        lam_end = float(tcfg.get("lambda_concept_end", 0.5))

        opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)

        best_t_loss = float("inf")
        best_metrics = {}
        wait = 0

        for ep in range(1, epochs + 1):
            frac = (ep - 1) / max(epochs - 1, 1)
            lam_c = lam_end + 0.5 * (lam_start - lam_end) * (1.0 + np.cos(np.pi * frac))

            model.train()
            tr_t_sum = 0.0
            tr_t_cnt = 0
            tr_c_sum = 0.0
            tr_c_obs = 0.0
            for raw_batch in train_loader:
                b = _move_batch(raw_batch, device)
                bs_cur = int(b["signal"].shape[0])
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(b["signal"], gt_concepts_norm=b["concepts_norm"], gt_concept_mask=b["concept_mask"])
                    t_loss, _ = task_loss_fn(out, b["age_norm"], b["sex"], b["age_bin"])
                    if concept_loss_fn is not None and "c_raw" in out:
                        c_loss = concept_loss_fn(
                            out["c_raw"], out["c_act"], out["c_logvar"], b["concepts_norm"], b["concept_mask"],
                            angle_vec=out.get("angle_vec"),
                        )
                        loss = t_loss + lam_c * c_loss
                        obs_w = float(torch.clamp(b["concept_mask"].float().sum(), min=1.0).item())
                        tr_c_sum += float(c_loss.item()) * obs_w
                        tr_c_obs += obs_w
                    else:
                        loss = t_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_t_sum += float(t_loss.item()) * bs_cur
                tr_t_cnt += bs_cur
            sched.step()

            vm = _evaluate_split(model, val_loader, concept_loss_fn, task_loss_fn, age_stats, device, use_amp)
            vm["epoch"] = ep
            vm["lambda_concept"] = float(lam_c)
            vm["train_task_loss"] = float(tr_t_sum / max(tr_t_cnt, 1))
            vm["train_concept_loss"] = float(tr_c_sum / max(tr_c_obs, 1.0)) if tr_c_obs > 0.0 else 0.0
            history.append(vm)
            age_str = f" mae={vm['val_age_mae']:.2f}" if "val_age_mae" in vm else ""
            sex_str = f" auroc={vm['val_sex_auroc']:.4f}" if "val_sex_auroc" in vm else ""
            print(f"[{model_type} {ep:02d}/{epochs}] val_t={vm['val_task_loss']:.4f} val_c={vm['val_concept_loss']:.4f}{age_str}{sex_str}")

            if vm["val_task_loss"] < best_t_loss - 1e-5:
                best_t_loss = vm["val_task_loss"]
                best_metrics = vm
                _save_checkpoint(ckpt_path, model, cfg, norm_sliced, age_stats, ep, vm)
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"[{model_type}] Early stopping at epoch {ep}")
                    break

    if not ckpt_path.exists():
        raise RuntimeError(f"Training failed: no finite validation loss saved checkpoint to {ckpt_path}")

    elapsed = time.time() - t0
    summary = {
        "run_dir": str(run_dir),
        "model_type": model_type,
        "input_sr": int(model.input_sr),
        "concept_set": concept_set,
        "task": task,
        "age_bins": age_bins,
        "elapsed_s": round(elapsed, 2),
        "stage1_reused_from": stage1_reused_from,
        "best_val": best_metrics,
        "history": history,
    }
    (run_dir / "train_history.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECG Age & Sex CBM/CEM/BlackBox models.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", choices=("age", "sex", "both"), default=None)
    parser.add_argument("--age-bins", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--concept-set", choices=("minimal", "minimal_subset", "rich"), default=None)
    parser.add_argument("--model-type", choices=MODEL_TYPES + tuple(MODEL_TYPE_ALIASES.keys()), default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--input-sr", type=int, choices=(100, 500), default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--init-stage1-from", type=Path, default=None, help="Optional run dir or checkpoint to reuse Stage-1 encoder + concept_head from.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.task is not None:
        cfg["training"]["task"] = args.task
    if args.age_bins is not None:
        cfg["training"]["age_bins"] = bool(args.age_bins)
    if args.concept_set is not None:
        cfg["concepts"]["concept_set"] = args.concept_set
    if args.model_type is not None:
        cfg["model"]["type"] = normalize_model_type(args.model_type)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.stage1_epochs is not None:
        cfg["training"]["stage1_epochs"] = args.stage1_epochs
    if args.stage2_epochs is not None:
        cfg["training"]["stage2_epochs"] = args.stage2_epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.stage2_lr is not None:
        cfg["training"]["stage2_lr"] = args.stage2_lr
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.input_sr is not None:
        cfg.setdefault("data", {})["sampling_rate"] = int(args.input_sr)
        cfg.setdefault("model", {})["input_sr"] = int(args.input_sr)
    if args.cache_dir is not None:
        cfg["data"]["cache_dir"] = str(args.cache_dir)

    dev_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_str)
    summary = train_from_config(cfg, args.run_dir, device, init_stage1_from=args.init_stage1_from)
    print("Finished training:", json.dumps(summary["best_val"], indent=2))


if __name__ == "__main__":
    main()
