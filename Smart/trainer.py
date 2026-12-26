"""Joint training and evaluation for the BPNet + Puffin-D model."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from loss import ProfileCountLoss
from model.bpnet_puffin_attention import BPNetPuffinAttention


def profile_metrics(logits, target, min_total=1.0):
    predicted = torch.softmax(logits, dim=-1)
    totals = target.sum(-1, keepdim=True)
    observed = target / totals.clamp_min(1)
    valid = totals.squeeze(-1) > min_total
    predicted_centered = predicted - predicted.mean(-1, keepdim=True)
    observed_centered = observed - observed.mean(-1, keepdim=True)
    denominator = torch.sqrt(
        predicted_centered.square().sum(-1) * observed_centered.square().sum(-1)
    )
    pearson_valid = valid & (denominator > 0)
    pearson = (
        (predicted_centered * observed_centered).sum(-1)
        / denominator.clamp_min(1e-12)
    )
    midpoint = (predicted + observed) / 2
    jsd = 0.5 * (
        (predicted * (predicted.clamp_min(1e-12).log()
                      - midpoint.clamp_min(1e-12).log())).sum(-1)
        + (observed * (observed.clamp_min(1e-12).log()
                       - midpoint.clamp_min(1e-12).log())).sum(-1)
    )
    return np.asarray([
        pearson[pearson_valid].sum().item(), pearson_valid.sum().item(),
        jsd[valid].sum().item(), valid.sum().item(),
    ])


def run_epoch(
    model, loader, criterion, device, mean, std,
    optimizer=None, evaluate=False, **forward_options,
):
    training = optimizer is not None
    model.train(training)
    loss_sum, metric_sum = np.zeros(4), np.zeros(4)
    samples = 0
    observed_totals, predicted_totals = [], []

    with torch.set_grad_enabled(training):
        for x, puffin, target in tqdm(
            loader, desc="train" if training else "eval", unit="batch"
        ):
            x = x.to(device, non_blocking=True)
            puffin = puffin.to(device, dtype=torch.float32, non_blocking=True)
            puffin = (puffin - mean) / std
            target = target.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            profile, count, activity = model(x, puffin, **forward_options)
            losses = criterion(profile, count, activity, target)
            predicted_log_total = criterion.predicted_log_total(count, activity)
            if training:
                losses[0].backward()
                optimizer.step()

            batch_size = len(x)
            loss_sum += np.asarray([loss.item() for loss in losses]) * batch_size
            samples += batch_size
            if evaluate:
                metric_sum += profile_metrics(profile, target)
                observed_totals.append(torch.log1p(target.sum(-1)).cpu().numpy())
                predicted_totals.append(predicted_log_total.detach().cpu().numpy())

    losses = loss_sum / max(samples, 1)
    if not evaluate:
        return losses

    observed_totals = np.concatenate(observed_totals)
    predicted_totals = np.concatenate(predicted_totals)
    correlations = []
    for stage in range(observed_totals.shape[1]):
        observed = observed_totals[:, stage]
        predicted = predicted_totals[:, stage]
        if observed.std() > 0 and predicted.std() > 0:
            correlations.append(np.corrcoef(observed, predicted)[0, 1])
    return losses, {
        "stage_total_log_pearson": float(np.mean(correlations)),
        "profile_pearson": metric_sum[0] / max(metric_sum[1], 1),
        "profile_jsd": metric_sum[2] / max(metric_sum[3], 1),
    }


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def history_state(path):
    """Recover early-stopping metadata from an existing history table."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty training history: {path}")
    best = min(rows, key=lambda row: float(row["val_total"]))
    last_epoch = max(int(row["epoch"]) for row in rows)
    best_epoch = int(best["epoch"])
    return {
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_loss": float(best["val_total"]),
        "bad_epochs": last_epoch - best_epoch,
        "learning_rate": float(rows[-1]["learning_rate"]),
    }


def run_experiment(args, datasets, loaders, device, mean, std):
    """Run joint training with exact checkpoint resume support."""
    train = datasets["train"]
    input_channels, input_size = train.input_shape
    puffin_channels, puffin_size = train.puffin_shape
    stages, output_size = train.target_shape
    if puffin_size != output_size:
        raise ValueError("Puffin-D与profile输出位置没有严格对齐")

    model = BPNetPuffinAttention(
        input_channels=input_channels, puffin_channels=puffin_channels,
        num_stages=stages, input_size=input_size, output_size=output_size,
        channels=args.channels, num_dilated_layers=9,
        attention_heads=args.attention_heads,
        attention_window=args.attention_window, dropout=args.dropout,
    ).to(device)
    criterion = ProfileCountLoss(args.count_weight, args.activity_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3, min_lr=1e-6
    )

    resume_dir = getattr(args, "resume_experiment", None)
    if resume_dir:
        experiment_dir = Path(resume_dir).resolve()
        if not experiment_dir.is_dir():
            raise FileNotFoundError(experiment_dir)
        try:
            name = str(experiment_dir.relative_to(args.output_dir.resolve()))
        except ValueError:
            name = str(experiment_dir)
    else:
        name = f"{args.experiment_name}_{args.sweep_id}"
        experiment_dir = args.output_dir / name
        experiment_dir.mkdir(parents=True, exist_ok=True)

    config_path = experiment_dir / "config.json"
    if resume_dir:
        config = json.loads(config_path.read_text())
        config.setdefault("resume_events", []).append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "requested_data_dir": str(args.data_dir),
        })
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    else:
        config = vars(args).copy()
        config.update({
            "model_output_stage_order": list(train.stages),
            "canonical_stage_order": list(train.stages),
            "canonical_output_permutation": list(range(len(train.stages))),
        })
        config_path.write_text(
            json.dumps(config, default=str, indent=2, ensure_ascii=False)
        )

    checkpoint = experiment_dir / "best_model.pt"
    last_state = experiment_dir / "last_state.pt"
    start_epoch = 1
    best_loss, best_epoch, bad_epochs = float("inf"), 0, 0
    if resume_dir:
        recovered = history_state(experiment_dir / "history.csv")
        if last_state.exists():
            state = torch.load(last_state, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch = int(state["epoch"]) + 1
            best_loss = float(state["best_loss"])
            best_epoch = int(state["best_epoch"])
            bad_epochs = int(state["bad_epochs"])
            resume_mode = "exact last_state.pt"
        else:
            # Older interrupted runs only contain the best model.  Warm-start
            # from it while preserving epoch numbers and early-stop history.
            model.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=True)
            )
            start_epoch = recovered["last_epoch"] + 1
            best_loss = recovered["best_loss"]
            best_epoch = recovered["best_epoch"]
            bad_epochs = recovered["bad_epochs"]
            for group in optimizer.param_groups:
                group["lr"] = recovered["learning_rate"]
            resume_mode = "warm restart from best_model.pt"
        config["resume_events"][-1].update({
            "mode": resume_mode,
            "start_epoch": start_epoch,
            "recovered_best_epoch": best_epoch,
            "recovered_best_val_loss": best_loss,
        })
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
        print(
            f"resume {experiment_dir}: mode={resume_mode}; "
            f"start_epoch={start_epoch}; best_epoch={best_epoch}; "
            f"best_val={best_loss:.6f}",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(
            model, loaders["train"], criterion, device, mean, std,
            optimizer=optimizer,
        )
        val_loss, metrics = run_epoch(
            model, loaders["val"], criterion, device, mean, std, evaluate=True,
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        append_csv(experiment_dir / "history.csv", {
            "epoch": epoch, "learning_rate": learning_rate,
            "train_total": train_loss[0], "train_profile": train_loss[1],
            "train_count": train_loss[2], "train_activity": train_loss[3],
            "val_total": val_loss[0], "val_profile": val_loss[1],
            "val_count": val_loss[2], "val_activity": val_loss[3],
            **{f"val_{key}": value for key, value in metrics.items()},
        })
        print(
            f"epoch {epoch:03d} | train {train_loss[0]:.4f} | "
            f"val {val_loss[0]:.4f} | "
            f"total-r {metrics['stage_total_log_pearson']:.4f} | "
            f"profile-r {metrics['profile_pearson']:.4f} | "
            f"JSD {metrics['profile_jsd']:.4f} | lr {learning_rate:.2e}",
            flush=True,
        )

        if val_loss[0] < best_loss - args.min_delta:
            best_loss, best_epoch, bad_epochs = val_loss[0], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
        scheduler.step(val_loss[0])
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
        }, last_state)
        if args.patience > 0 and bad_epochs >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_loss, metrics = run_epoch(
        model, loaders["test"], criterion, device, mean, std, evaluate=True,
    )
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": name, "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "test_total": test_loss[0], "test_profile": test_loss[1],
        "test_count": test_loss[2], "test_activity_loss": test_loss[3],
        **{f"test_{key}": value for key, value in metrics.items()},
    }
    append_csv(args.output_dir / "experiment_results.csv", result)
    (experiment_dir / "test_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    # A completed experiment only needs its best checkpoint and audit tables.
    # The larger optimizer checkpoint is exclusively an interruption aid.
    last_state.unlink(missing_ok=True)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
