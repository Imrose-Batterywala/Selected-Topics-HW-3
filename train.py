import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from instance_segmentation_utils import (
    TrainingTileDataset,
    append_metrics,
    build_coco_ground_truth,
    build_model,
    build_train_records,
    collate_fn,
    ensure_dir,
    load_yaml_config,
    maybe_load_checkpoint,
    move_targets_to_device,
    resolve_device,
    run_validation,
    save_checkpoint,
    save_yaml_config,
    seed_everything,
    split_records,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "instance_maskrcnn.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a medical image instance segmentation model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the YAML config file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override training.output_dir.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override training.num_workers.")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr.")
    parser.add_argument("--device", type=str, default=None, help="Override training.device.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint to resume from.")
    parser.add_argument("--seed", type=int, default=None, help="Override training.seed.")
    parser.add_argument("--weights", type=str, default=None, help="Override model.pretrained_weights, for example DEFAULT or NONE.")
    parser.add_argument("--train-samples-per-image", type=int, default=None, help="Override dataset.train_samples_per_image.")
    parser.add_argument("--tile-size", type=int, default=None, help="Override dataset.tile_size.")
    parser.add_argument("--tile-overlap", type=int, default=None, help="Override dataset.tile_overlap.")
    parser.add_argument("--score-threshold", type=float, default=None, help="Override inference.score_threshold.")
    parser.add_argument("--max-train-steps", type=int, default=None, help="Optional limit for debugging.")
    parser.add_argument("--max-val-images", type=int, default=None, help="Optional validation image limit for debugging.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    return parser.parse_args()


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.output_dir is not None:
        config["training"]["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["training"]["num_workers"] = args.num_workers
    if args.lr is not None:
        config["training"]["lr"] = args.lr
    if args.device is not None:
        config["training"]["device"] = args.device
        config["inference"]["device"] = args.device
    if args.resume is not None:
        config["training"]["resume"] = str(args.resume)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.weights is not None:
        config["model"]["pretrained_weights"] = args.weights
    if args.train_samples_per_image is not None:
        config["dataset"]["train_samples_per_image"] = args.train_samples_per_image
    if args.tile_size is not None:
        config["dataset"]["tile_size"] = args.tile_size
    if args.tile_overlap is not None:
        config["dataset"]["tile_overlap"] = args.tile_overlap
    if args.score_threshold is not None:
        config["inference"]["score_threshold"] = args.score_threshold
    if args.max_train_steps is not None:
        config["training"]["max_train_steps"] = args.max_train_steps
    if args.max_val_images is not None:
        config["training"]["max_val_images"] = args.max_val_images
    if args.no_amp:
        config["training"]["amp"] = False
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_yaml_config(args.config), args)

    output_dir = Path(config["training"]["output_dir"])
    ensure_dir(output_dir)
    save_yaml_config(config, output_dir / "resolved-config.yaml")

    seed = int(config["training"]["seed"])
    seed_everything(seed)
    device = resolve_device(config["training"]["device"])

    train_records_all = build_train_records(Path(config["dataset"]["train_dir"]))
    split_path = output_dir / "split.json"
    train_records, val_records = split_records(
        train_records_all,
        val_ratio=float(config["dataset"]["val_ratio"]),
        seed=seed,
        split_path=split_path,
        reuse_existing=True,
    )

    train_dataset = TrainingTileDataset(
        train_records,
        tile_size=int(config["dataset"]["tile_size"]),
        samples_per_image=int(config["dataset"]["train_samples_per_image"]),
        hflip_prob=float(config["dataset"]["hflip_prob"]),
        vflip_prob=float(config["dataset"]["vflip_prob"]),
        seed=seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )

    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        momentum=float(config["training"]["momentum"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config["training"]["lr_step_size"]),
        gamma=float(config["training"]["lr_gamma"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(config["training"]["amp"]) and device.type == "cuda")

    resume_path = config["training"]["resume"] or None
    checkpoint_info = maybe_load_checkpoint(
        model=model,
        checkpoint_path=None if resume_path is None else Path(resume_path),
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    start_epoch = int(checkpoint_info["start_epoch"])
    best_ap50 = float(checkpoint_info["best_ap50"])

    val_coco_gt = build_coco_ground_truth(val_records)
    metrics_path = output_dir / "metrics.jsonl"
    max_train_steps: Optional[int] = config["training"]["max_train_steps"]
    max_val_images: Optional[int] = config["training"]["max_val_images"]

    print(f"Training images: {len(train_records)}")
    print(f"Validation images: {len(val_records)}")
    print(f"Output directory: {output_dir}")
    print(f"Device: {device}")

    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        optimizer_steps_this_epoch = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['training']['epochs']}", ncols=100)
        use_amp = bool(config["training"]["amp"]) and device.type == "cuda"

        for step, (images, targets) in enumerate(progress, start=1):
            images = [image.to(device) for image in images]
            targets = move_targets_to_device(targets, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss_dict = model(images, targets)
                total_loss = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss encountered: {total_loss.item():.6f}")

            if use_amp:
                scale_before = scaler.get_scale()
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    optimizer_steps_this_epoch += 1
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["grad_clip_norm"]))
                optimizer.step()
                optimizer_steps_this_epoch += 1

            running_loss += float(total_loss.item())
            avg_loss = running_loss / step
            progress.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

            if max_train_steps is not None and step >= max_train_steps:
                break

        if optimizer_steps_this_epoch > 0:
            scheduler.step()

        metrics, _ = run_validation(
            model=model,
            records=val_records,
            device=resolve_device(config["inference"]["device"]),
            config=config,
            coco_gt=val_coco_gt,
            max_images=max_val_images,
        )

        epoch_time = time.time() - epoch_start
        row = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(step, 1),
            "segm_ap": metrics["segm_ap"],
            "segm_ap50": metrics["segm_ap50"],
            "segm_ar_maxdets": metrics["segm_ar_maxdets"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": epoch_time,
        }
        append_metrics(metrics_path, row)
        print(
            f"Epoch {epoch + 1}: loss={row['train_loss']:.4f} "
            f"segm_AP={row['segm_ap']:.4f} segm_AP50={row['segm_ap50']:.4f} "
            f"segm_AR@maxDets={row['segm_ar_maxdets']:.4f} time={epoch_time:.1f}s"
        )

        save_checkpoint(
            checkpoint_path=output_dir / "last_model.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_ap50=max(best_ap50, metrics["segm_ap50"]),
            config=config,
        )
        if metrics["segm_ap50"] >= best_ap50:
            best_ap50 = metrics["segm_ap50"]
            save_checkpoint(
                checkpoint_path=output_dir / "best_model.pth",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_ap50=best_ap50,
                config=config,
            )
            print(f"Saved new best model with segm_AP50={best_ap50:.4f}")


if __name__ == "__main__":
    main()
