import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pycocotools import mask as mask_utils
from tqdm import tqdm

from instance_segmentation_utils import (
    CATEGORIES,
    ImageRecord,
    build_model,
    build_train_records,
    load_yaml_config,
    maybe_load_checkpoint,
    read_image_rgb,
    read_instance_map,
    resolve_device,
    run_batched_tile_inference,
    split_records,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "instance_maskrcnn.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an instance-level confusion matrix from validation-set predictions."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the YAML config file.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to load. Defaults to inference.checkpoint.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to <training.output_dir>/confusion_matrix.png.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum mask IoU needed to match a prediction with a ground-truth instance.",
    )
    parser.add_argument("--score-threshold", type=float, default=None, help="Override inference.score_threshold.")
    parser.add_argument("--device", type=str, default=None, help="Override inference.device.")
    parser.add_argument("--max-images", type=int, default=None, help="Limit validation images for quick testing.")
    return parser.parse_args()


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.checkpoint is not None:
        config["inference"]["checkpoint"] = str(args.checkpoint)
    if args.score_threshold is not None:
        config["inference"]["score_threshold"] = args.score_threshold
    if args.device is not None:
        config["inference"]["device"] = args.device
    return config


def load_config_for_checkpoint(args: argparse.Namespace) -> Tuple[Dict[str, Any], Path]:
    initial_config = load_yaml_config(args.config)
    checkpoint_path = args.checkpoint or Path(initial_config["inference"]["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    config = checkpoint_config if checkpoint_config is not None else initial_config
    return apply_overrides(config, args), Path(checkpoint_path)


def get_validation_records(config: Dict[str, Any]) -> List[ImageRecord]:
    output_dir = Path(config["training"]["output_dir"])
    records = build_train_records(Path(config["dataset"]["train_dir"]))
    _, val_records = split_records(
        records,
        val_ratio=float(config["dataset"]["val_ratio"]),
        seed=int(config["training"]["seed"]),
        split_path=output_dir / "split.json",
        reuse_existing=True,
    )
    return val_records


def get_ground_truth_instances(record: ImageRecord) -> List[Dict[str, Any]]:
    instances = []
    for class_id, mask_path in sorted(record.mask_paths.items()):
        instance_map = read_instance_map(mask_path)
        for instance_id in np.unique(instance_map):
            if instance_id <= 0:
                continue
            mask = instance_map == int(instance_id)
            if np.any(mask):
                instances.append({"label": int(class_id), "mask": mask})
    return instances


def get_prediction_instances(predictions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    instances = []
    for prediction in predictions:
        segmentation = prediction["segmentation"]
        rle = {
            "size": segmentation["size"],
            "counts": segmentation["counts"].encode("utf-8"),
        }
        mask = mask_utils.decode(rle).astype(bool)
        if np.any(mask):
            instances.append({"label": int(prediction["category_id"]), "mask": mask})
    return instances


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    if intersection == 0:
        return 0.0
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection / union) if union > 0 else 0.0


def update_confusion_matrix(
    matrix: np.ndarray,
    ground_truth: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
    iou_threshold: float,
    background_index: int,
) -> None:
    possible_matches = []
    for gt_index, gt_instance in enumerate(ground_truth):
        for pred_index, pred_instance in enumerate(predictions):
            iou = mask_iou(gt_instance["mask"], pred_instance["mask"])
            if iou >= iou_threshold:
                possible_matches.append((iou, gt_index, pred_index))

    matched_gt = set()
    matched_pred = set()
    for _, gt_index, pred_index in sorted(possible_matches, reverse=True):
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        gt_label = int(ground_truth[gt_index]["label"]) - 1
        pred_label = int(predictions[pred_index]["label"]) - 1
        matrix[gt_label, pred_label] += 1
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)

    for gt_index, gt_instance in enumerate(ground_truth):
        if gt_index not in matched_gt:
            gt_label = int(gt_instance["label"]) - 1
            matrix[gt_label, background_index] += 1

    for pred_index, pred_instance in enumerate(predictions):
        if pred_index not in matched_pred:
            pred_label = int(pred_instance["label"]) - 1
            matrix[background_index, pred_label] += 1


def build_confusion_matrix(
    model: torch.nn.Module,
    records: Sequence[ImageRecord],
    device: torch.device,
    config: Dict[str, Any],
    iou_threshold: float,
    max_images: int | None,
) -> Tuple[np.ndarray, List[str]]:
    labels = [category["name"] for category in CATEGORIES] + ["background"]
    background_index = len(labels) - 1
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)

    model.eval()
    for index, record in enumerate(tqdm(records, desc="Validation", ncols=100)):
        if max_images is not None and index >= max_images:
            break
        image = read_image_rgb(record.image_path)
        predictions = run_batched_tile_inference(model, image, record.image_id, device, config)
        update_confusion_matrix(
            matrix=matrix,
            ground_truth=get_ground_truth_instances(record),
            predictions=get_prediction_instances(predictions),
            iou_threshold=iou_threshold,
            background_index=background_index,
        )

    return matrix, labels


def plot_confusion_matrix(matrix: np.ndarray, labels: Sequence[str], output_path: Path, iou_threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(f"Validation Confusion Matrix (IoU >= {iou_threshold:.2f})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Ground-truth label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            text_color = "white" if value > threshold else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=text_color)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config, checkpoint_path = load_config_for_checkpoint(args)
    device = resolve_device(config["inference"]["device"])

    model = build_model(config).to(device)
    maybe_load_checkpoint(model=model, checkpoint_path=checkpoint_path, device=device)

    records = get_validation_records(config)
    output_path = args.output or Path(config["training"]["output_dir"]) / "confusion_matrix.png"
    matrix, labels = build_confusion_matrix(
        model=model,
        records=records,
        device=device,
        config=config,
        iou_threshold=float(args.iou_threshold),
        max_images=args.max_images,
    )
    plot_confusion_matrix(matrix, labels, output_path, float(args.iou_threshold))
    print(f"Saved confusion matrix to {output_path}")


if __name__ == "__main__":
    main()
