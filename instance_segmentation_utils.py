import json
import math
import os
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np
import torch
import yaml
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import batched_nms

try:
    import tifffile
except ImportError:  # pragma: no cover - optional dependency
    tifffile = None

try:
    import imagecodecs  # noqa: F401
except ImportError:  # pragma: no cover - optional dependency
    imagecodecs = None

try:
    cv2.setLogLevel(0)
except AttributeError:  # pragma: no cover - OpenCV API differs across builds
    pass


CATEGORIES = [
    {"id": 1, "name": "class1"},
    {"id": 2, "name": "class2"},
    {"id": 3, "name": "class3"},
    {"id": 4, "name": "class4"},
]


@dataclass(frozen=True)
class ImageRecord:
    image_id: int
    file_name: str
    image_path: Path
    mask_paths: Dict[int, Path]
    height: int
    width: int
    case_name: str


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml_config(config: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def read_image_rgb(image_path: Path) -> np.ndarray:
    image = None
    if tifffile is not None and imagecodecs is not None:
        image = tifffile.imread(str(image_path))
    if image is None:
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    elif image.shape[2] == 4 and image.dtype != np.uint8:
        image = image[..., :3]
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def read_instance_map(mask_path: Path) -> np.ndarray:
    if tifffile is not None:
        instance_map = tifffile.imread(str(mask_path))
    else:
        instance_map = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if instance_map is None:
        raise FileNotFoundError(f"Unable to read mask: {mask_path}")
    if instance_map.ndim != 2:
        raise ValueError(f"Expected single-channel instance mask, got shape {instance_map.shape} for {mask_path}")
    return np.rint(instance_map).astype(np.int32)


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    return tensor / 255.0


def build_train_records(train_dir: Path) -> List[ImageRecord]:
    records: List[ImageRecord] = []
    for image_id, case_dir in enumerate(sorted(path for path in train_dir.iterdir() if path.is_dir()), start=1):
        image_path = case_dir / "image.tif"
        image = read_image_rgb(image_path)
        height, width = image.shape[:2]
        mask_paths = {
            class_id: case_dir / f"class{class_id}.tif"
            for class_id in range(1, 5)
            if (case_dir / f"class{class_id}.tif").exists()
        }
        records.append(
            ImageRecord(
                image_id=image_id,
                file_name=f"{case_dir.name}/image.tif",
                image_path=image_path,
                mask_paths=mask_paths,
                height=height,
                width=width,
                case_name=case_dir.name,
            )
        )
    return records


def build_test_records(test_dir: Path, mapping_path: Path) -> List[ImageRecord]:
    with mapping_path.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    mapping_by_name = {entry["file_name"]: entry for entry in mapping}
    records: List[ImageRecord] = []
    for file_name in sorted(mapping_by_name, key=lambda name: mapping_by_name[name]["id"]):
        entry = mapping_by_name[file_name]
        image_path = test_dir / file_name
        records.append(
            ImageRecord(
                image_id=int(entry["id"]),
                file_name=file_name,
                image_path=image_path,
                mask_paths={},
                height=int(entry["height"]),
                width=int(entry["width"]),
                case_name=Path(file_name).stem,
            )
        )
    return records


def split_records(
    records: Sequence[ImageRecord],
    val_ratio: float,
    seed: int,
    split_path: Optional[Path] = None,
    reuse_existing: bool = True,
) -> Tuple[List[ImageRecord], List[ImageRecord]]:
    records_by_case = {record.case_name: record for record in records}
    if split_path is not None and split_path.exists() and reuse_existing:
        with split_path.open("r", encoding="utf-8") as handle:
            split_data = json.load(handle)
        train_records = [records_by_case[case_name] for case_name in split_data["train_cases"]]
        val_records = [records_by_case[case_name] for case_name in split_data["val_cases"]]
        return train_records, val_records

    case_names = sorted(records_by_case)
    rng = random.Random(seed)
    rng.shuffle(case_names)
    val_count = max(1, int(round(len(case_names) * val_ratio)))
    val_case_names = sorted(case_names[:val_count])
    train_case_names = sorted(case_names[val_count:])

    train_records = [records_by_case[case_name] for case_name in train_case_names]
    val_records = [records_by_case[case_name] for case_name in val_case_names]

    if split_path is not None:
        ensure_dir(split_path.parent)
        with split_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "seed": seed,
                    "val_ratio": val_ratio,
                    "train_cases": train_case_names,
                    "val_cases": val_case_names,
                },
                handle,
                indent=2,
            )

    return train_records, val_records


def crop_and_pad_array(array: np.ndarray, top: int, left: int, tile_size: int, pad_value: int = 0) -> np.ndarray:
    bottom = min(top + tile_size, array.shape[0])
    right = min(left + tile_size, array.shape[1])
    crop = array[top:bottom, left:right]
    if array.ndim == 3:
        output = np.full((tile_size, tile_size, array.shape[2]), pad_value, dtype=array.dtype)
        output[: crop.shape[0], : crop.shape[1], :] = crop
    else:
        output = np.full((tile_size, tile_size), pad_value, dtype=array.dtype)
        output[: crop.shape[0], : crop.shape[1]] = crop
    return output


def random_tile_origin(height: int, width: int, tile_size: int, rng: random.Random) -> Tuple[int, int]:
    max_top = max(height - tile_size, 0)
    max_left = max(width - tile_size, 0)
    top = rng.randint(0, max_top) if max_top > 0 else 0
    left = rng.randint(0, max_left) if max_left > 0 else 0
    return top, left


def sample_tile_origin(
    mask_maps: Dict[int, np.ndarray],
    height: int,
    width: int,
    tile_size: int,
    rng: random.Random,
    max_attempts: int = 10,
) -> Tuple[int, int]:
    if height <= tile_size and width <= tile_size:
        return 0, 0
    for _ in range(max_attempts):
        top, left = random_tile_origin(height, width, tile_size, rng)
        bottom = min(top + tile_size, height)
        right = min(left + tile_size, width)
        if any(np.any(mask_map[top:bottom, left:right] > 0) for mask_map in mask_maps.values()):
            return top, left
    return random_tile_origin(height, width, tile_size, rng)


def horizontal_flip(image: np.ndarray, mask_maps: Dict[int, np.ndarray]) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    image = np.ascontiguousarray(image[:, ::-1, :])
    mask_maps = {class_id: np.ascontiguousarray(mask_map[:, ::-1]) for class_id, mask_map in mask_maps.items()}
    return image, mask_maps


def vertical_flip(image: np.ndarray, mask_maps: Dict[int, np.ndarray]) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    image = np.ascontiguousarray(image[::-1, :, :])
    mask_maps = {class_id: np.ascontiguousarray(mask_map[::-1, :]) for class_id, mask_map in mask_maps.items()}
    return image, mask_maps


def build_target_from_instance_maps(mask_maps: Dict[int, np.ndarray], image_id: int) -> Dict[str, torch.Tensor]:
    boxes: List[List[float]] = []
    labels: List[int] = []
    masks: List[np.ndarray] = []
    areas: List[float] = []
    height, width = next(iter(mask_maps.values())).shape if mask_maps else (0, 0)

    for class_id, instance_map in sorted(mask_maps.items()):
        instance_ids = np.unique(instance_map)
        for instance_id in instance_ids:
            if instance_id <= 0:
                continue
            binary_mask = instance_map == int(instance_id)
            if not np.any(binary_mask):
                continue
            ys, xs = np.where(binary_mask)
            x0 = float(xs.min())
            y0 = float(ys.min())
            x1 = float(xs.max() + 1)
            y1 = float(ys.max() + 1)
            boxes.append([x0, y0, x1, y1])
            labels.append(class_id)
            areas.append(float(binary_mask.sum()))
            masks.append(binary_mask.astype(np.uint8))

    if boxes:
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        masks_tensor = torch.from_numpy(np.stack(masks, axis=0))
        areas_tensor = torch.tensor(areas, dtype=torch.float32)
    else:
        boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
        labels_tensor = torch.zeros((0,), dtype=torch.int64)
        masks_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
        areas_tensor = torch.zeros((0,), dtype=torch.float32)

    return {
        "boxes": boxes_tensor,
        "labels": labels_tensor,
        "masks": masks_tensor,
        "image_id": torch.tensor([image_id], dtype=torch.int64),
        "area": areas_tensor,
        "iscrowd": torch.zeros((labels_tensor.shape[0],), dtype=torch.int64),
    }


class TrainingTileDataset(Dataset):
    def __init__(
        self,
        records: Sequence[ImageRecord],
        tile_size: int,
        samples_per_image: int,
        hflip_prob: float,
        vflip_prob: float,
        seed: int,
    ) -> None:
        self.records = list(records)
        self.tile_size = tile_size
        self.samples_per_image = samples_per_image
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records) * self.samples_per_image

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        record = self.records[index % len(self.records)]
        image = read_image_rgb(record.image_path)
        mask_maps = {class_id: read_instance_map(mask_path) for class_id, mask_path in record.mask_paths.items()}
        rng = random.Random(self.seed + index + random.randint(0, 1_000_000))
        top, left = sample_tile_origin(mask_maps, record.height, record.width, self.tile_size, rng)

        image_tile = crop_and_pad_array(image, top, left, self.tile_size, pad_value=0)
        tile_mask_maps = {
            class_id: crop_and_pad_array(mask_map, top, left, self.tile_size, pad_value=0)
            for class_id, mask_map in mask_maps.items()
        }

        if rng.random() < self.hflip_prob:
            image_tile, tile_mask_maps = horizontal_flip(image_tile, tile_mask_maps)
        if rng.random() < self.vflip_prob:
            image_tile, tile_mask_maps = vertical_flip(image_tile, tile_mask_maps)

        target = build_target_from_instance_maps(tile_mask_maps, image_id=record.image_id)
        return image_to_tensor(image_tile), target


def collate_fn(batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def move_targets_to_device(targets: Sequence[Dict[str, torch.Tensor]], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    moved_targets: List[Dict[str, torch.Tensor]] = []
    for target in targets:
        moved_targets.append({key: value.to(device) for key, value in target.items()})
    return moved_targets


def build_model(config: Dict[str, Any]) -> torch.nn.Module:
    model_cfg = config["model"]
    dataset_cfg = config["dataset"]
    weights_name = str(model_cfg["pretrained_weights"]).upper()
    weights = None if weights_name == "NONE" else getattr(MaskRCNN_ResNet50_FPN_Weights, weights_name)
    anchor_sizes = tuple((int(size),) for size in model_cfg["anchor_sizes"])
    aspect_ratio_values = tuple(float(ratio) for ratio in model_cfg["aspect_ratios"])
    aspect_ratios = tuple(aspect_ratio_values for _ in anchor_sizes)
    anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)

    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        rpn_anchor_generator=anchor_generator,
        min_size=dataset_cfg["tile_size"],
        max_size=dataset_cfg["tile_size"],
        box_detections_per_img=model_cfg["box_detections_per_img"],
        rpn_pre_nms_top_n_train=model_cfg["rpn_pre_nms_top_n_train"],
        rpn_post_nms_top_n_train=model_cfg["rpn_post_nms_top_n_train"],
        rpn_pre_nms_top_n_test=model_cfg["rpn_pre_nms_top_n_test"],
        rpn_post_nms_top_n_test=model_cfg["rpn_post_nms_top_n_test"],
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, dataset_cfg["num_classes"] + 1)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        dataset_cfg["num_classes"] + 1,
    )
    return model


def maybe_load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Optional[Path],
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, Any]:
    if checkpoint_path is None:
        return {"start_epoch": 0, "best_ap50": 0.0, "config": None}
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)

    if optimizer is not None and isinstance(checkpoint, dict) and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and isinstance(checkpoint, dict) and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and isinstance(checkpoint, dict) and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    start_epoch = 0
    best_ap50 = 0.0
    saved_config = None
    if isinstance(checkpoint, dict):
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_ap50 = float(checkpoint.get("best_ap50", 0.0))
        saved_config = checkpoint.get("config")
    return {"start_epoch": start_epoch, "best_ap50": best_ap50, "config": saved_config}


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_ap50: float,
    config: Dict[str, Any],
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "epoch": epoch,
        "best_ap50": best_ap50,
        "config": config,
    }
    torch.save(state, checkpoint_path)


def encode_binary_mask(mask: np.ndarray) -> Dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": rle["counts"].decode("utf-8")}


def sliding_positions(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = max(tile_size - overlap, 1)
    positions = list(range(0, length - tile_size + 1, stride))
    final_position = length - tile_size
    if positions[-1] != final_position:
        positions.append(final_position)
    return positions


def generate_tiles(height: int, width: int, tile_size: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    positions_y = sliding_positions(height, tile_size, overlap)
    positions_x = sliding_positions(width, tile_size, overlap)
    return [
        (top, left, min(top + tile_size, height), min(left + tile_size, width))
        for top in positions_y
        for left in positions_x
    ]


def should_keep_candidate(
    global_box: Sequence[float],
    tile_bounds: Tuple[int, int, int, int],
    image_height: int,
    image_width: int,
    overlap: int,
) -> bool:
    top, left, bottom, right = tile_bounds
    center_x = (global_box[0] + global_box[2]) * 0.5
    center_y = (global_box[1] + global_box[3]) * 0.5
    valid_left = 0 if left == 0 else left + overlap * 0.5
    valid_top = 0 if top == 0 else top + overlap * 0.5
    valid_right = float(image_width) if right == image_width else right - overlap * 0.5
    valid_bottom = float(image_height) if bottom == image_height else bottom - overlap * 0.5
    return valid_left <= center_x < valid_right and valid_top <= center_y < valid_bottom


def run_batched_tile_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    image_id: int,
    device: torch.device,
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    inference_cfg = config["inference"]
    dataset_cfg = config["dataset"]
    tile_size = int(dataset_cfg["tile_size"])
    overlap = int(dataset_cfg["tile_overlap"])
    batch_size = int(inference_cfg["batch_size"])
    score_threshold = float(inference_cfg["score_threshold"])
    mask_threshold = float(inference_cfg["mask_threshold"])
    nms_iou_threshold = float(inference_cfg["nms_iou_threshold"])
    max_detections = int(inference_cfg["max_detections_per_image"])

    image_height, image_width = image.shape[:2]
    tiles = generate_tiles(image_height, image_width, tile_size, overlap)
    tile_tensors: List[torch.Tensor] = []
    tile_meta: List[Tuple[int, int, int, int]] = []
    candidates: List[Dict[str, Any]] = []

    def flush_batch() -> None:
        if not tile_tensors:
            return
        with torch.inference_mode():
            outputs = model([tile.to(device) for tile in tile_tensors])
        for output, bounds in zip(outputs, tile_meta):
            top, left, bottom, right = bounds
            tile_height = bottom - top
            tile_width = right - left
            masks = output["masks"].detach().cpu().numpy()
            scores = output["scores"].detach().cpu().numpy()
            labels = output["labels"].detach().cpu().numpy()
            for mask, score, label in zip(masks, scores, labels):
                if float(score) < score_threshold:
                    continue
                binary_mask = mask[0, :tile_height, :tile_width] >= mask_threshold
                if not np.any(binary_mask):
                    continue
                ys, xs = np.where(binary_mask)
                local_x0 = int(xs.min())
                local_y0 = int(ys.min())
                local_x1 = int(xs.max() + 1)
                local_y1 = int(ys.max() + 1)
                global_box = [
                    float(local_x0 + left),
                    float(local_y0 + top),
                    float(local_x1 + left),
                    float(local_y1 + top),
                ]
                if not should_keep_candidate(global_box, bounds, image_height, image_width, overlap):
                    continue
                candidates.append(
                    {
                        "box": global_box,
                        "score": float(score),
                        "label": int(label),
                        "mask": binary_mask[local_y0:local_y1, local_x0:local_x1].astype(np.uint8),
                        "x0": local_x0 + left,
                        "y0": local_y0 + top,
                        "x1": local_x1 + left,
                        "y1": local_y1 + top,
                    }
                )
        tile_tensors.clear()
        tile_meta.clear()

    for top, left, bottom, right in tiles:
        tile = crop_and_pad_array(image, top, left, tile_size, pad_value=0)
        tile_tensors.append(image_to_tensor(tile))
        tile_meta.append((top, left, bottom, right))
        if len(tile_tensors) >= batch_size:
            flush_batch()
    flush_batch()

    if not candidates:
        return []

    boxes = torch.tensor([candidate["box"] for candidate in candidates], dtype=torch.float32)
    scores = torch.tensor([candidate["score"] for candidate in candidates], dtype=torch.float32)
    labels = torch.tensor([candidate["label"] for candidate in candidates], dtype=torch.int64)
    keep_indices = batched_nms(boxes, scores, labels, nms_iou_threshold)[:max_detections].tolist()

    results: List[Dict[str, Any]] = []
    for index in keep_indices:
        candidate = candidates[index]
        full_mask = np.zeros((image_height, image_width), dtype=np.uint8)
        full_mask[candidate["y0"] : candidate["y1"], candidate["x0"] : candidate["x1"]] = candidate["mask"]
        if not np.any(full_mask):
            continue
        segmentation = encode_binary_mask(full_mask)
        bbox = mask_utils.toBbox(
            {
                "size": segmentation["size"],
                "counts": segmentation["counts"].encode("utf-8"),
            }
        ).tolist()
        results.append(
            {
                "image_id": int(image_id),
                "bbox": [float(value) for value in bbox],
                "score": float(candidate["score"]),
                "category_id": int(candidate["label"]),
                "segmentation": segmentation,
            }
        )
    return results


def build_coco_ground_truth(records: Sequence[ImageRecord]) -> COCO:
    dataset = {"images": [], "annotations": [], "categories": deepcopy(CATEGORIES)}
    annotation_id = 1
    for record in records:
        dataset["images"].append(
            {
                "id": int(record.image_id),
                "file_name": record.file_name,
                "height": int(record.height),
                "width": int(record.width),
            }
        )
        for class_id, mask_path in sorted(record.mask_paths.items()):
            instance_map = read_instance_map(mask_path)
            for instance_id in np.unique(instance_map):
                if instance_id <= 0:
                    continue
                binary_mask = (instance_map == int(instance_id)).astype(np.uint8)
                if not np.any(binary_mask):
                    continue
                rle = encode_binary_mask(binary_mask)
                coco_rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
                area = float(mask_utils.area(coco_rle))
                bbox = mask_utils.toBbox(coco_rle).tolist()
                dataset["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": int(record.image_id),
                        "category_id": int(class_id),
                        "bbox": [float(value) for value in bbox],
                        "area": area,
                        "iscrowd": 0,
                        "segmentation": rle,
                    }
                )
                annotation_id += 1
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


def evaluate_predictions(
    coco_gt: COCO,
    predictions: Sequence[Dict[str, Any]],
    max_detections_per_image: int,
) -> Dict[str, float]:
    if not predictions:
        return {"segm_ap": 0.0, "segm_ap50": 0.0, "segm_ar_maxdets": 0.0}
    coco_dt = coco_gt.loadRes(list(predictions))
    coco_eval = COCOeval(coco_gt, coco_dt, "segm")
    coco_eval.params.maxDets = [1, 10, int(max_detections_per_image)]
    coco_eval.evaluate()
    coco_eval.accumulate()
    max_det_index = coco_eval.params.maxDets.index(int(max_detections_per_image))
    area_index = coco_eval.params.areaRngLbl.index("all")

    precision = coco_eval.eval["precision"]
    precision_all = precision[:, :, :, area_index, max_det_index]
    precision_valid = precision_all[precision_all > -1]

    iou50_index = int(np.where(np.isclose(coco_eval.params.iouThrs, 0.5))[0][0])
    precision_50 = precision[iou50_index, :, :, area_index, max_det_index]
    precision_50_valid = precision_50[precision_50 > -1]

    recall = coco_eval.eval["recall"]
    recall_all = recall[:, :, area_index, max_det_index]
    recall_valid = recall_all[recall_all > -1]

    return {
        "segm_ap": float(precision_valid.mean()) if precision_valid.size > 0 else 0.0,
        "segm_ap50": float(precision_50_valid.mean()) if precision_50_valid.size > 0 else 0.0,
        "segm_ar_maxdets": float(recall_valid.mean()) if recall_valid.size > 0 else 0.0,
    }


def run_validation(
    model: torch.nn.Module,
    records: Sequence[ImageRecord],
    device: torch.device,
    config: Dict[str, Any],
    coco_gt: COCO,
    max_images: Optional[int] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    model.eval()
    predictions: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        if max_images is not None and index >= max_images:
            break
        image = read_image_rgb(record.image_path)
        predictions.extend(run_batched_tile_inference(model, image, record.image_id, device, config))
    metrics = evaluate_predictions(coco_gt, predictions, int(config["inference"]["max_detections_per_image"]))
    return metrics, predictions


def write_predictions_json(predictions: Sequence[Dict[str, Any]], output_path: Path) -> None:
    serializable: List[Dict[str, Any]] = []
    for prediction in predictions:
        serializable.append(
            {
                "image_id": int(prediction["image_id"]),
                "bbox": [float(value) for value in prediction["bbox"]],
                "score": float(prediction["score"]),
                "category_id": int(prediction["category_id"]),
                "segmentation": {
                    "size": [int(prediction["segmentation"]["size"][0]), int(prediction["segmentation"]["size"][1])],
                    "counts": str(prediction["segmentation"]["counts"]),
                },
            }
        )
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle)


def append_metrics(metrics_path: Path, row: Dict[str, Any]) -> None:
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
