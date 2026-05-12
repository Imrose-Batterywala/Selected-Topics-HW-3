import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
from tqdm import tqdm

from instance_segmentation_utils import (
    build_model,
    build_test_records,
    load_yaml_config,
    maybe_load_checkpoint,
    read_image_rgb,
    resolve_device,
    run_batched_tile_inference,
    write_predictions_json,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "instance_maskrcnn.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run instance segmentation inference and export COCO-style JSON.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the YAML config file.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to load. Defaults to inference.checkpoint.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path. Defaults to inference.output_json.")
    parser.add_argument("--device", type=str, default=None, help="Override inference.device.")
    parser.add_argument("--weights", type=str, default=None, help="Override model.pretrained_weights if needed.")
    parser.add_argument("--score-threshold", type=float, default=None, help="Override inference.score_threshold.")
    parser.add_argument("--mask-threshold", type=float, default=None, help="Override inference.mask_threshold.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference.batch_size.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for debugging.")
    return parser.parse_args()


def apply_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.checkpoint is not None:
        config["inference"]["checkpoint"] = str(args.checkpoint)
    if args.output is not None:
        config["inference"]["output_json"] = str(args.output)
    if args.device is not None:
        config["inference"]["device"] = args.device
    if args.weights is not None:
        config["model"]["pretrained_weights"] = args.weights
    if args.score_threshold is not None:
        config["inference"]["score_threshold"] = args.score_threshold
    if args.mask_threshold is not None:
        config["inference"]["mask_threshold"] = args.mask_threshold
    if args.batch_size is not None:
        config["inference"]["batch_size"] = args.batch_size
    return config


def main() -> None:
    args = parse_args()
    initial_config = load_yaml_config(args.config)
    checkpoint_path = args.checkpoint or Path(initial_config["inference"]["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    config = checkpoint_config if checkpoint_config is not None else initial_config
    config = apply_overrides(config, args)

    device = resolve_device(config["inference"]["device"])
    model = build_model(config).to(device)
    maybe_load_checkpoint(model=model, checkpoint_path=checkpoint_path, device=device)
    model.eval()

    test_records = build_test_records(
        Path(config["dataset"]["test_dir"]),
        Path(config["dataset"]["test_id_file"]),
    )
    if args.max_images is not None:
        test_records = test_records[: args.max_images]

    predictions = []
    for record in tqdm(test_records, desc="Test", ncols=100):
        image = read_image_rgb(record.image_path)
        predictions.extend(run_batched_tile_inference(model, image, record.image_id, device, config))

    output_path = Path(config["inference"]["output_json"])
    write_predictions_json(predictions, output_path)
    print(f"Wrote {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
