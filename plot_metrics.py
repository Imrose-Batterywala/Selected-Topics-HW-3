import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(metrics_path: Path):
    epochs = []
    train_losses = []
    segm_ap50s = []

    with metrics_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            try:
                epochs.append(row["epoch"])
                train_losses.append(row["train_loss"])
                segm_ap50s.append(row["segm_ap50"])
            except KeyError as error:
                missing_key = error.args[0]
                raise KeyError(f"missing '{missing_key}' on line {line_number}") from error

    if not epochs:
        raise ValueError(f"no metrics found in {metrics_path}")

    return epochs, train_losses, segm_ap50s


def plot_metrics(metrics_path: Path, output_path: Path) -> None:
    epochs, train_losses, segm_ap50s = load_metrics(metrics_path)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    axes[0].plot(epochs, train_losses, marker="o", linewidth=2)
    axes[0].set_title("Epoch vs Train Loss")
    axes[0].set_ylabel("Train Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, segm_ap50s, marker="o", linewidth=2, color="tab:green")
    axes[1].set_title("Epoch vs Segm AP50")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Segm AP50")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(metrics_path.as_posix())
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot train_loss and segm_ap50 from a metrics JSONL file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/maskrcnn_instance/metrics.jsonl"),
        help="Path to metrics.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/maskrcnn_instance/metrics_plot.png"),
        help="Path where the graph image should be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_metrics(args.input, args.output)
    print(f"Saved graph to {args.output}")


if __name__ == "__main__":
    main()
