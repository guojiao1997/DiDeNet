"""Plot DiDeNet and baseline forecasting results from pred.npy/true.npy files.

Examples:
    python make_figure/plot_didenet_baselines.py --dataset ETTm1 --pred-len 96
    python make_figure/plot_didenet_baselines.py --dataset weather --pred-len 96 \
        --model PatchTST=results/weather_192_96_PatchTST_...
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["ETTm1", "weather"])
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        help="Additional result directory containing pred.npy and true.npy.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("make_figure/generated")
    )
    return parser.parse_args()


def model_label(directory: Path) -> str:
    name = directory.name
    if "MPCformer" in name or "DiDeNet" in name:
        return "DiDeNet"
    match = re.search(r"^[^_]+_\d+_\d+_(.+?)(?:_ftM|$)", name)
    return match.group(1) if match else name


def find_results(root: Path, dataset: str, pred_len: int):
    pattern = f"{dataset}_*_{pred_len}_*/pred.npy"
    found: dict[str, dict[int, Path]] = {}
    for prediction in sorted(root.glob(pattern)):
        truth = prediction.with_name("true.npy")
        if truth.exists():
            match = re.match(rf"^{re.escape(dataset)}_(\d+)_{pred_len}_", prediction.parent.name)
            if match:
                found.setdefault(model_label(prediction.parent), {})[int(match.group(1))] = prediction.parent
    return found


def parse_extra_models(values: list[str], pred_len: int) -> dict[str, dict[int, Path]]:
    models = {}
    for value in values:
        label, separator, directory = value.partition("=")
        if not separator or not label or not directory:
            raise ValueError(f"Invalid --model value: {value!r}; expected LABEL=DIR")
        path = Path(directory)
        match = re.search(rf"_(\d+)_{pred_len}_", path.name)
        if not match:
            raise ValueError(f"Cannot infer lookback window from {path}")
        models.setdefault(label, {})[int(match.group(1))] = path
    return models


def metrics(prediction: Path) -> tuple[float, float]:
    pred = np.load(prediction / "pred.npy")
    true = np.load(prediction / "true.npy")
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch in {prediction}: {pred.shape} vs {true.shape}")
    error = pred.astype(np.float64) - true.astype(np.float64)
    return float(np.mean(error**2)), float(np.mean(np.abs(error)))


def plot_dataset(
    dataset: str,
    result_dirs: dict[str, dict[int, Path]],
    pred_len: int,
    output_dir: Path,
) -> None:
    if not result_dirs:
        raise FileNotFoundError(f"No results found for {dataset}")

    windows = sorted({window for entries in result_dirs.values() for window in entries})
    scores = {name: {} for name in result_dirs}
    for name, entries in result_dirs.items():
        for window, directory in entries.items():
            try:
                scores[name][window] = metrics(directory)
            except FileNotFoundError as error:
                raise FileNotFoundError(f"Missing pred.npy/true.npy for {name}: {directory}") from error

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True)
    palette = plt.get_cmap("tab10")
    for index, (name, values) in enumerate(scores.items()):
        x = sorted(values)
        axes[0].plot(x, [values[window][0] for window in x], marker="o", linewidth=2,
                     color="#d95f02" if name == "DiDeNet" else palette(index), label=name)
        axes[1].plot(x, [values[window][1] for window in x], marker="o", linewidth=2,
                     color="#d95f02" if name == "DiDeNet" else palette(index), label=name)
    for axis, title in zip(axes, ("MSE", "MAE")):
        axis.set_title(title)
        axis.set_xlabel("Lookback Window")
        axis.set_ylabel(title)
        axis.set_xticks(windows)
        axis.grid(alpha=0.3)
        axis.legend(frameon=False)
    fig.suptitle(f"{dataset}-{pred_len}: DiDeNet and baseline comparison")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{dataset}_didenet_baselines_lines_h{pred_len}.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {output}")


if __name__ == "__main__":
    args = parse_args()
    extras = parse_extra_models(args.model, args.pred_len)
    for dataset in args.dataset:
        discovered = find_results(args.result_root, dataset, args.pred_len)
        discovered.update(extras)
        if len(discovered) < 2:
            print(f"warning: only {len(discovered)} model result found for {dataset}")
        plot_dataset(dataset, discovered, args.pred_len, args.output_dir)