#!/usr/bin/env python3

import argparse
import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT_DIR = ROOT / "docs" / "aircraft_affine_v2_2026_09_19_assets"
LEGACY_OUTPUT_DIR = (ROOT / "docs" / "geopt_2026_7_15_assets").resolve()
SEED = 20260919
CASE_INDEX = 100
EPSILON = 1e-12

CURVE_FILES = {
    "finetune_train": ROOT / "training_logs" / "aircraft_affine_v2_full200_ft_seed20260919_train_loss.npy",
    "finetune_test": ROOT / "training_logs" / "aircraft_affine_v2_full200_ft_seed20260919_test_loss.npy",
    "scratch_train": ROOT / "training_logs" / "aircraft_affine_v2_full200_scratch_seed20260919_train_loss.npy",
    "scratch_test": ROOT / "training_logs" / "aircraft_affine_v2_full200_scratch_seed20260919_test_loss.npy",
}
CHECKPOINTS = {
    "finetune": ROOT / "checkpoints" / "aircraft_affine_v2_full200_ft_seed20260919.pt",
    "scratch": ROOT / "checkpoints" / "aircraft_affine_v2_full200_scratch_seed20260919.pt",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot AirCraft affine-v2 finetune vs scratch results")
    parser.add_argument("--gpu", default="0", help="physical GPU index")
    parser.add_argument("--mode", choices=("all", "curves", "pointcloud"), default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def output_paths(output_dir):
    return {
        "curves_png": output_dir / "training_curves_ft_vs_scratch_seed20260919.png",
        "curves_pdf": output_dir / "training_curves_ft_vs_scratch_seed20260919.pdf",
        "pointcloud_png": output_dir / "pointcloud_mse_x100_ft_vs_scratch_seed20260919.png",
        "pointcloud_pdf": output_dir / "pointcloud_mse_x100_ft_vs_scratch_seed20260919.pdf",
    }


def prepare_outputs(args, paths):
    output_dir = args.output_dir.resolve()
    if output_dir == LEGACY_OUTPUT_DIR or output_dir.is_relative_to(LEGACY_OUTPUT_DIR):
        raise ValueError(f"Refusing to write inside legacy assets directory {LEGACY_OUTPUT_DIR}")

    selected = []
    if args.mode in ("all", "curves"):
        selected.extend((paths["curves_png"], paths["curves_pdf"]))
    if args.mode in ("all", "pointcloud"):
        selected.extend((paths["pointcloud_png"], paths["pointcloud_pdf"]))

    existing = [path for path in selected if path.exists()]
    if existing and not args.overwrite:
        names = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output files already exist; pass --overwrite to replace them:\n{names}")
    output_dir.mkdir(parents=True, exist_ok=True)


def load_curve(path):
    values = np.load(path)
    if values.shape != (200,):
        raise ValueError(f"Expected 200 epochs in {path}, got {values.shape}")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"Curve must contain only finite numeric values: {path}")
    return values


def plot_training_curves(paths):
    curves = {name: load_curve(path) for name, path in CURVE_FILES.items()}
    epochs = np.arange(200)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    fig.suptitle("GeoPT Pretrained vs From-Scratch Training Curves", fontsize=15)

    panels = (
        (axes[0], "AirCraft train curve", curves["finetune_train"], curves["scratch_train"]),
        (axes[1], "AirCraft test curve", curves["finetune_test"], curves["scratch_test"]),
    )
    for ax, title, finetune, scratch in panels:
        ax.plot(epochs, finetune, color="#1f77b4", linewidth=1.8, label="GeoPT pretrained")
        ax.plot(epochs, scratch, color="#d62728", linewidth=1.8, label="w/o GeoPT pretrain")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("relative L2 loss")
        ax.grid(True, alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(paths["curves_png"], dpi=220, bbox_inches="tight")
    fig.savefig(paths["curves_pdf"], bbox_inches="tight")
    plt.close(fig)

    for name, values in curves.items():
        best_epoch = int(np.argmin(values))
        print(f"[Curve] {name}: final={values[-1]:.10f}, best={values[best_epoch]:.10f} @ epoch {best_epoch}")


def model_args():
    return SimpleNamespace(
        model="Transolver",
        geotype="unstructured",
        space_dim=3,
        fun_dim=11,
        out_dim=6,
        n_hidden=256,
        n_heads=8,
        n_layers=8,
        mlp_ratio=2,
        slice_num=32,
        act="gelu",
        dropout=0.0,
        checkpoint=0,
        shapelist=[30000],
    )


def build_normalizer():
    from data_provider.data_loader import AirCraft

    args = SimpleNamespace(
        data_path=str(ROOT / "aircraft_npys_affine_v2"),
        batch_size=1,
        ntrain=100,
        ntest=50,
        normalize=True,
        norm_type="UnitTransformer",
        seed=SEED,
        data_seed=0,
    )
    dataset = AirCraft(args)
    train_loader, test_loader, _ = dataset.get_loader(full_mesh=False)
    normalizer = dataset.y_normalizer
    del train_loader, test_loader, dataset
    gc.collect()
    return normalizer


def run_inference(checkpoint_path, x, cond, normalizer, device):
    import torch
    from exp.dynamics_config import get_direction
    from models.model_factory import get_model

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = get_model(model_args()).to(device)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    del state

    with torch.inference_mode():
        direction = get_direction("craft")
        prompt = direction(x, cond)
        features = torch.cat((x, prompt), dim=-1)
        prediction = model(x[:, :, :3], features)
        prediction = normalizer.decode(prediction)
        prediction = prediction.squeeze(0).cpu().numpy()

    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    del model, prompt, features
    gc.collect()
    torch.cuda.empty_cache()
    return prediction, peak_gib


def pointwise_log_mse(prediction, target):
    residual = prediction.astype(np.float64) - target.astype(np.float64)
    point_mse = np.mean(np.square(residual), axis=-1)
    log_mse = np.log10(point_mse + EPSILON)
    if point_mse.shape != (target.shape[0],) or not np.isfinite(log_mse).all():
        raise ValueError("Point-wise MSE contains invalid values")
    global_mse = float(np.mean(np.square(residual)))
    if not np.isclose(point_mse.mean(), global_mse, rtol=1e-12, atol=1e-15):
        raise AssertionError("Point-wise and global MSE reductions disagree")
    return point_mse, log_mse, global_mse


def configure_pointcloud_axis(ax, xyz):
    plot_x = xyz[:, 0]
    plot_y = xyz[:, 2]
    plot_z = xyz[:, 1]
    ax.set_xlim(float(plot_x.min()), float(plot_x.max()))
    ax.set_ylim(float(plot_y.min()), float(plot_y.max()))
    ax.set_zlim(float(plot_z.min()), float(plot_z.max()))
    spans = np.maximum(np.ptp(np.column_stack((plot_x, plot_y, plot_z)), axis=0), 1e-6)
    ax.set_box_aspect(spans)
    ax.set_proj_type("ortho")
    ax.view_init(elev=90, azim=-90, roll=0)
    ax.set_axis_off()


def plot_pointcloud_mse(paths, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-mesh Transolver inference")
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    normalizer = build_normalizer()
    data_dir = ROOT / "aircraft_npys_affine_v2"
    xyz_features = np.load(data_dir / f"x_{CASE_INDEX}.npy")
    target = np.load(data_dir / f"y_{CASE_INDEX}.npy")
    condition = np.load(data_dir / f"cond_{CASE_INDEX}.npy")
    if xyz_features.shape != (331971, 7) or target.shape != (331971, 6) or condition.shape != (3,):
        raise ValueError(
            f"Unexpected case shapes: x={xyz_features.shape}, y={target.shape}, cond={condition.shape}"
        )
    if not all(np.isfinite(array).all() for array in (xyz_features, target, condition)):
        raise ValueError("The selected full-mesh case contains non-finite values")

    x = torch.from_numpy(xyz_features).float().unsqueeze(0).to(device)
    cond = torch.from_numpy(condition).float().view(1, 1, 3).to(device)

    predictions = {}
    peak_memory = {}
    for name, checkpoint_path in CHECKPOINTS.items():
        predictions[name], peak_memory[name] = run_inference(checkpoint_path, x, cond, normalizer, device)
        if predictions[name].shape != target.shape or not np.isfinite(predictions[name]).all():
            raise ValueError(f"Invalid prediction from {checkpoint_path}: {predictions[name].shape}")

    del x, cond, normalizer
    gc.collect()
    torch.cuda.empty_cache()

    errors = {}
    logs = {}
    global_mse = {}
    for name, prediction in predictions.items():
        errors[name], logs[name], global_mse[name] = pointwise_log_mse(prediction, target)

    combined = np.concatenate((logs["finetune"], logs["scratch"]))
    vmin, vmax = np.percentile(combined, (1.0, 99.0))
    if not np.isfinite((vmin, vmax)).all() or vmin >= vmax:
        raise ValueError(f"Invalid shared color range: {vmin}, {vmax}")
    norm = Normalize(vmin=float(vmin), vmax=float(vmax), clip=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(13, 5))
    axes = (fig.add_subplot(121, projection="3d"), fig.add_subplot(122, projection="3d"))
    titles = ("AirCraft - GeoPT pretrained", "AirCraft - w/o GeoPT pretrain")
    names = ("finetune", "scratch")
    xyz = xyz_features[:, :3]

    for ax, title, name in zip(axes, titles, names):
        ax.scatter(
            xyz[:, 0], xyz[:, 2], xyz[:, 1],
            c=logs[name], cmap="magma", norm=norm,
            marker=".", s=0.15, linewidths=0,
            alpha=1.0, depthshade=False, rasterized=True,
        )
        configure_pointcloud_axis(ax, xyz)
        ax.set_title(title, pad=8)

    scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap="magma")
    scalar_mappable.set_array([])
    fig.subplots_adjust(left=0.01, right=0.90, bottom=0.01, top=0.92, wspace=0.02)
    colorbar_axis = fig.add_axes((0.925, 0.17, 0.015, 0.66))
    colorbar = fig.colorbar(scalar_mappable, cax=colorbar_axis)
    colorbar.set_label("log10 point-wise MSE")
    fig.savefig(paths["pointcloud_png"], dpi=240, bbox_inches="tight")
    fig.savefig(paths["pointcloud_pdf"], dpi=240, bbox_inches="tight")
    plt.close(fig)

    print(f"[PointCloud] case=x_{CASE_INDEX}, points={target.shape[0]}, condition={condition.tolist()}")
    for name in names:
        point_mse = errors[name]
        print(
            f"[PointCloud] {name}: global_mse={global_mse[name]:.10f}, "
            f"point_mse_min={point_mse.min():.10e}, "
            f"median={np.median(point_mse):.10e}, max={point_mse.max():.10e}, "
            f"peak_gpu_gib={peak_memory[name]:.3f}"
        )
    print(f"[PointCloud] shared_log10_range=({vmin:.6f}, {vmax:.6f}), epsilon={EPSILON}")


def main():
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    paths = output_paths(args.output_dir)
    prepare_outputs(args, paths)

    if args.mode in ("all", "curves"):
        plot_training_curves(paths)
    if args.mode in ("all", "pointcloud"):
        plot_pointcloud_mse(paths, args.gpu)

    selected = []
    if args.mode in ("all", "curves"):
        selected.extend((paths["curves_png"], paths["curves_pdf"]))
    if args.mode in ("all", "pointcloud"):
        selected.extend((paths["pointcloud_png"], paths["pointcloud_pdf"]))
    for path in selected:
        print(f"[Saved] {path}")


if __name__ == "__main__":
    main()
