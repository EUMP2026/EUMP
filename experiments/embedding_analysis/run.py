#!/usr/bin/env python3
"""Unified runner for EUMP embedding export, correlation bootstrap, and typology clustering.

Modes:
  all          Export pooled 2003-2020 embeddings on demand (if missing), then run
               held-out correlation bootstraps, latest-year summary, urban-environment
               and urban-form clustering, and five-fold dimension stability plots.
  export       Export pooled 2003-2020 embeddings from the pretrained EUMP encoder.
  correlations Run held-out correlation bootstraps and the 16-variable latest-year summary.
  clusters     Run urban-environment clustering, urban-form clustering, and stability plots.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
EXPORT_SCRIPT = REPO_ROOT / "script" / "experiments" / "export_eump_embeddings.py"

DEFAULT_OUTPUT_DIR = EXP_DIR / "outputs"
DEFAULT_CITY_CSV = REPO_ROOT / "data" / "csv_data" / "zonal_merged_2020.csv"
DEFAULT_CLIMATE_CSV = REPO_ROOT / "data" / "csv_data" / "CityPoints_withClimate_group.csv"
DEFAULT_VARIABLES_CSV = REPO_ROOT / "main_figs_v2" / "fig3" / "data" / "correlations" / "rmax_summary.csv"
DEFAULT_COORDS_CSV = REPO_ROOT / "main_figs_v2" / "fig5" / "data" / "ghsl_city_points.csv"
DEFAULT_WORLD_SHP = REPO_ROOT / "main_figs_v2" / "fig3" / "data" / "shp" / "world_map_v2.shp"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=("all", "export", "correlations", "clusters"),
        help="Pipeline stage to execute. Default: all.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for generated outputs (default: experiments/embedding_analysis/outputs).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help=(
            "Path to pooled 2003-2020 embeddings .npz. Defaults to "
            "<output-dir>/embeddings_2003-2020_pooled.npz. In 'all' mode, export is "
            "skipped when this file already exists unless --force-export is set."
        ),
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Re-run embedding export and overwrite the target .npz even if it already exists.",
    )

    export_group = parser.add_argument_group("on-demand embedding export")
    export_group.add_argument("--model-name", default="eump_full_mae_v3/pretrain")
    export_group.add_argument("--checkpoint-file", default="eump_reconstruction_best_checkpoint.pt")
    export_group.add_argument(
        "--checkpoint-source",
        default="auto",
        choices=("auto", "state_dict", "training_checkpoint"),
    )
    export_group.add_argument("--year-range", nargs=2, type=int, default=(2003, 2020), metavar=("START", "END"))
    export_group.add_argument("--data-config", default="eump_full/server_v2")
    export_group.add_argument("--pipeline-config", default="eump_full/mae_v3/pretrain")
    export_group.add_argument(
        "--hydra-override",
        action="append",
        default=[],
        help="Additional Hydra override forwarded to export_eump_embeddings.py (repeatable).",
    )
    export_group.add_argument(
        "--gpu",
        default=None,
        help="CUDA_VISIBLE_DEVICES string for embedding export (e.g. '0' or '0,1,2').",
    )
    export_group.add_argument(
        "--nproc",
        type=int,
        default=1,
        help="Number of export processes (uses torch.distributed.run when > 1).",
    )
    export_group.add_argument("--export-batch-size", type=int, default=None)
    export_group.add_argument("--num-workers", type=int, default=None)
    export_group.add_argument("--device", default="auto")

    analysis_group = parser.add_argument_group("analysis inputs and options")
    analysis_group.add_argument("--city-csv", type=Path, default=DEFAULT_CITY_CSV)
    analysis_group.add_argument("--form-csv", type=Path, default=None)
    analysis_group.add_argument("--climate-csv", type=Path, default=DEFAULT_CLIMATE_CSV)
    analysis_group.add_argument("--variables-csv", type=Path, default=DEFAULT_VARIABLES_CSV)
    analysis_group.add_argument("--coords-csv", type=Path, default=DEFAULT_COORDS_CSV)
    analysis_group.add_argument("--world-shp", type=Path, default=DEFAULT_WORLD_SHP)
    analysis_group.add_argument("--n-boot", type=int, default=1000)
    analysis_group.add_argument("--base-seed", type=int, default=20261016)
    analysis_group.add_argument("--blas-threads", type=int, default=4)
    analysis_group.add_argument("--skip-replicates", action="store_true")
    analysis_group.add_argument("--skip-plots", action="store_true")
    analysis_group.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args(argv)


def _format_cmd(cmd: list[str], env_overrides: dict[str, str] | None = None) -> str:
    prefix = ""
    if env_overrides:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_overrides.items()) + " "
    return prefix + " ".join(shlex.quote(part) for part in cmd)


def run_step(
    label: str,
    cmd: list[str],
    *,
    dry_run: bool,
    env_overrides: dict[str, str] | None = None,
) -> None:
    print(f"\n==> [{label}]")
    print(_format_cmd(cmd, env_overrides), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def build_export_command(args: argparse.Namespace, embeddings_path: Path) -> tuple[list[str], dict[str, str]]:
    if args.nproc < 1:
        raise ValueError(f"--nproc must be >= 1; received {args.nproc}.")
    if args.nproc > 1:
        launcher = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={args.nproc}",
        ]
    else:
        launcher = [sys.executable]

    cmd = [
        *launcher,
        str(EXPORT_SCRIPT),
        "--year-range",
        str(args.year_range[0]),
        str(args.year_range[1]),
        "--model-name",
        args.model_name,
        "--checkpoint-file",
        args.checkpoint_file,
        "--checkpoint-source",
        args.checkpoint_source,
        "--output-path",
        str(embeddings_path),
        "--device",
        args.device,
    ]
    if args.export_batch_size is not None:
        cmd.extend(["--batch-size", str(args.export_batch_size)])
    if args.num_workers is not None:
        cmd.extend(["--num-workers", str(args.num_workers)])
    if args.force_export or args.mode == "export":
        cmd.append("--overwrite")

    overrides = [
        f"data={args.data_config}",
        f"pipeline={args.pipeline_config}",
        *args.hydra_override,
    ]
    cmd.extend(overrides)

    env_overrides: dict[str, str] = {}
    if args.gpu is not None:
        env_overrides["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    return cmd, env_overrides


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir.expanduser().resolve()
    embeddings_path = (
        (out_dir / "embeddings_2003-2020_pooled.npz")
        if args.embeddings is None
        else args.embeddings.expanduser().resolve()
    )
    corr_dir = out_dir / "correlations"
    clusters_root = out_dir / "clusters"
    env_dir = clusters_root / "environment"
    form_dir = clusters_root / "form"
    stability_dir = clusters_root / "dimension_stability"

    should_export = args.mode == "export" or (
        args.mode == "all" and (args.force_export or not embeddings_path.is_file())
    )
    if should_export:
        if not args.dry_run:
            embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        export_cmd, export_env = build_export_command(args, embeddings_path)
        run_step("export_embeddings", export_cmd, dry_run=args.dry_run, env_overrides=export_env)
    elif args.mode == "all":
        print(f"Reusing existing embeddings archive: {embeddings_path.as_posix()}")

    if args.mode == "export":
        return 0

    if not args.dry_run and not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Embeddings file not found: {embeddings_path.as_posix()}\n"
            "Run `python experiments/embedding_analysis/run.py all` (or `export`) to generate it "
            "from the pretrained EUMP checkpoint, or pass `--embeddings <path>` to reuse an existing archive."
        )

    if args.mode in ("all", "correlations"):
        corr_cmd = [
            sys.executable,
            str(EXP_DIR / "correlations_bootstrap.py"),
            "--embeddings",
            str(embeddings_path),
            "--city-csv",
            str(args.city_csv.expanduser().resolve()),
            "--variables-csv",
            str(args.variables_csv.expanduser().resolve()),
            "--output-dir",
            str(corr_dir),
            "--n-boot",
            str(args.n_boot),
            "--base-seed",
            str(args.base_seed),
            "--blas-threads",
            str(args.blas_threads),
        ]
        if args.skip_replicates:
            corr_cmd.append("--skip-replicates")
        run_step("correlations_bootstrap", corr_cmd, dry_run=args.dry_run)

        latest_cmd = [
            sys.executable,
            str(EXP_DIR / "latest_year_summary.py"),
            "--input",
            str(corr_dir / "heldout_correlations.csv"),
            "--output",
            str(corr_dir / "heldout_correlations_latest_year.csv"),
        ]
        run_step("latest_year_summary", latest_cmd, dry_run=args.dry_run)

    if args.mode in ("all", "clusters"):
        env_cmd = [
            sys.executable,
            str(EXP_DIR / "cluster_env.py"),
            "--embeddings",
            str(embeddings_path),
            "--city-csv",
            str(args.city_csv.expanduser().resolve()),
            "--climate-csv",
            str(args.climate_csv.expanduser().resolve()),
            "--coords-csv",
            str(args.coords_csv.expanduser().resolve()),
            "--world-shp",
            str(args.world_shp.expanduser().resolve()),
            "--output-dir",
            str(env_dir),
            "--form-selected-csv",
            str(form_dir / "selected_dims_v5.csv"),
        ]
        if args.skip_plots:
            env_cmd.append("--skip-plots")
        run_step("cluster_environment", env_cmd, dry_run=args.dry_run)

        form_cmd = [
            sys.executable,
            str(EXP_DIR / "cluster_form.py"),
            "--embeddings",
            str(embeddings_path),
            "--city-csv",
            str(args.city_csv.expanduser().resolve()),
            "--climate-csv",
            str(args.climate_csv.expanduser().resolve()),
            "--coords-csv",
            str(args.coords_csv.expanduser().resolve()),
            "--world-shp",
            str(args.world_shp.expanduser().resolve()),
            "--output-dir",
            str(form_dir),
            "--env-selected-csv",
            str(env_dir / "selected_dims_v4.csv"),
        ]
        if args.form_csv is not None:
            form_cmd.extend(["--form-csv", str(args.form_csv.expanduser().resolve())])
        if args.skip_plots:
            form_cmd.append("--skip-plots")
        run_step("cluster_form", form_cmd, dry_run=args.dry_run)

        stability_cmd = [
            sys.executable,
            str(EXP_DIR / "plot_dimension_stability.py"),
            "--env-dir",
            str(env_dir),
            "--form-dir",
            str(form_dir),
            "--output-dir",
            str(stability_dir),
        ]
        if args.skip_plots:
            stability_cmd.append("--skip-plots")
        run_step("dimension_stability", stability_cmd, dry_run=args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
