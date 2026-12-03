"""Replay both checkpoint routes on the fixed test cities and export city-year predictions."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from experiments.yearly_prediction_errors.report import CONFIG, MODELS, OUTPUTS, YEARS, write_rows
from urban_embedding.core.reproducibility import set_reproducible
from urban_embedding.training.evaluation import normalize_evaluation_config
from urban_embedding.training.eump.registry import RuntimeContext, resolve_evaluation_runtime
from urban_embedding.training.regression_metrics import raster_city_mean_metric_tensors, scalar_metric_tensors


def test_cities(split_path):
    city_ids = sorted(map(int, json.loads(split_path.read_text())["test_scene_ids"]))
    if len(set(city_ids)) != CONFIG["test_cities"] or len(city_ids) != len(set(city_ids)):
        raise ValueError(f"Expected {CONFIG['test_cities']} unique test cities")
    return city_ids


def infer(task, route, *, device, workers, output_dir):
    """Return {(year, city_id): (physical observation, prediction)} for a checkpoint."""
    if route == "no_bh_bf":
        from experiments.eump_no_bh_bf.run import pipeline_overrides
        overrides = pipeline_overrides(task)
    else:
        overrides = [f"pipeline=eump_full/mae_v3/{task}", f"data={CONFIG['data_profile']}"]
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = OmegaConf.to_container(compose(config_name="evaluate", overrides=overrides), resolve=True)
    cfg["pipeline"].update(num_workers=workers, prefetch_factor=1)
    cfg["downstream"]["batch_size"] = CONFIG["batch_size"]
    cfg["evaluation"].update(split="test", metric_scale="physical", center_ratio=CONFIG["center_ratio"],
                             checkpoint_source="best_model", save_json=False)
    cfg = normalize_evaluation_config(cfg)
    seed = int(cfg["experiment"]["random_seed"])
    set_reproducible(seed)
    device = torch.device(device)
    context = RuntimeContext(logger=logging.getLogger("annual"), device=device, local_rank=0, world_size=1,
                             log_dir=str(output_dir), random_seed=seed)
    cities = test_cities(ROOT / cfg["data"]["split_manifest_path"])
    ev = resolve_evaluation_runtime(cfg).evaluator_factory(cfg, context)
    schema = ev.target_schema
    group = CONFIG["models"][route]
    checkpoint = ROOT / "model" / group / task / "eump_downstream_model.pt"
    if Path(ev.checkpoint_path).resolve() != checkpoint.resolve() or (
        cfg["downstream"]["encoder_model_name"], cfg["downstream"]["encoder_checkpoint_file"]
    ) != (f"{group}/pretrain", "eump_reconstruction_best_checkpoint.pt"):
        raise ValueError(f"Unexpected encoder or downstream checkpoint for {route} {task}")
    channels = set(ev.batch_schema.raster_input_channel_names)
    expected_buildings = {"BH", "BF"} if route == "full" else set()
    if channels & {"BH", "BF"} != expected_buildings:
        raise ValueError(f"Unexpected building inputs for {route}: {channels}")
    target = CONFIG["tasks"][task]
    if (schema.name, schema.spec.mask) != (target["target"], target["mask"]):
        raise ValueError(f"Unexpected target or mask for {task}")
    if (ev.pipeline_spec.crop_size, ev.pipeline_spec.center_ratio) != (CONFIG["crop_size"], CONFIG["center_ratio"]):
        raise ValueError(f"Unexpected evaluation crop for {task}")
    results = {}
    ev.model.eval()
    print(f"{task} {route}: evaluating {checkpoint.relative_to(ROOT)}", flush=True)
    with torch.inference_mode():
        for batch in ev._selected_loader():
            batch = batch.to(device)
            raster, scalar = ev.model(batch.raster_inputs, batch.scalar_inputs)
            if task == "lst":
                block = batch.raster_targets[schema.name]
                prediction, observation = raster_city_mean_metric_tensors(
                    prediction=ev._metric_tensor(raster[schema.name]), target=ev._metric_tensor(block.data),
                    valid_mask=block.valid_mask, city_mask=batch.city_mask, mask_strategy=schema.spec.mask)
            else:
                block = batch.scalar_targets[schema.name]
                prediction, observation = scalar_metric_tensors(
                    prediction=ev._metric_tensor(scalar[schema.name]), target=ev._metric_tensor(block.data),
                    valid_mask=block.valid_mask, mask_strategy=schema.spec.mask)
            if observation.numel() != len(batch.meta) or prediction.numel() != len(batch.meta):
                raise ValueError("Expected one valid prediction for each city-year")
            for meta, y, p in zip(batch.meta, observation.tolist(), prediction.tolist(), strict=True):
                key = (int(meta["year"]), int(meta["scene_id"]))
                if key in results:
                    raise ValueError(f"Duplicate city-year {key}")
                results[key] = (y, p)
    if set(results) != {(year, city) for year in YEARS for city in cities}:
        raise ValueError(f"Test coverage differs from the configured city-years for {task} {route}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(CONFIG["tasks"]))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=CONFIG["workers"])
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS / "replay")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    os.chdir(ROOT)
    destination.mkdir(parents=True, exist_ok=True)
    for task in ([args.task] if args.task else CONFIG["tasks"]):
        predictions = {route: infer(task, route, device=args.device, workers=args.workers, output_dir=destination)
                       for route in MODELS}
        unit = CONFIG["tasks"][task]["unit"]
        rows = []
        for year, city in sorted(predictions["full"]):
            observed, full = predictions["full"][year, city]
            ablated_observed, ablated = predictions["no_bh_bf"][year, city]
            if observed != ablated_observed:
                raise ValueError(f"Paired observations differ at city {city}, year {year}")
            rows.append({"year": year, "city_id": city, f"observed_{unit}": observed,
                         f"full_predicted_{unit}": full, f"no_bh_bf_predicted_{unit}": ablated})
        write_rows(destination / task / "city_year_predictions.csv", rows)
        cities = sorted({r["city_id"] for r in rows})
        (destination / "test_city_ids.json").write_text(json.dumps(cities) + "\n")
        print(f"{task}: {len(rows)} paired city-years in {destination}", flush=True)


if __name__ == "__main__":
    main()
