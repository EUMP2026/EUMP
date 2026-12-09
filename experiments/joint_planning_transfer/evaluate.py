"""Replay the six predictors on the fixed 2020 joint NDVI/population intervention."""
import argparse
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.joint_planning_transfer import lst_utils as model_utils
from experiments.joint_planning_transfer import lst_utils as cross
from experiments.planning_exp import run as planning
from urban_embedding.cli import export_eump_embeddings as exporter

from analyze import CONFIG, validate
from predictors import AdaptedSeCo, swin_unet_encoder


def load_ridge(spec):
    head = joblib.load(ROOT / spec['head'])
    if head.named_steps['ridge'].alpha != spec['ridge_alpha'] or head.named_steps['standardscaler'].n_samples_seen_ != 774:
        raise ValueError(f"Unexpected Ridge fit in {spec['head']}")
    return head


def eump_head(device):
    spec = CONFIG['tci']['EUMP']
    artifact = torch.load(ROOT / spec['head'], map_location='cpu', weights_only=True)
    if artifact['target'] != 'Traffic' or artifact['fold'] != spec['fold']:
        raise ValueError('Unexpected EUMP traffic head')
    arch = artifact['model']
    model = planning._PooledEmbeddingScalarHead(input_dim=arch['input_dim'], hidden_dim=arch['scalar_hidden_dim'],
                                                 dropout=arch['dropout'])
    model.load_state_dict(artifact['model_state_dict'])
    return model.eval().to(device)


def row(city, names, task, model, before, after):
    return dict(city_id=city, city_name=names[city], year=CONFIG['year'], task=task, model=model,
                unit='K' if task == 'LST' else '%', baseline=float(before), planned=float(after))


@torch.inference_mode()
def lst_and_traffic(label, spec, package, names, device):
    path = Path(spec['checkpoint']).relative_to('model')
    model, context, prep = cross._compose_model(planning=model_utils, pipeline=spec['pipeline'],
            overrides=[*spec['overrides'], CONFIG['data']], model_name=str(path.parent), checkpoint_file=path.name,
            device=device, num_workers=0)
    channels = list(context['batch_schema'].raster_input_channel_names)
    if channels != CONFIG['channels'] or context['target_schema'].name != 'LST':
        raise ValueError('Unexpected LST input or target schema')
    if label == 'EUMP':
        traffic = eump_head(device)
        name = 'SeCo + Ridge'
        seco_spec = CONFIG['tci'][name]
        seco = AdaptedSeCo(seco_spec['adapter_width'])
        seco.load_state_dict(torch.load(ROOT / seco_spec['encoder'], map_location='cpu', weights_only=True))
        seco.to(device).eval()
        ridge = load_ridge(seco_spec)
    rows = []
    for item in package['city_data']:
        cid, plan = int(item['city_id']), item['joint']
        sample = cross._load_city_sample(model_utils, context['loaders'], cid, CONFIG['year'])
        base = torch.from_numpy(sample.raster_inputs).unsqueeze(0).to(device)
        planned = base.clone()
        for source in ('NDVI', 'POP'):
            idx, key = channels.index(source), source.lower()
            np.testing.assert_array_equal(sample.raster_inputs[idx], plan['original_' + key])
            planned[0, idx] = torch.from_numpy(plan['adjusted_' + key]).to(device)
        mask = sample.city_mask.squeeze().astype(bool) & sample.raster_valid_mask.all(axis=0) & sample.raster_targets['LST'][1].all(axis=0)
        np.testing.assert_array_equal(mask, np.asarray(plan['city_mask'], bool) & ~np.asarray(plan['ocean_mask'], bool))
        if not mask.any():
            raise ValueError(f'Empty city mask for {cid}')
        means = []
        for state in (base, planned):
            predictions = cross._physical_array(cross._forward_lst(model, state), prep['sources']['LST'])
            if not np.isfinite(predictions[mask]).all():
                raise ValueError(f'Nonfinite LST in {cid}')
            means.append(cross._masked_mean(predictions, mask))
        rows.append(row(cid, names, 'LST', label, *means))
        if label == 'EUMP':
            pair = torch.cat([base, planned])
            # Preserve the EUMP reference's three-image inference batch.
            batch = torch.cat([pair, base])
            pred = traffic(model.encoder.encode(batch, bool_masked_pos=None)).reshape(-1)[:2].cpu().numpy()
            np.testing.assert_allclose(pred, [plan['original_traffic'], plan['adjusted_traffic']], rtol=0, atol=1e-4)
            rows.append(row(cid, names, 'TCI', label, *pred))
            # SeCo training and feature extraction used full FP32 convolutions.
            with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
                embedding = seco(pair).cpu().numpy().astype(float)
            rows.append(row(cid, names, 'TCI', name, *ridge.predict(embedding)))
    return rows


@torch.inference_mode()
def swin_unet_traffic(package, names, device):
    name = 'Swin-UNet + Ridge'
    spec = CONFIG['tci'][name]
    cfg = exporter.compose_runtime_config('train', ['pipeline=' + spec['pipeline'], CONFIG['data'],
                                                     'data.runtime_split_manifest_path=null'])
    year = CONFIG['year']
    loader, schema, count = exporter.build_export_dataloader(data_config=cfg['data'],
            pipeline_spec=exporter.export_pipeline_spec(cfg, years=[year], num_workers=0), random_seed=42,
            batch_size=4, scene_ids=list(map(str, names)), years={year})
    channels = list(schema.raster_input_channel_names)
    if count != len(names) or channels != CONFIG['channels']:
        raise ValueError('Unexpected Swin-UNet input schema or city count')
    encoder = swin_unet_encoder(spec, cfg, schema, device)
    ridge = load_ridge(spec)
    maps = {int(item['city_id']): item['joint'] for item in package['city_data']}
    rows = []
    for batch in loader:
        base = batch.raster_inputs
        planned = base.clone()
        city_ids = [int(meta['scene_id']) for meta in batch.meta]
        for i, cid in enumerate(city_ids):
            plan = maps[cid]
            np.testing.assert_array_equal(plan['city_mask'], batch.city_mask[i].squeeze().numpy())
            for source in ('NDVI', 'POP'):
                idx, key = channels.index(source), source.lower()
                native = loader.dataset.preprocessing_spec['sources'][source]
                if native['mode'] != plan[key + '_source_mode']:
                    raise ValueError(f'Incompatible normalization of {source} in {cid}')
                mean, std = native['stats']['mean'], native['stats']['std']
                plan_mean, plan_std = plan[key + '_mean'], plan[key + '_std']
                original, adjusted = (np.asarray(plan[k + key], dtype=float) for k in ('original_', 'adjusted_'))
                valid = batch.raster_valid_mask[i, idx].numpy().astype(bool)
                changed = original != adjusted
                if (changed & ~valid).any():
                    raise ValueError(f'Invalid changed pixel in {cid} {source}')
                np.testing.assert_allclose(base[i, idx].numpy()[valid].astype(float) * std + mean,
                                           original[valid] * plan_std + plan_mean, rtol=0, atol=2e-6)
                planned[i, idx].numpy()[changed] = (adjusted[changed] * plan_std + plan_mean - mean) / std
        embeddings = encoder.encode(torch.cat([base, planned]).to(device), bool_masked_pos=None)
        pooled = exporter.pool_embedding(embeddings, keep_spatial=False).cpu().numpy()
        before, after = np.split(ridge.predict(pooled.astype(float)), 2)
        rows.extend(row(cid, names, 'TCI', name, a, b) for cid, a, b in zip(city_ids, before, after, strict=True))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output', type=Path, default=HERE / 'outputs/figure_city_data.csv')
    parser.add_argument('--planning-data', type=Path, help='Joint planning package regenerated for the same 292 cities')
    parser.add_argument('--trained-dir', type=Path, help='Directory containing the refitted SeCo encoder and both Ridge heads')
    args = parser.parse_args()
    plan_path = (args.planning_data or ROOT / CONFIG['planning_package']).resolve()
    if args.trained_dir:
        for label, tag in [('SeCo + Ridge', 'seco'), ('Swin-UNet + Ridge', 'swin_unet')]:
            spec = CONFIG['tci'][label]
            spec['head'] = str(args.trained_dir.resolve() / tag / 'Ridge.joblib')
            if tag == 'seco':
                spec['encoder'] = str(args.trained_dir.resolve() / tag / 'encoder.pt')
    with plan_path.open('rb') as stream:
        package = pickle.load(stream)
    if (package['mode'] != 'joint' or package['config']['optimization']['gradient_mode'] != 'joint' or
            package['year'] != CONFIG['year'] or
            planning._parse_traffic_delta(package['config']['targets']) != ('percent', 0.2)):
        raise ValueError('Expected the 2020 joint gradient package with the 20% TCI target')
    roster = pd.read_csv(HERE / CONFIG['cities_file']).set_index('city_id', verify_integrity=True)
    names = roster.city_name.to_dict()
    if sorted(names) != sorted(int(item['city_id']) for item in package['city_data']):
        raise ValueError('Planning package has a different city roster')
    device = model_utils._resolve_device(args.device)
    torch.set_num_threads(1)
    planning.set_reproducible(42)
    rows = []
    for label, spec in CONFIG['lst'].items():
        print(f'Evaluating {label} on {len(names)} cities', flush=True)
        rows.extend(lst_and_traffic(label, spec, package, names, device))
    print('Evaluating Swin-UNet + Ridge', flush=True)
    rows.extend(swin_unet_traffic(package, names, device))
    frame = validate(pd.DataFrame(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f'Wrote {len(frame)} predictions to {args.output}')


if __name__ == '__main__':
    main()
