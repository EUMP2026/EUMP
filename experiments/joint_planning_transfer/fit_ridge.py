"""Fit validation-selected TCI Ridge heads on the two frozen feature extractors."""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze import CONFIG, HERE

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
TRAIN = CONFIG['training']
MODELS = {'seco': 'SeCo + Ridge', 'swin_unet': 'Swin-UNet + Ridge'}


def extract(seco_checkpoint, device):
    import torch
    from experiments.planning_exp import run as planning
    from urban_embedding.cli import export_eump_embeddings as exporter
    from predictors import AdaptedSeCo, swin_unet_encoder

    torch.set_num_threads(1)
    planning.set_reproducible(TRAIN['seed'])
    arrays = {}
    for tag, label in MODELS.items():
        spec = CONFIG['tci'][label]
        target = planning._compose_hydra_config('eump_full/mae_v3/traffic', [CONFIG['data']], 0)
        target['pipeline'].update(year_range=TRAIN['tci_years'], pin_memory=False, persistent_workers=False)
        if tag == 'seco':
            encoder = AdaptedSeCo(spec['adapter_width'])
            encoder.load_state_dict(torch.load(seco_checkpoint, map_location='cpu', weights_only=True))
            encoder.eval().to(device)
        else:
            cfg = exporter.compose_runtime_config('train', ['pipeline=' + spec['pipeline'], CONFIG['data']])
            # The architecture's reconstruction export defines its native input normalization.
            loader, schema, _ = exporter.build_export_dataloader(data_config=cfg['data'],
                    pipeline_spec=exporter.export_pipeline_spec(cfg, years=[CONFIG['year']], num_workers=0),
                    scene_ids=[str(pd.read_csv(HERE / CONFIG['cities_file']).city_id.iat[0])], years={CONFIG['year']},
                    batch_size=1, random_seed=TRAIN['seed'])
            encoder = swin_unet_encoder(spec, cfg, schema, device)
            sources = loader.dataset.preprocessing_spec['sources']
            target['pipeline']['normalization'] = {'source_stats_overrides': {
                    k: s['active_stats_key'] for k, s in sources.items() if s.get('active_stats_key')}}
        loaders = planning.build_eump_dataloaders(data_config=target['data'],
                pipeline_spec=planning.PipelineSpec.from_mapping(target['pipeline']), logger=planning.logger,
                random_seed=TRAIN['seed'], batch_size=8, local_rank=0, world_size=1, is_distributed=False,
                shuffle_train=False)
        if list(loaders[-1].raster_input_channel_names) != CONFIG['channels']:
            raise ValueError('Unexpected traffic input channels')
        metadata, features = [], []
        with torch.inference_mode():
            for split, dl in zip(('train', 'val'), loaders[:2], strict=True):
                for batch in dl:
                    target_block = batch.scalar_targets['Traffic']
                    keep = target_block.valid_mask.reshape(-1).bool()
                    if not keep.any():
                        continue
                    x = batch.raster_inputs[keep].to(device)
                    if tag == 'seco':
                        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
                            z = encoder(x)
                    else:
                        z = exporter.pool_embedding(encoder.encode(x, bool_masked_pos=None), keep_spatial=False)
                    features.append(z.cpu().numpy())
                    for i in keep.nonzero().flatten().tolist():
                        meta = batch.meta[i]
                        metadata.append(dict(city_id=int(meta['scene_id']), year=int(meta['year']), split=split,
                                             observed=float(target_block.data.reshape(-1)[i])))
        frame = pd.DataFrame(metadata)
        arrays[tag + '_features'] = np.concatenate(features)
        for column in frame:
            arrays[tag + '_' + column] = frame[column].to_numpy(dtype='U5' if column == 'split' else None)
    return arrays


def fit(arrays, output):
    validation = []
    previous = None
    for tag, label in MODELS.items():
        meta = pd.DataFrame({col: arrays[tag + '_' + col] for col in ('city_id', 'year', 'split', 'observed')})
        sorted_rows = meta.sort_values(['city_id', 'year']).reset_index(drop=True)
        if previous is not None:
            pd.testing.assert_frame_equal(sorted_rows, previous)
        previous = sorted_rows
        if meta.duplicated(['city_id', 'year']).any() or meta.groupby('city_id').split.nunique().ne(1).any():
            raise ValueError('Duplicated or split-overlapping city-years in the Ridge fit')
        if meta.groupby('split').size().to_dict() != {'train': 774, 'val': 158} or not meta.year.between(*TRAIN['tci_years']).all():
            raise ValueError('Unexpected Ridge training/validation sample')
        x = arrays[tag + '_features'].astype(float)
        y = meta.observed.to_numpy()
        train, val = meta.split.eq('train').to_numpy(), meta.split.eq('val').to_numpy()
        best, best_rmse = None, np.inf
        for alpha in TRAIN['ridge_alphas']:
            head = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver='cholesky')).fit(x[train], y[train])
            rmse = np.sqrt(np.mean(np.square(head.predict(x[val]) - y[val])))
            validation.append(dict(model=label, alpha=alpha, validation_rmse=rmse))
            if rmse < best_rmse:
                best, best_rmse = head, rmse
        destination = output / tag
        destination.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, destination / 'Ridge.joblib')
        print(f"{label} alpha={best.named_steps['ridge'].alpha} validation RMSE={best_rmse:.9f}")
    pd.DataFrame(validation).to_csv(output / 'ridge_validation.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=HERE / 'outputs/ridge_training_features.npz',
                        help='Read archived pooled training features, or write them with --extract')
    parser.add_argument('--extract', action='store_true', help='Generate features from the processed store and the two encoders')
    parser.add_argument('--seco-encoder', type=Path, default=ROOT / CONFIG['tci']['SeCo + Ridge']['encoder'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'outputs/refit')
    args = parser.parse_args()
    if args.extract:
        arrays = extract(args.seco_encoder, args.device)
        args.features.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.features, **arrays)
    with np.load(args.features, allow_pickle=False) as arrays:
        fit(arrays, args.output_dir)


if __name__ == '__main__':
    main()
