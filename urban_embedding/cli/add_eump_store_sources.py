"""Add persisted sources to an existing EUMP processed scene store.

The released processed store excludes a small number of sources whose
underlying datasets carry redistribution restrictions. This command lets a
third party rebuild those sources from raw data they obtained themselves and
append them to the released store without re-exporting the whole store.

Supported sources: ``DEM`` (static raster), ``road_density`` (yearly raster),
and ``Traffic`` (yearly scalar). Scene grids are read from the store's zarr
attributes, so no raw BH8 reference grid is required.

Input conventions:

- ``DEM``: ``<raw-root>/DEM/DEM_250_<scene_id>.tif`` (band 1); as a fallback
  the ``DEM`` band of ``<raw-root>/BH8_v1/BH8_250_<scene_id>.tif`` is used.
- ``road_density``: ``<raw-root>/road_density/<year>/<year>_<scene_id>_*_roads_250m.tif``.
- ``Traffic``: ``<csv-root>/traffic.csv`` with ``ID`` and one of
  ``Congestion level %（<year>）``, ``Congestion level % (<year>)``,
  ``Traffic_<year>`` or ``TCI_<year>`` columns.

Rasters are reprojected to the stored grid with nearest-neighbour resampling,
matching the exporter. Manifest files and zarr ``available_sources``
attributes are updated through temporary files and atomic renames.

Without ``--apply`` the command is a dry run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from urban_embedding.core.paths import CSV_DATA_DIR, EUMP_DATA_DIR, RAW_DATA_DIR
from urban_embedding.data.processed.alignment import (
    ReferenceGrid,
    as_raster_payload,
    as_scalar_payload,
    build_source_attrs,
    compressor,
    import_rasterio,
    import_zarr,
    raster_chunks,
    scalar_chunks,
    valid_mask_from_rule,
)
from urban_embedding.data.processed.manifest import (
    load_eump_store_schema,
    read_jsonl,
    scene_years_manifest_path,
    scenes_manifest_path,
)

SCENES_MANIFEST_FILENAME = "scenes.jsonl"
SCENE_YEARS_MANIFEST_FILENAME = "scene_years.jsonl"
SUPPORTED_SOURCES = ("DEM", "road_density", "Traffic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Add restricted sources (DEM, road_density, Traffic) to an existing "
            "EUMP processed scene store from raw data provided by the user."
        )
    )
    parser.add_argument(
        "--eump-root",
        type=Path,
        default=Path(EUMP_DATA_DIR),
        help="Scene-store root, e.g. data/processed_v2_release.",
    )
    parser.add_argument(
        "--sources",
        default="DEM,road_density,Traffic",
        help="Comma-separated sources to add; supported: DEM,road_density,Traffic.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(RAW_DATA_DIR),
        help="Raw raster root, e.g. data/raw_data.",
    )
    parser.add_argument(
        "--csv-root",
        type=Path,
        default=Path(CSV_DATA_DIR),
        help="CSV root, e.g. data/csv_data.",
    )
    parser.add_argument(
        "--scene-ids",
        nargs="*",
        type=int,
        default=None,
        help="Optional explicit scene IDs to process. Default: every scene in the manifest.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace source groups that already exist in the store.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the sources. Without this flag the run is a dry run.",
    )
    return parser.parse_args()


def _json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True) + "\n"


def _jsonl_text(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=True) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".add-tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _display_path(path: Path, raw_root: Path) -> str:
    try:
        return path.relative_to(raw_root.parent).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def reference_from_store(static_path: Path, scene_id: int) -> ReferenceGrid:
    """Build the reference grid from a stored static.zarr group's attributes."""

    zarr = import_zarr()
    group = zarr.open_group(str(static_path), mode="r")
    attrs = dict(group.attrs)
    shape = attrs["spatial_shape"]
    transform_gdal = [float(value) for value in attrs["transform_gdal"]]
    height, width = int(shape[0]), int(shape[1])
    crs_wkt = attrs.get("crs_wkt")

    from rasterio.crs import CRS
    from rasterio.transform import Affine

    return ReferenceGrid(
        scene_id=int(scene_id),
        height=height,
        width=width,
        crs=None if crs_wkt is None else CRS.from_wkt(crs_wkt),
        crs_wkt=crs_wkt,
        transform=Affine.from_gdal(*transform_gdal),
        transform_gdal=transform_gdal,
        path=static_path,
    )


def align_band_to_reference(src_path: Path, reference: ReferenceGrid, *, band_index: int = 1) -> np.ndarray:
    rasterio, resampling_enum, reproject = import_rasterio()
    with rasterio.open(src_path) as src:
        source = src.read(band_index)
        destination = np.empty(reference.spatial_shape, dtype=source.dtype)
        reproject(
            source=source,
            destination=destination,
            src_transform=src.transform,
            src_crs=reference.crs if src.crs is None else src.crs,
            dst_transform=reference.transform,
            dst_crs=reference.crs,
            resampling=resampling_enum.nearest,
            src_nodata=src.nodata,
            dst_nodata=src.nodata,
        )
    return destination


def _dem_payload(
    scene_id: int,
    reference: ReferenceGrid,
    spec: dict[str, Any],
    raw_root: Path,
) -> tuple[Any, str] | None:
    candidates = [
        raw_root / "DEM" / f"DEM_250_{scene_id}.tif",
        raw_root / "DEM" / f"{scene_id}.tif",
    ]
    for path in candidates:
        if path.exists():
            band = align_band_to_reference(path, reference)
            payload = as_raster_payload(
                "DEM",
                band,
                valid_mask_from_rule(band, spec["nodata"]),
                build_source_attrs(
                    spec,
                    "DEM",
                    band[None, ...],
                    source_years=None,
                    source_path=_display_path(path, raw_root),
                    channel_names=["DEM"],
                ),
            )
            return payload, path.name

    bh8_path = raw_root / "BH8_v1" / f"BH8_250_{scene_id}.tif"
    if bh8_path.exists():
        rasterio, _, _ = import_rasterio()
        with rasterio.open(bh8_path) as src:
            descriptions = tuple(src.descriptions)
            if "DEM" in descriptions:
                band = src.read(descriptions.index("DEM") + 1)
                payload = as_raster_payload(
                    "DEM",
                    band,
                    valid_mask_from_rule(band, spec["nodata"]),
                    build_source_attrs(
                        spec,
                        "DEM",
                        band[None, ...],
                        source_years=None,
                        source_path=_display_path(bh8_path, raw_root),
                        channel_names=["DEM"],
                    ),
                )
                return payload, bh8_path.name
    return None


def _road_density_payloads(
    scene_id: int,
    reference: ReferenceGrid,
    spec: dict[str, Any],
    raw_root: Path,
) -> dict[int, Any]:
    payloads: dict[int, Any] = {}
    for year in spec["canonical_years"]:
        matches = sorted(
            (raw_root / "road_density" / str(year)).glob(f"{year}_{scene_id}_*_roads_250m.tif")
        )
        if not matches:
            continue
        path = matches[0]
        band = align_band_to_reference(path, reference)
        payloads[int(year)] = as_raster_payload(
            "road_density",
            band.astype(np.float32, copy=False),
            valid_mask_from_rule(band, spec["nodata"]),
            build_source_attrs(
                spec,
                "road_density",
                band[None, ...],
                source_years=[int(year)],
                source_path=_display_path(path, raw_root),
                channel_names=["road_density"],
            ),
        )
    return payloads


def _traffic_payloads(
    scene_id: int,
    row: dict[str, Any] | None,
    spec: dict[str, Any],
    csv_path: Path,
    raw_root: Path,
) -> dict[int, Any]:
    if row is None:
        return {}
    payloads: dict[int, Any] = {}
    for year in spec["canonical_years"]:
        column = next(
            (
                candidate
                for candidate in (
                    f"Congestion level %（{year}）",
                    f"Congestion level % ({year})",
                    f"Traffic_{year}",
                    f"TCI_{year}",
                )
                if candidate in row
            ),
            None,
        )
        if column is None:
            continue
        value = row[column]
        valid = pd.notna(value)
        scalar_value = 0.0 if not valid else float(value)
        payloads[int(year)] = as_scalar_payload(
            "Traffic",
            scalar_value,
            bool(valid),
            build_source_attrs(
                spec,
                "Traffic",
                np.asarray([scalar_value], dtype=np.float32),
                source_years=[int(year)],
                source_path=_display_path(csv_path, raw_root),
                channel_names=["Traffic"],
            ),
        )
    return payloads


def _write_payload(
    store_path: Path,
    payload: Any,
    *,
    apply: bool,
    overwrite: bool,
) -> str:
    """Write one source payload into an existing zarr group.

    Returns ``added``, ``skipped``, or ``missing_store``.
    """

    if not store_path.exists():
        return "missing_store"
    zarr = import_zarr()
    existing = zarr.open_group(str(store_path), mode="r")
    already_present = payload.source_name in set(existing.group_keys())
    if already_present and not overwrite:
        return "skipped"
    if not apply:
        return "added"

    group = zarr.open_group(str(store_path), mode="a", zarr_version=2)
    source_group = group.require_group(payload.source_name)
    data = np.asarray(payload.data)
    valid_mask = np.asarray(payload.valid_mask, dtype=bool)
    if data.shape != valid_mask.shape:
        raise ValueError(
            f"{payload.source_name} data/valid_mask shape mismatch: {data.shape} vs {valid_mask.shape}"
        )
    if data.ndim == 3:
        chunks = raster_chunks(int(data.shape[-2]), int(data.shape[-1]))
    elif data.ndim == 1:
        chunks = scalar_chunks(int(data.shape[0]))
    else:
        raise ValueError(f"{payload.source_name} must be 1D or 3D, got {data.shape}")
    zstd = compressor()
    source_group.create_dataset(
        "data", data=data, shape=data.shape, chunks=chunks, compressor=zstd, overwrite=True
    )
    source_group.create_dataset(
        "valid_mask",
        data=valid_mask,
        shape=valid_mask.shape,
        chunks=chunks,
        compressor=zstd,
        overwrite=True,
    )
    source_group.attrs.update(payload.attrs)
    return "added"


def _update_root_attrs(store_path: Path, added_sources: set[str], *, apply: bool) -> int:
    if not added_sources:
        return 0
    attrs_path = store_path / ".zattrs"
    if not attrs_path.is_file():
        return 0
    with open(attrs_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    available = set(payload.get("available_sources", []))
    updated = available | added_sources
    if updated == available:
        return 0
    payload["available_sources"] = sorted(updated)
    if apply:
        _atomic_write_text(attrs_path, _json_text(payload))
    return 1


def _rewrite_manifest(
    manifest_path: Path,
    additions: dict[Any, set[str]],
    key_fields: tuple[str, ...],
    *,
    apply: bool,
) -> int:
    if not additions:
        return 0
    rows = read_jsonl(manifest_path)
    updated_rows = 0
    for row in rows:
        key = tuple(int(row[field]) for field in key_fields)
        added = additions.get(key if len(key_fields) > 1 else key[0])
        if not added:
            continue
        present = set(row.get("present_sources", []))
        missing = set(row.get("missing_sources", []))
        new_present = sorted(present | added)
        new_missing = sorted(missing - added)
        if new_present == row.get("present_sources") and new_missing == row.get("missing_sources", []):
            continue
        row["present_sources"] = new_present
        if "missing_sources" in row:
            row["missing_sources"] = new_missing
        updated_rows += 1
    if apply and updated_rows:
        text = "".join(_jsonl_text(row) for row in rows)
        _atomic_write_text(manifest_path, text)
    return updated_rows


def main() -> int:
    args = parse_args()
    root = args.eump_root.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    csv_root = args.csv_root.expanduser().resolve()
    sources = [name.strip() for name in args.sources.split(",") if name.strip()]
    if not sources:
        raise SystemExit("--sources must list at least one source name")
    unsupported = [name for name in sources if name not in SUPPORTED_SOURCES]
    if unsupported:
        raise SystemExit(
            "unsupported source(s): "
            + ", ".join(sorted(unsupported))
            + f"; supported: {','.join(SUPPORTED_SOURCES)}"
        )

    schema = load_eump_store_schema(root)
    known_sources = set(schema.get("sources", {}))
    unknown = [name for name in sources if name not in known_sources]
    if unknown:
        raise SystemExit("source(s) missing from schema.json: " + ", ".join(sorted(unknown)))

    scene_rows = read_jsonl(scenes_manifest_path(root))
    scene_year_rows = read_jsonl(scene_years_manifest_path(root))
    year_rows_by_key = {
        (int(row["scene_id"]), int(row["year"])): row for row in scene_year_rows
    }

    traffic_table: dict[int, dict[str, Any]] = {}
    traffic_csv_path = csv_root / "traffic.csv"
    if "Traffic" in sources:
        if not traffic_csv_path.exists():
            raise SystemExit(f"missing traffic table: {traffic_csv_path}")
        table = pd.read_csv(traffic_csv_path)
        if "ID" not in table.columns:
            raise SystemExit(f"{traffic_csv_path} must contain an ID column")
        table["ID"] = table["ID"].astype(int)
        traffic_table = {int(row["ID"]): row.to_dict() for _, row in table.iterrows()}

    scene_filter = None if args.scene_ids is None else {int(value) for value in args.scene_ids}
    spec_by_source = {name: schema["sources"][name] for name in sources}

    counts = {
        name: {"added": 0, "skipped": 0}
        for name in sources
    }
    missing_inputs = {"DEM": 0, "road_density": 0, "Traffic": 0}
    missing_year_stores = 0
    scene_additions: dict[int, set[str]] = {}
    year_additions: dict[tuple[int, int], set[str]] = {}
    attrs_updates = 0

    for row in scene_rows:
        scene_id = int(row["scene_id"])
        if scene_filter is not None and scene_id not in scene_filter:
            continue
        static_path = root / row["static_path"]
        if not static_path.exists():
            continue
        reference = reference_from_store(static_path, scene_id)

        static_added: set[str] = set()
        if "DEM" in sources:
            result = _dem_payload(scene_id, reference, spec_by_source["DEM"], raw_root)
            if result is None:
                missing_inputs["DEM"] += 1
            else:
                payload, _ = result
                status = _write_payload(
                    static_path, payload, apply=args.apply, overwrite=args.overwrite
                )
                if status == "added":
                    static_added.add("DEM")
                counts["DEM"][status if status != "missing_store" else "skipped"] += 1
        if static_added:
            scene_additions[scene_id] = set(static_added)
            attrs_updates += _update_root_attrs(static_path, static_added, apply=args.apply)

        scene_year_added: dict[int, set[str]] = {}

        if "road_density" in sources:
            payloads = _road_density_payloads(
                scene_id, reference, spec_by_source["road_density"], raw_root
            )
            if not payloads:
                missing_inputs["road_density"] += 1
            for year, payload in payloads.items():
                year_row = year_rows_by_key.get((scene_id, year))
                if year_row is None:
                    continue
                year_path = root / year_row["year_path"]
                status = _write_payload(
                    year_path, payload, apply=args.apply, overwrite=args.overwrite
                )
                if status == "added":
                    year_additions.setdefault((scene_id, year), set()).add("road_density")
                    scene_year_added.setdefault(year, set()).add("road_density")
                elif status == "missing_store":
                    missing_year_stores += 1
                counts["road_density"][status if status != "missing_store" else "skipped"] += 1

        if "Traffic" in sources:
            payloads = _traffic_payloads(
                scene_id,
                traffic_table.get(scene_id),
                spec_by_source["Traffic"],
                traffic_csv_path,
                raw_root,
            )
            if scene_id not in traffic_table:
                missing_inputs["Traffic"] += 1
            for year, payload in payloads.items():
                year_row = year_rows_by_key.get((scene_id, year))
                if year_row is None:
                    continue
                year_path = root / year_row["year_path"]
                status = _write_payload(
                    year_path, payload, apply=args.apply, overwrite=args.overwrite
                )
                if status == "added":
                    year_additions.setdefault((scene_id, year), set()).add("Traffic")
                    scene_year_added.setdefault(year, set()).add("Traffic")
                elif status == "missing_store":
                    missing_year_stores += 1
                counts["Traffic"][status if status != "missing_store" else "skipped"] += 1

        for year, added in scene_year_added.items():
            year_path = root / year_rows_by_key[(scene_id, year)]["year_path"]
            attrs_updates += _update_root_attrs(year_path, added, apply=args.apply)

    scenes_updated = _rewrite_manifest(
        scenes_manifest_path(root), scene_additions, ("scene_id",), apply=args.apply
    )
    scene_years_updated = _rewrite_manifest(
        scene_years_manifest_path(root), year_additions, ("scene_id", "year"), apply=args.apply
    )

    report = {
        "eump_root": str(root),
        "raw_root": str(raw_root),
        "csv_root": str(csv_root),
        "mode": "apply" if args.apply else "dry-run",
        "sources": sources,
        "counts": counts,
        "missing_inputs": missing_inputs,
        "missing_year_stores": missing_year_stores,
        "manifest_rows_updated": {
            SCENES_MANIFEST_FILENAME: scenes_updated,
            SCENE_YEARS_MANIFEST_FILENAME: scene_years_updated,
        },
        "attrs_updates": attrs_updates,
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))
    verb = "added" if args.apply else "would add"
    print(f"[add] {verb} sources: " + ", ".join(f"{name}={counts[name]['added']}" for name in sources))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
