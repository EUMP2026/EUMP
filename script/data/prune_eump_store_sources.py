#!/usr/bin/env python3
"""Remove persisted sources from a copied EUMP processed scene store.

The intended workflow uses a hard-link copy, so the training store is never
modified::

    cp -al data/processed_v2 data/processed_v2_release
    python script/data/prune_eump_store_sources.py \\
        --eump-root data/processed_v2_release \\
        --sources GHG_mean,GHG_emission --dry-run
    python script/data/prune_eump_store_sources.py \\
        --eump-root data/processed_v2_release \\
        --sources GHG_mean,GHG_emission --apply

Manifest and statistics JSON files are rewritten through a temporary file and
an atomic rename, so hard-linked inodes shared with the original store are
never opened for writing. Zarr source groups are unlinked from the copy only;
the original store keeps its directory entries and hard links.

Without ``--apply`` the script reports what would be removed and changes
nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable

SCENES_MANIFEST_FILENAME = "scenes.jsonl"
SCENE_YEARS_MANIFEST_FILENAME = "scene_years.jsonl"
SCHEMA_FILENAME = "schema.json"
PREPROCESSING_FILENAME = "preprocessing_v1.json"
NORMALIZATION_FILENAME = "normalization_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove persisted sources from a copied EUMP processed scene store "
            "(manifest entries plus zarr groups)."
        )
    )
    parser.add_argument(
        "--eump-root",
        type=Path,
        required=True,
        help="Scene-store root to prune, normally a hard-link copy of data/processed_v2.",
    )
    parser.add_argument(
        "--sources",
        required=True,
        help="Comma-separated schema source names to remove, e.g. GHG_mean,GHG_emission.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete the selected sources. Without this flag the run is a dry run.",
    )
    parser.add_argument(
        "--keep-schema-and-stats",
        action="store_true",
        help=(
            "Remove only the source data and manifest presence, keeping the schema and "
            "preprocessing/normalization entries. Use this to build a release store that "
            "excludes restricted sources but keeps their normalization statistics."
        ),
    )
    return parser.parse_args()


def _json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=True) + "\n"


def _jsonl_text(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=True) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".prune-tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _dispatch_write(path: Path, text: str, *, apply: bool) -> None:
    if apply:
        _atomic_write_text(path, text)


def _group_stats(path: Path) -> tuple[int, int]:
    file_count = 0
    byte_count = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            file_count += 1
            try:
                byte_count += os.path.getsize(file_path)
            except OSError:
                pass
    return file_count, byte_count


def _prune_root_attrs(store_path: Path, sources: set[str], *, apply: bool) -> int:
    """Drop sources from a zarr group's available_sources attribute.

    The attribute file is rewritten through a temporary file and an atomic
    rename so hard-linked copies never modify the original store's attrs.
    """

    attrs_path = store_path / ".zattrs"
    if not attrs_path.is_file():
        return 0
    with open(attrs_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    available = payload.get("available_sources")
    if not isinstance(available, list):
        return 0
    filtered = [name for name in available if name not in sources]
    if len(filtered) == len(available):
        return 0
    payload["available_sources"] = filtered
    if apply:
        _atomic_write_text(attrs_path, _json_text(payload))
    return 1


def _prune_manifest(
    manifest_path: Path,
    path_key: str,
    root: Path,
    sources: set[str],
    *,
    apply: bool,
) -> dict[str, Any]:
    """Drop sources from present_sources and delete their zarr groups."""

    removed_groups = {source: 0 for source in sorted(sources)}
    removed_files = 0
    removed_bytes = 0
    touched_rows = 0
    kept_rows = 0
    attrs_updated = 0
    tmp_path = manifest_path.with_name(manifest_path.name + ".prune-tmp")

    with open(manifest_path, encoding="utf-8") as source_handle:
        if apply:
            out_handle = open(tmp_path, "w", encoding="utf-8")
        else:
            out_handle = None
        try:
            for line in source_handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                store_path = row.get(path_key)
                present = row.get("present_sources")
                changed = False
                if present:
                    to_remove = [name for name in present if name in sources]
                    if to_remove:
                        for source in to_remove:
                            if store_path is not None:
                                group_path = root / store_path / source
                                if group_path.exists():
                                    file_count, byte_count = _group_stats(group_path)
                                    removed_groups[source] += 1
                                    removed_files += file_count
                                    removed_bytes += byte_count
                                    if apply:
                                        shutil.rmtree(group_path)
                        row["present_sources"] = [name for name in present if name not in sources]
                        changed = True
                if store_path is not None:
                    attrs_updated += _prune_root_attrs(root / store_path, sources, apply=apply)
                if changed:
                    touched_rows += 1
                else:
                    kept_rows += 1
                if out_handle is not None:
                    out_handle.write(_jsonl_text(row))
        finally:
            if out_handle is not None:
                out_handle.close()

    if apply:
        os.replace(tmp_path, manifest_path)

    return {
        "manifest": manifest_path.name,
        "removed_groups": {source: count for source, count in removed_groups.items() if count},
        "removed_files": removed_files,
        "removed_bytes": removed_bytes,
        "rows_updated": touched_rows,
        "rows_unchanged": kept_rows,
        "attrs_updated": attrs_updated,
    }


def _prune_json_sources(path: Path, sources: set[str], *, apply: bool, key: str) -> dict[str, Any]:
    payload = _load_json(path)
    container = payload.get(key)
    if not isinstance(container, dict):
        raise ValueError(f"{path} does not contain a {key!r} mapping")
    present = [source for source in sources if source in container]
    for source in present:
        del container[source]
    _dispatch_write(path, _json_text(payload), apply=apply)
    return {"file": path.name, "removed_entries": present}


def main() -> int:
    args = parse_args()
    root = args.eump_root.expanduser().resolve()
    sources = [name.strip() for name in args.sources.split(",") if name.strip()]
    if not sources:
        raise SystemExit("--sources must list at least one source name")

    manifest_dir = root / "manifest"
    schema_path = manifest_dir / SCHEMA_FILENAME
    if not schema_path.exists():
        raise SystemExit(f"missing schema file: {schema_path}")

    schema = _load_json(schema_path)
    known_sources = set(schema.get("sources", {}))
    unknown = [source for source in sources if source not in known_sources]
    if unknown:
        raise SystemExit(
            "requested source(s) not present in schema.json: " + ", ".join(sorted(unknown))
        )

    mode = "apply" if args.apply else "dry-run"
    print(f"[prune] root={root}")
    print(f"[prune] mode={mode} sources={','.join(sources)}")

    report: dict[str, Any] = {"eump_root": str(root), "mode": mode, "sources": sources}

    source_set = set(sources)
    report["scenes"] = _prune_manifest(
        manifest_dir / SCENES_MANIFEST_FILENAME,
        "static_path",
        root,
        source_set,
        apply=args.apply,
    )
    report["scene_years"] = _prune_manifest(
        manifest_dir / SCENE_YEARS_MANIFEST_FILENAME,
        "year_path",
        root,
        source_set,
        apply=args.apply,
    )

    if args.keep_schema_and_stats:
        report["schema"] = {"file": SCHEMA_FILENAME, "kept": True}
        report["preprocessing"] = {"file": PREPROCESSING_FILENAME, "kept": True}
        report["normalization"] = {"file": NORMALIZATION_FILENAME, "kept": True}
    else:
        _prune_json_sources(
            schema_path,
            source_set,
            apply=args.apply,
            key="sources",
        )
        report["schema"] = {"file": SCHEMA_FILENAME, "removed_entries": sorted(source_set)}

        stats_dir = manifest_dir / "stats"
        for filename, key, label in (
            (PREPROCESSING_FILENAME, "sources", "preprocessing"),
            (NORMALIZATION_FILENAME, "stats", "normalization"),
        ):
            stats_path = stats_dir / filename
            if stats_path.exists():
                report[label] = _prune_json_sources(
                    stats_path,
                    source_set,
                    apply=args.apply,
                    key=key,
                )

    total_groups = sum(
        sum(entry["removed_groups"].values()) for entry in (report["scenes"], report["scene_years"])
    )
    total_files = report["scenes"]["removed_files"] + report["scene_years"]["removed_files"]
    total_bytes = report["scenes"]["removed_bytes"] + report["scene_years"]["removed_bytes"]
    total_attrs = report["scenes"]["attrs_updated"] + report["scene_years"]["attrs_updated"]
    report["totals"] = {
        "groups": total_groups,
        "files": total_files,
        "bytes": total_bytes,
        "attrs_updated": total_attrs,
    }

    print(json.dumps(report, indent=2, ensure_ascii=True))
    verb = "removed" if args.apply else "would remove"
    print(
        f"[prune] {verb} {total_groups} source groups "
        f"({total_files} files, {total_bytes / (1024 ** 3):.2f} GiB logical); "
        f"attrs updates: {total_attrs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
