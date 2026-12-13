"""Score GPS-based VPR against CSV manifests and ID-keyed descriptor archives."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


RADII_M = (10, 25, 50)
RECALL_K = (1, 5, 10)
HEADING_GROUPS = ("lt30", "30_to_lt90", "ge90", "no_reference", "unknown_heading")


@dataclass(frozen=True)
class Manifest:
    image_ids: list[str]
    sequences: np.ndarray
    coordinates: np.ndarray
    headings: np.ndarray
    route_blocks: list[str]


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "sequence_id", "utm_e", "utm_n"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} requires columns: {', '.join(sorted(missing))}")
        image_ids = []
        sequences = []
        coordinates = []
        headings = []
        route_blocks = []
        seen = set()
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            sequence = (row.get("sequence_id") or "").strip()
            if not image_id or not sequence:
                raise ValueError(f"{path}:{reader.line_num} requires image_id and sequence_id")
            if image_id in seen:
                raise ValueError(f"{path}:{reader.line_num} duplicate image_id {image_id}")
            seen.add(image_id)
            try:
                coordinate = float(row["utm_e"]), float(row["utm_n"])
            except (TypeError, ValueError) as err:
                raise ValueError(f"{path}:{reader.line_num} requires numeric UTM coordinates") from err
            if not all(np.isfinite(coordinate)):
                raise ValueError(f"{path}:{reader.line_num} has nonfinite UTM coordinates")
            heading = (row.get("heading_deg") or row.get("heading") or "").strip()
            try:
                heading = float(heading)
            except ValueError:
                heading = np.nan
            image_ids.append(image_id)
            sequences.append(sequence)
            coordinates.append(coordinate)
            headings.append(heading if 0 <= heading <= 360 else np.nan)
            route_blocks.append((row.get("route_block") or "").strip())
    if not image_ids:
        raise ValueError(f"{path} has no images")
    return Manifest(image_ids, np.asarray(sequences), np.asarray(coordinates),
                    np.asarray(headings), route_blocks)


def load_descriptors(path, image_ids):
    with np.load(path, allow_pickle=False) as archive:
        if not {"image_ids", "descriptors"}.issubset(archive.files):
            raise ValueError(f"{path} requires arrays image_ids and descriptors")
        ids = archive["image_ids"]
        vectors = archive["descriptors"]
    if ids.ndim != 1 or ids.dtype.kind not in ("U", "S"):
        raise ValueError(f"{path}: image_ids must be a one-dimensional string array")
    if (vectors.ndim != 2 or vectors.shape[0] != len(ids) or not vectors.shape[1]
            or vectors.dtype.kind != "f"):
        raise ValueError(f"{path}: descriptors must have one floating-point row per image_id")
    id_to_row = {image_id: i for i, image_id in enumerate(ids.astype(str))}
    if len(id_to_row) != len(ids):
        raise ValueError(f"{path}: image_ids must be unique")
    missing = set(image_ids) - id_to_row.keys()
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} image IDs, e.g. {min(missing)}")
    matrix = np.asarray(vectors[[id_to_row[i] for i in image_ids]], dtype=np.float32, order="C")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError(f"{path} has a requested descriptor with zero or nonfinite norm")
    return matrix / norms


def candidates(queries, gallery, idx):
    eligible = gallery.sequences != queries.sequences[idx]
    displacement = gallery.coordinates - queries.coordinates[idx]
    distances = np.hypot(displacement[:, 0], displacement[:, 1])
    angles = np.abs((gallery.headings - queries.headings[idx] + 180) % 360 - 180)
    return eligible, distances, angles


def heading_group(eligible, distances, angles):
    near = eligible & (distances <= 25)
    known = near & np.isfinite(angles)
    if not near.any():
        return "no_reference", None, 0
    if not known.any():
        return "unknown_heading", None, 0
    minimum = float(angles[known].min())
    group = "lt30" if minimum < 30 else "30_to_lt90" if minimum < 90 else "ge90"
    return group, minimum, int(known.sum())


def evaluate(queries, gallery, heading_gallery, descriptors, chunk_size, run_fields):
    per_query = []
    rankings = []
    for start in range(0, len(queries.image_ids), chunk_size):
        end = min(start + chunk_size, len(queries.image_ids))
        scores = None if descriptors is None else descriptors[0][start:end] @ descriptors[1].T
        for idx in range(start, end):
            eligible, distances, angles = candidates(queries, gallery, idx)
            group, minimum_angle, known_heading_count = heading_group(
                eligible, distances, angles
            ) if heading_gallery is gallery else heading_group(
                *candidates(queries, heading_gallery, idx)
            )
            row = {
                **run_fields,
                "query_id": queries.image_ids[idx],
                "route_block": queries.route_blocks[idx],
                "heading_group": group,
                "heading_min_deg_25m": minimum_angle,
                "heading_known_references_25m": known_heading_count,
                "eligible_references": int(eligible.sum()),
            }
            for radius in RADII_M:
                row[f"references_{radius}m"] = int(np.count_nonzero(eligible & (distances <= radius)))
            if scores is not None:
                # Rank all legal candidates, with deterministic ties in gallery manifest order.
                legal = np.flatnonzero(eligible)
                similarity = scores[idx - start]
                ranked = legal[np.argsort(-similarity[legal], kind="stable")[:max(RECALL_K)]]
                row["top1_error_m"] = float(distances[ranked[0]]) if ranked.size else None
                for radius in RADII_M:
                    for k in RECALL_K:
                        row[f"hit_at_{k}_{radius}m"] = int(np.any(distances[ranked[:k]] <= radius))
                if not row["references_25m"]:
                    row["stage_25m"] = "missing_reference"
                elif not row["hit_at_10_25m"]:
                    row["stage_25m"] = "retrieval_miss"
                elif not row["hit_at_1_25m"]:
                    row["stage_25m"] = "ranking_error"
                else:
                    row["stage_25m"] = "top1_hit"
                for rank, ref_idx in enumerate(ranked, 1):
                    angle = angles[ref_idx]
                    rankings.append({
                        **run_fields,
                        "query_id": queries.image_ids[idx],
                        "reference_id": gallery.image_ids[ref_idx],
                        "rank": rank,
                        "cosine_similarity": float(similarity[ref_idx]),
                        "distance_m": float(distances[ref_idx]),
                        "heading_difference_deg": float(angle) if np.isfinite(angle) else None,
                    })
            per_query.append(row)
    return per_query, rankings


def summarize(rows, scored):
    groups = {"all": rows}
    groups.update({key: [r for r in rows if r["heading_group"] == key] for key in HEADING_GROUPS})
    by_group = []
    for group, subset in groups.items():
        n_queries = len(subset)
        details = {
            "heading_group": group,
            "n_queries": n_queries,
            "n_route_blocks": len({r["route_block"] for r in subset if r["route_block"]}),
        }
        for radius in RADII_M:
            n_covered = sum(r[f"references_{radius}m"] > 0 for r in subset)
            details[f"n_covered_{radius}m"] = n_covered
            details[f"coverage_{radius}m_pct"] = 100 * n_covered / n_queries if n_queries else None
            if scored:
                for k in RECALL_K:
                    hits = sum(r[f"hit_at_{k}_{radius}m"] for r in subset)
                    details[f"recall_at_{k}_{radius}m_pct"] = 100 * hits / n_queries if n_queries else None
                    details[f"conditional_recall_at_{k}_{radius}m_pct"] = (
                        100 * hits / n_covered if n_covered else None
                    )
        if scored:
            failures = Counter(r["stage_25m"] for r in subset)
            for stage in ("missing_reference", "retrieval_miss", "ranking_error", "top1_hit"):
                details[f"n_{stage}_25m"] = failures[stage]
            errors = [r["top1_error_m"] for r in subset if r["top1_error_m"] is not None]
            details["n_without_top1"] = n_queries - len(errors)
            details["top1_error_median_m"] = float(np.median(errors)) if errors else None
            details["top1_error_p90_m"] = float(np.percentile(errors, 90)) if errors else None
        by_group.append(details)
    return by_group


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True, help="query CSV manifest")
    parser.add_argument("--gallery", type=Path, required=True, help="reference CSV manifest")
    parser.add_argument("--heading-gallery", type=Path,
                        help="fixed reference CSV for heading groups in comparisons")
    parser.add_argument("--query-descriptors", type=Path, help="NPZ with image_ids and descriptors")
    parser.add_argument("--gallery-descriptors", type=Path, help="NPZ with image_ids and descriptors")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="", help="label for the model used to encode images")
    parser.add_argument("--gallery-id", default=None, help="label for the reference set")
    parser.add_argument("--run-id", default=None, help="label for the evaluation run")
    parser.add_argument("--chunk-size", type=int, default=64, help="queries per score matrix")
    args = parser.parse_args()
    if bool(args.query_descriptors) != bool(args.gallery_descriptors):
        parser.error("provide both descriptor archives, or omit both for metadata-only scoring")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    try:
        queries = read_manifest(args.queries)
        gallery = read_manifest(args.gallery)
        heading_gallery = read_manifest(args.heading_gallery) if args.heading_gallery else gallery
        for reference, path in ((gallery, args.gallery), (heading_gallery, args.heading_gallery)):
            if set(queries.image_ids).intersection(reference.image_ids):
                raise ValueError(f"{path}: query and reference share image IDs")
        descriptors = None
        if args.query_descriptors:
            descriptors = (
                load_descriptors(args.query_descriptors, queries.image_ids),
                load_descriptors(args.gallery_descriptors, gallery.image_ids),
            )
            if descriptors[0].shape[1] != descriptors[1].shape[1]:
                raise ValueError("query and gallery descriptor dimensions differ")
    except (OSError, ValueError) as err:
        parser.error(str(err))

    run_fields = {
        "run_id": args.run_id or args.output_dir.name,
        "gallery_id": args.gallery_id or args.gallery.stem,
        "model": args.model,
    }
    query_rows, ranked_rows = evaluate(
        queries, gallery, heading_gallery, descriptors, args.chunk_size, run_fields,
    )
    scored = descriptors is not None
    summary = [{**run_fields, **row} for row in summarize(query_rows, scored)]
    source_paths = {
        "queries": args.queries, "gallery": args.gallery,
        "heading_gallery": args.heading_gallery, "query_descriptors": args.query_descriptors,
        "gallery_descriptors": args.gallery_descriptors,
    }
    provenance = {
        **run_fields,
        "mode": "ranking" if scored else "metadata_only",
        "n_references": len(gallery.image_ids),
        "inputs": {key: {"path": str(path), "sha256": sha256(path)}
                   for key, path in source_paths.items() if path},
        "metrics": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "query_metrics.csv", query_rows, list(query_rows[0]))
    write_csv(args.output_dir / "summary.csv", summary, list(summary[0]))
    if scored:
        ranking_fields = [*run_fields, "query_id", "reference_id", "rank", "cosine_similarity",
                          "distance_m", "heading_difference_deg"]
        write_csv(args.output_dir / "rankings.csv", ranked_rows, ranking_fields)
    (args.output_dir / "summary.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary[0], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
