"""Prepare validation-only gallery and checkpoint comparisons for the Mapillary pilot."""

import csv
import io
import json
from itertools import combinations
from math import hypot
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "mapillary_hcm_vpr_v1"
OUTPUT = ROOT / "outputs"
ARCHIVE = OUTPUT / "megaloc-fine-tune.zip"
MAX_DISTANCE_M = 15
MAX_CAPTURE_GAP_DAYS = 365
SIMILAR_HEADING_DEG = 30
OPPOSING_HEADING_DEG = 135


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distance(a, b):
    return hypot(float(a["utm_e"]) - float(b["utm_e"]),
                 float(a["utm_n"]) - float(b["utm_n"]))


def heading_gap(a, b):
    return abs((float(a["heading"]) - float(b["heading"]) + 180) % 360 - 180)


def capture_gap(a, b):
    return abs(int(a["captured_at"]) - int(b["captured_at"])) / 86_400_000


def direction_galleries(gallery):
    # Use gallery metadata only. Each triplet is a nearby pair looking one way
    # and a reference looking the other way, all from different captures.
    matched = []
    for group in combinations(gallery, 3):
        if len({row["sequence_id"] for row in group}) != 3:
            continue
        pairs = list(combinations(group, 2))
        span_m = max(distance(a, b) for a, b in pairs)
        span_days = max(capture_gap(a, b) for a, b in pairs)
        if span_m > MAX_DISTANCE_M or span_days > MAX_CAPTURE_GAP_DAYS:
            continue
        heading_pairs = sorted(pairs, key=lambda pair: heading_gap(*pair))
        if heading_gap(*heading_pairs[0]) > SIMILAR_HEADING_DEG:
            continue
        if heading_gap(*heading_pairs[1]) < OPPOSING_HEADING_DEG:
            continue
        anchor, similar = sorted(heading_pairs[0], key=lambda row: row["image_id"])
        opposite = next(row for row in group if row is not anchor and row is not similar)
        matched.append((span_m, span_days, anchor["image_id"],
                        similar["image_id"], opposite["image_id"]))

    used = set()
    selected = []
    for span_m, span_days, anchor, similar, opposite in sorted(matched):
        ids = {anchor, similar, opposite}
        if used.isdisjoint(ids):
            used.update(ids)
            selected.append({
                "anchor_id": anchor,
                "similar_id": similar,
                "opposite_id": opposite,
                "max_pair_distance_m": round(span_m, 3),
                "max_capture_gap_days": round(span_days, 2),
            })
    if not selected:
        raise ValueError("Validation has no matching reference triplets.")

    output = OUTPUT / "pilot_direction"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "matched_triplets.csv", selected)
    for filename, excluded_key in (
        ("gallery_same_direction.csv", "opposite_id"),
        ("gallery_mixed_direction.csv", "similar_id"),
    ):
        excluded = {row[excluded_key] for row in selected}
        write_csv(output / filename, [row for row in gallery if row["image_id"] not in excluded])
    return {
        "matched_triplets": len(selected),
        "references_per_gallery": len(gallery) - len(selected),
        "max_pair_distance_m": MAX_DISTANCE_M,
        "max_capture_gap_days": MAX_CAPTURE_GAP_DAYS,
        "similar_heading_max_deg": SIMILAR_HEADING_DEG,
        "opposing_heading_min_deg": OPPOSING_HEADING_DEG,
    }


def checkpoint_manifests(queries, gallery):
    train = {row["image_id"]: row for row in read_csv(PILOT / "train_split.csv")}
    used_ids = set()
    with ZipFile(ARCHIVE) as archive:
        for role in ("train_split", "val_queries", "val_database"):
            content = archive.read(f"megaloc_vietnam/{role}.csv").decode("utf-8-sig")
            for row in csv.DictReader(io.StringIO(content)):
                used_ids.add(Path(row["image_path"]).stem)
    if used_ids - train.keys():
        raise ValueError("Some archived training or validation IDs cannot be joined to the pilot.")
    if any(row["image_id"] in used_ids for row in queries + gallery):
        raise ValueError("Archived checkpoint source images intersect pilot validation.")
    used_sequences = {train[image_id]["sequence_id"] for image_id in used_ids}
    clean_queries = [row for row in queries if row["sequence_id"] not in used_sequences]
    clean_gallery = [row for row in gallery if row["sequence_id"] not in used_sequences]
    output = OUTPUT / "pilot_checkpoint"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "queries.csv", clean_queries)
    write_csv(output / "gallery.csv", clean_gallery)
    return {
        "archived_train_and_checkpoint_selection_images": len(used_ids),
        "archived_train_and_checkpoint_selection_sequences": len(used_sequences),
        "queries_before": len(queries),
        "queries_after": len(clean_queries),
        "references_before": len(gallery),
        "references_after": len(clean_gallery),
    }


if __name__ == "__main__":
    queries = read_csv(PILOT / "val_queries.csv")
    gallery = read_csv(PILOT / "val_database.csv")
    for directory, metadata in (
        ("pilot_direction", direction_galleries(gallery)),
        ("pilot_checkpoint", checkpoint_manifests(queries, gallery)),
    ):
        content = json.dumps(metadata, indent=2) + "\n"
        (OUTPUT / directory / "design.json").write_text(content, encoding="utf-8")
        print(directory, content.strip())
