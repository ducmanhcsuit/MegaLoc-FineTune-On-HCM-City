"""Encode val/test images with one model, then score them with scripts/evaluate_vpr.py.

Examples (from the repo root):
  python scripts/hcm_benchmark/extract.py --run megaloc --method megaloc
  python scripts/hcm_benchmark/extract.py --run cliquemining --method cliquemining
  python scripts/hcm_benchmark/extract.py --run anyloc_urban --method anyloc --domain urban
  python scripts/hcm_benchmark/extract.py --run anyloc_hcm --method anyloc --vocab outputs/hcm_benchmark/anyloc_vocab/c_centers.pt
  python scripts/hcm_benchmark/extract.py --run cliquemining_ft --method cliquemining --weights outputs/hcm_benchmark/finetune/cliquemining/best.pt

Outputs: outputs/hcm_benchmark/descriptors/<run>/<split>.npz and outputs/hcm_benchmark/eval/<run>/{val,test}/.
Existing descriptor files are reused, so a crashed run can simply be restarted.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import BENCH, ROOT, SPLITS, encode, load_model, manifest_path, read_split, save_npz


def evaluate(run: str, stage: str, label: str):
    out = BENCH / "eval" / run / stage
    cmd = [sys.executable, str(ROOT / "scripts" / "evaluate_vpr.py"),
           "--queries", str(manifest_path(f"{stage}_queries")),
           "--gallery", str(manifest_path(f"{stage}_database")),
           "--query-descriptors", str(BENCH / "descriptors" / run / f"{stage}_queries.npz"),
           "--gallery-descriptors", str(BENCH / "descriptors" / run / f"{stage}_database.npz"),
           "--output-dir", str(out), "--model", label, "--run-id", run, "--gallery-id", f"{stage}_database"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))["metrics"][0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="name of this benchmark row")
    p.add_argument("--method", required=True, choices=["megaloc", "cliquemining", "anyloc"])
    p.add_argument("--weights", type=Path, help="fine-tuned checkpoint (default: official weights)")
    p.add_argument("--domain", default="urban", help="AnyLoc released vocabulary")
    p.add_argument("--vocab", type=Path, help="AnyLoc cluster centres (overrides --domain)")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    out_dir = BENCH / "descriptors" / args.run
    todo = [s for s in args.splits if not (out_dir / f"{s}.npz").is_file()]
    if todo:
        model = load_model(args.method, args.weights, domain=args.domain, vocab=args.vocab)
        anyloc = args.method == "anyloc"
        bs = args.batch_size or (8 if anyloc else 32)
        for split in todo:
            df = read_split(split)
            t0 = time.time()
            # AnyLoc vectors are 49,152-D: store fp16 (normalised again by the scorer).
            desc = encode(model, df.image_path, batch_size=bs, num_workers=args.num_workers,
                          out_dtype=np.float16 if anyloc else np.float32, desc=f"{args.run}/{split}")
            save_npz(out_dir / f"{split}.npz", df.image_id, desc)
            print(f"{args.run}/{split}: {desc.shape} in {time.time() - t0:.0f}s", flush=True)
        del model

    info = {"run": args.run, "method": args.method, "weights": str(args.weights) if args.weights else None,
            "domain": None if args.method != "anyloc" or args.vocab else args.domain,
            "vocab": str(args.vocab) if args.vocab else None}
    (out_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    stages = {s.split("_")[0] for s in args.splits}
    for stage in sorted(stages, reverse=True):  # val, then test
        if all((out_dir / f"{stage}_{r}.npz").is_file() for r in ("queries", "database")):
            m = evaluate(args.run, stage, args.method)
            print(f"{args.run} [{stage}] R@1 {m['recall_at_1_25m_pct']:.1f} | R@5 {m['recall_at_5_25m_pct']:.1f}"
                  f" | R@10 {m['recall_at_10_25m_pct']:.1f} (25 m)", flush=True)


if __name__ == "__main__":
    main()
