"""Adapt AnyLoc to HCM: build its VLAD vocabulary (32 cluster centres) from HCM *train* images.

AnyLoc has no trainable weights: its published way to specialise to a domain is the VLAD vocabulary
(the released 'urban' centres come from Pitts30k, St Lucia and Oxford database images). Here the
same pipeline - DINOv2 ViT-G/14, layer 31, value facet, cosine k-means with fast_pytorch_kmeans -
runs on images from train_split.csv only, so val/test stay unseen.

Differences from the official script, both forced by 8 GB of VRAM:
* one image from each of --images randomly chosen train places (not whole databases);
* --patches random patch descriptors per image instead of all 529.

--source val_database / test_database builds AnyLoc's *map-specific* vocabulary instead: k-means on
the (unlabelled) reference images of that split, as the AnyLoc paper does for its per-dataset
vocabularies. No labels or query images are used.

Examples:
  python scripts/hcm_benchmark/anyloc_vocab.py --images 3000 --patches 128
  python scripts/hcm_benchmark/anyloc_vocab.py --source test_database --patches 128 --out outputs/hcm_benchmark/anyloc_vocab_test_db
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import BENCH, DATA, ImageListDataset, eval_transform, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="train", choices=["train", "val_database", "test_database"])
    p.add_argument("--images", type=int, default=3000, help="train places to sample (--source train)")
    p.add_argument("--patches", type=int, default=128)
    p.add_argument("--clusters", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(BENCH / "anyloc_vocab"))
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if args.source == "train":
        train = pd.read_csv(DATA / "train_split.csv")
        places = rng.choice(train.place_id.unique(), size=args.images, replace=False)
        chosen = (train[train.place_id.isin(places)].groupby("place_id").sample(1, random_state=args.seed)
                  .reset_index(drop=True))
    else:
        chosen = pd.read_csv(DATA / f"{args.source}.csv")  # every reference image of the map
    chosen[["image_path", "place_id"]].to_csv(out / "vocab_images.csv", index=False)

    model = load_model("anyloc", domain="urban")  # vocabulary is replaced below; only the extractor is used
    loader = torch.utils.data.DataLoader(ImageListDataset(chosen.image_path, eval_transform()), batch_size=8,
                                         num_workers=4)
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for images, _ in loader:
            f = model.patch_features(images.cuda(non_blocking=True))  # [B, 529, 1536]
            keep = torch.stack([torch.randperm(f.shape[1], device=f.device)[: args.patches] for _ in range(len(f))])
            feats.append(torch.gather(f, 1, keep[..., None].expand(-1, -1, f.shape[2])).half().cpu())
    feats = torch.cat(feats).flatten(0, 1)
    print(f"{len(chosen)} images -> {tuple(feats.shape)} patch descriptors in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()

    import fast_pytorch_kmeans as fpk
    import torch.nn.functional as F

    t0 = time.time()
    x = F.normalize(feats.cuda().float())  # same as VLAD.fit: normalise, then cosine k-means
    kmeans = fpk.KMeans(args.clusters, mode="cosine")
    kmeans.fit(x)
    centres = kmeans.centroids.float().cpu()
    torch.save(centres, out / "c_centers.pt")
    sizes = torch.bincount(kmeans.predict(x).cpu(), minlength=args.clusters).tolist()
    (out / "vocab.json").write_text(json.dumps({**vars(args), "n_descriptors": int(len(x)),
                                                 "cluster_sizes": sizes}, indent=2), encoding="utf-8")
    print(f"k-means {args.clusters} clusters in {time.time() - t0:.0f}s, sizes min {min(sizes)} max {max(sizes)}")


if __name__ == "__main__":
    main()
