"""Step 1 - data curation for Right-Ripe.

Reads raw smartphone photos whose filenames encode the label, e.g.
  underripeBanana12.jpg, ripeOrange3.jpg, overripeBanana1.jpg, spoiledOrange2.jpg
and writes:
  data/cache/<name>.jpg   EXIF-oriented copy, short side resized to 320 px
  data/manifest.csv       filename, fruit, label, label_idx, fold (stratified 5-fold)

Usage: python src/prepare_data.py <raw_photo_dir> [--out data]
"""
import argparse, csv, os, re, glob, random
from collections import defaultdict
from PIL import Image, ImageOps

try:  # allow iPhone HEIC photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

CLASSES = ["underripe", "ripe", "overripe", "spoiled"]  # ordinal order
PATTERN = re.compile(r"^(underripe|ripe|overripe|spoiled)(banana|orange)(\d+)$", re.I)
SHORT_SIDE = 320
N_FOLDS = 5
SEED = 441


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    cache = os.path.join(args.out, "cache")
    os.makedirs(cache, exist_ok=True)

    rows, skipped = [], []
    files = sorted(f for f in glob.glob(os.path.join(args.raw_dir, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".heic", ".webp")))
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = PATTERN.match(stem)
        if not m:
            skipped.append(f); continue
        label, fruit = m.group(1).lower(), m.group(2).lower()
        raw = Image.open(f)
        exif = raw.getexif()
        taken = exif.get_ifd(0x8769).get(36867) or exif.get(306) or "unknown"
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        s = SHORT_SIDE / min(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        name = f"{label}_{fruit}_{m.group(3)}.jpg"
        im.save(os.path.join(cache, name), quality=92)
        # shooting session = capture date (each date was one trip / one location)
        session = taken.split(" ")[0].replace(":", "-") if taken != "unknown" else "unknown"
        rows.append(dict(filename=name, source=os.path.basename(f), fruit=fruit,
                         label=label, label_idx=CLASSES.index(label),
                         taken=taken, session=session))

    # stratified folds on (fruit, label) so every fold sees both fruits
    groups = defaultdict(list)
    for r in rows:
        groups[(r["fruit"], r["label"])].append(r)
    rng = random.Random(SEED)
    for g in groups.values():
        rng.shuffle(g)
        offset = rng.randrange(N_FOLDS)
        for i, r in enumerate(g):
            r["fold"] = (i + offset) % N_FOLDS

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"{len(rows)} images written, {len(skipped)} skipped (name not matching pattern)")
    for s in skipped:
        print("  skipped:", s)
    counts = defaultdict(int)
    for r in rows:
        counts[(r["fruit"], r["label"])] += 1
    for k in sorted(counts):
        print(f"  {k[0]:7s} {k[1]:10s} {counts[k]}")


if __name__ == "__main__":
    main()
