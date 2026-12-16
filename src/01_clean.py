"""
HemoSight AI - Step 1: Data Cleaning
====================================
Reads the raw conjunctiva images (never modifies them) and produces:

  Data/clean/images/<label>/<file>.png   cleaned copy of every kept image
  Data/clean/metadata.csv                one row per kept image
  Data/clean/removed.csv                 every removed image and WHY
  Data/clean/cleaning_report.txt         summary numbers

What "cleaning" means here:
  1. Check every file opens (corrupted files are removed).
  2. Read the label from the file name (Anemic / Non-Anemic).
  3. Build a GROUP ID = the original photo the file came from
     ("Anemic-061 (8).png" and "Anemic-061 - Copy.png" -> "Anemic-061").
     Later we split train/test by group, to avoid data leakage.
  4. Remove EXACT duplicates (byte-identical files, e.g. "- Copy").
  5. Find NEAR duplicates across groups (same photo rotated/flipped but
     filed under another ID) with a rotation/flip-invariant perceptual hash,
     and merge those groups so they can never end up on both sides of a split.
  6. Flag label conflicts (identical image labelled both ways).

Run:  .venv/bin/python src/01_clean.py
"""

import hashlib
import re
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Data" / "anemiadata"
OUT_DIR = ROOT / "Data" / "clean"
# Max Hamming distance (out of 64 bits) to call two images "the same photo".
# Checked visually: distance 0 = same photo under another ID (e.g. Anemic-001FV / Anemic-001RA);
# distance >= 2 already matches DIFFERENT photos (all conjunctivas are similar red crescents),
# including anemic vs non-anemic pairs. So only exact hash matches are merged.
NEAR_DUP_DISTANCE = 0


# ---------- helpers ----------------------------------------------------------
def label_from_name(name: str) -> str | None:
    low = name.lower()
    if low.startswith("non-anemic") or low.startswith("non-anaemic"):
        return "non_anemic"
    if low.startswith("anemic") or low.startswith("anaemic"):
        return "anemic"
    return None


def group_from_name(name: str) -> str:
    """'Anemic-196 (3) - Copy.png' -> 'Anemic-196';  'Anemic-145png (2).png' -> 'Anemic-145'."""
    stem = name[:-4] if name.lower().endswith(".png") else name
    stem = re.sub(r"( - Copy)|( \(\d+\))", "", stem)      # drop " (n)" and " - Copy" (any order/repeats)
    stem = re.sub(r"png$", "", stem, flags=re.I)           # 'Anemic-145png' -> 'Anemic-145'
    return stem.strip()


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dihedral_hash(img: Image.Image) -> imagehash.ImageHash:
    """Perceptual hash that is the same for all 8 rotations/flips of an image.
    We hash every 90-degree rotation and mirror, and keep the smallest."""
    rgb = img.convert("RGB")
    variants = []
    for base in (rgb, ImageOps.mirror(rgb)):
        for angle in (0, 90, 180, 270):
            variants.append(imagehash.phash(base.rotate(angle, expand=True)))
    return min(variants, key=lambda h: str(h))


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# ---------- 1-3. inventory ---------------------------------------------------
def build_inventory() -> tuple[pd.DataFrame, list[dict]]:
    rows, removed = [], []
    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        label = label_from_name(name)
        if label is None:
            removed.append({"file": name, "reason": "unknown label in file name"})
            continue
        try:
            with Image.open(path) as im:
                im.verify()                      # detects truncated/corrupted files
            with Image.open(path) as im:
                im.load()
                width, height, mode = im.width, im.height, im.mode
                phash = dihedral_hash(im)
        except Exception as exc:  # noqa: BLE001
            removed.append({"file": name, "reason": f"corrupted: {exc}"})
            continue
        if width < 10 or height < 10:
            removed.append({"file": name, "reason": f"too small ({width}x{height})"})
            continue
        rows.append({
            "file": name, "label": label, "name_group": group_from_name(name),
            "width": width, "height": height, "mode": mode,
            "md5": md5(path), "phash": phash,
        })
    return pd.DataFrame(rows), removed


# ---------- main -------------------------------------------------------------
def main():
    print(f"Reading raw images from {RAW_DIR}")
    df, removed = build_inventory()
    n_raw = len(df) + len(removed)
    print(f"  {n_raw} files found, {len(df)} readable")

    # 6. label conflicts: same bytes, different labels
    conflicts = df.groupby("md5")["label"].nunique()
    conflict_md5 = set(conflicts[conflicts > 1].index)
    for _, r in df[df.md5.isin(conflict_md5)].iterrows():
        removed.append({"file": r.file, "reason": "label conflict (identical image labelled both ways)"})
    df = df[~df.md5.isin(conflict_md5)]

    # 4. exact duplicates: keep the first file of each md5
    df = df.sort_values("file")
    dup_mask = df.duplicated("md5", keep="first")
    keeper = df.drop_duplicates("md5").set_index("md5")["file"]
    for _, r in df[dup_mask].iterrows():
        removed.append({"file": r.file, "reason": f"exact duplicate of '{keeper[r.md5]}'"})
    df = df[~dup_mask].copy()
    print(f"  {dup_mask.sum()} exact duplicates removed, {len(conflict_md5)} conflicting hashes")

    # 5. near duplicates across groups -> merge groups (union-find)
    uf = UnionFind()
    for g in df.name_group.unique():
        uf.find(g)
    hashes = list(zip(df.name_group, df.label, df.phash))
    near_pairs, near_label_mismatch = 0, 0
    for i in range(len(hashes)):
        gi, li, hi = hashes[i]
        for j in range(i + 1, len(hashes)):
            gj, lj, hj = hashes[j]
            if gi == gj:
                continue
            if hi - hj <= NEAR_DUP_DISTANCE:
                near_pairs += 1
                if li != lj:
                    near_label_mismatch += 1
                else:
                    uf.union(gi, gj)
    df["group_id"] = df.name_group.map(uf.find)
    merged = df.name_group.nunique() - df.group_id.nunique()
    print(f"  {near_pairs} near-duplicate pairs across IDs -> {merged} groups merged "
          f"({near_label_mismatch} pairs had different labels, left unmerged and reported)")

    # write clean copy
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for label in df.label.unique():
        (OUT_DIR / "images" / label).mkdir(parents=True, exist_ok=True)
    for _, r in df.iterrows():
        shutil.copy2(RAW_DIR / r.file, OUT_DIR / "images" / r.label / r.file)
    df["path"] = "images/" + df.label + "/" + df.file
    df["phash"] = df.phash.astype(str)
    df[["path", "file", "label", "group_id", "name_group", "width", "height", "mode", "md5", "phash"]] \
        .to_csv(OUT_DIR / "metadata.csv", index=False)
    pd.DataFrame(removed).to_csv(OUT_DIR / "removed.csv", index=False)

    # report
    per_label = df.groupby("label").agg(images=("file", "size"), groups=("group_id", "nunique"))
    imgs_per_group = df.groupby("group_id").size()
    reasons = pd.Series([r["reason"].split(" of ")[0].split(":")[0] for r in removed]).value_counts()
    report = [
        "HemoSight AI - Cleaning report",
        "=" * 40,
        f"Raw files:                {n_raw}",
        f"Removed:                  {len(removed)}",
        *[f"   - {k}: {v}" for k, v in reasons.items()],
        f"Kept (unique images):     {len(df)}",
        f"Groups (original photos/patients): {df.group_id.nunique()}",
        f"Groups merged by near-duplicate check: {merged}",
        f"Near-dup pairs with DIFFERENT labels (check manually): {near_label_mismatch}",
        "",
        "Per class:",
        per_label.to_string(),
        "",
        f"Images per group: min={imgs_per_group.min()} median={imgs_per_group.median():.0f} max={imgs_per_group.max()}",
        f"Image modes: {df['mode'].value_counts().to_dict()}",
        f"Width  range: {df.width.min()}-{df.width.max()}  |  Height range: {df.height.min()}-{df.height.max()}",
    ]
    (OUT_DIR / "cleaning_report.txt").write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
