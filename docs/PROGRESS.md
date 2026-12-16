# HemoSight AI — Progress Report

Non-invasive anaemia detection from photos of the eye's **conjunctiva** (the pink inner part of the lower eyelid).
A pale conjunctiva is a classic clinical sign of anaemia. The goal is a model that says **anaemic / non-anaemic** from one photo.

| # | Stage | Status | Where |
|---|-------|--------|-------|
| 0 | Setup (data, environment, GitHub) | ✅ Done | `requirements.txt`, `.venv/` |
| 1 | Data cleaning | ✅ Done | `notebooks/01_cleaning.ipynb`, `src/01_clean.py` |
| 2 | Preprocessing | ✅ Done | `notebooks/02_preprocessing.ipynb`, `src/preprocessing.py` |
| 3 | EDA | ⏳ Next | |
| 4 | Baseline model | ⚪ To do | |
| 5 | Algorithm selection | ⚪ To do | |
| 6 | Model training | ⚪ To do | |
| 7 | API (FastAPI) | ⚪ To do | |
| 8 | Dashboard (Streamlit) | ⚪ To do | |

---

## 0. Setup

### The dataset
- **Source:** *Application of Machine Learning in Detecting Iron Deficiency Anemia Using Conjunctiva Image Dataset from Ghana* — Appiahene, Asare, Donkoh (2022), Mendeley Data, [DOI 10.17632/nt7r8hv2pz.1](https://data.mendeley.com/datasets/nt7r8hv2pz/1), licence CC BY 4.0.
- **Who:** children **under 6 years old**, photographed in 10 hospitals in Ghana.
- **Label:** decided from a laboratory **hemoglobin (Hb) blood test** → *anaemic* or *non-anaemic*.
- **Images:** the conjunctiva was already cut out of each photo (transparent background).
- **Size:** 710 original photos (426 anaemic, 284 non-anaemic), **augmented by the authors to ~4,260 files** (rotated / flipped copies).

### The environment
- Python 3.14 virtual environment in `.venv/` (packages in `requirements.txt`).
- **No GPU** on this machine → PyTorch CPU version; we will use small pretrained models.
- Jupyter kernel registered as **`.venv (HemoSight AI)`**.

---

## 1. Data cleaning — `notebooks/01_cleaning.ipynb` (step by step) / `src/01_clean.py` (the script it runs)

**Why:** a model trained on dirty data learns wrong things, and duplicated data gives fake (too high) scores.

### What we did
1. **Opened every file** to detect corrupted images → none found.
2. **Read the label from the file name** (`Anemic-…` / `Non-Anemic-…`).
3. **Gave every image a `group_id`** = the original photo it comes from
   (`Anemic-061 (8).png`, `Anemic-061 - Copy.png` → `Anemic-061`). Fixed messy names like `Anemic-145png`.
4. **Removed exact duplicates** (byte-identical files, e.g. `- Copy`).
5. **Found hidden duplicates**: the same photo saved under two different IDs, even rotated/flipped, using a
   *perceptual hash* (a fingerprint of how an image looks). Those groups were merged.
6. **Checked label conflicts** (same image labelled both ways) → none.

### A mistake we caught
The first run treated "very similar" fingerprints as duplicates. It wrongly linked **different** photos — even anaemic with non-anaemic —
because all conjunctivas are similar red crescents. After **looking at the images**, we kept only *identical* fingerprints.
**Lesson: always look at your data, not only at numbers.**

### Result
| | Before | After |
|---|---|---|
| Files | 4,262 | **2,015 unique images** |
| Anaemic | 2,558 | 1,126 images (289 groups) |
| Non-anaemic | 1,704 | 889 images (221 groups) |
| Groups (original photos) | — | **510** |
| Corrupted / label conflicts | — | 0 / 0 |

Outputs: `Data/clean/images/`, `metadata.csv`, `removed.csv` (every removed file + reason), `cleaning_report.txt`.

### Important finding: we really have ~510 distinct photos
Almost every group contains exactly **4 unique images**, and they share the same rotation/flip-invariant fingerprint:
they are rotations/flips of **one** photo. So the dataset holds about **510 distinct photos**, not the 710 stated on the dataset page.
For deep learning this is small → we will rely on **transfer learning** (pretrained models) and honest **group-based** evaluation.

---

## 2. Preprocessing — `notebooks/02_preprocessing.ipynb`

**Why:** models need every image in the same format, and a correct train/test split is what makes the final score trustworthy.

| Problem | What we did | Why |
|---|---|---|
| Images are RGBA (transparent background, ~73% of each image) | Converted to RGB on a **black** background | Hidden pixels were already black; a white background could blend with **pale** (anaemic) tissue |
| 974 different sizes (longest side 58–513 px) | **Padded to a square**, then resized to **224×224** | Stretching would distort the thin crescent shape; 224 is the standard input of pretrained CNNs |
| Copies of the same photo | **Split by group**: 70% train / 15% val / 15% test, stratified by label | Prevents **data leakage** (testing on photos the model has already seen) |
| Slight class imbalance (56% / 44%) | **Class weights**: anaemic 0.90, non-anaemic 1.13 | Mistakes on the smaller class count more |
| Pretrained models expect normalized input | **ImageNet mean/std** normalization | Same values the pretrained models were trained with |
| Few images, risk of memorising | **Augmentation on train only**: flips, rotation, small zoom, mild brightness | **No hue/saturation change**: colour is the medical signal |

### The split
| Split | Anaemic | Non-anaemic | Total | Groups |
|---|---|---|---|---|
| Train | 785 | 625 | 1,410 | 357 |
| Validation | 170 | 132 | 302 | 76 |
| Test | 171 | 132 | 303 | 77 |

✅ Automatic checks confirm **no group and no identical photo** appear in two splits.

- **Train**: the model learns from it.
- **Validation**: to compare models and tune settings.
- **Test**: used **only once, at the end**, for the final score.

### Shared code
`src/preprocessing.py` holds the preprocessing functions. The **API (Step 7) will reuse exactly the same function**,
so a new photo is prepared exactly like the training images.

Outputs: `Data/processed/{train,val,test}/{anemic,non_anemic}/` (224×224 PNG), `splits.csv`, `preprocess_summary.json`.

### Observation for the next step
Looking at the processed images, anaemic conjunctivas are **not always visibly paler** — lighting and camera colour vary a lot
(some images look orange). EDA should check how well colour really separates the two classes.

---

## How to run everything
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name hemosight --display-name ".venv (HemoSight AI)"

# put the Mendeley images in Data/anemiadata/, then:
# Step 1: open notebooks/01_cleaning.ipynb      (or: .venv/bin/python src/01_clean.py)
# Step 2: open notebooks/02_preprocessing.ipynb
# In VS Code: choose the kernel ".venv (HemoSight AI)", then Run All
```
