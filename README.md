# HemoSight AI

Non-invasive anaemia detection from images of the eye's conjunctiva (inner lower eyelid).

## Dataset
*Application of Machine Learning in Detecting Iron Deficiency Anemia Using Conjunctiva Image Dataset from Ghana*
(Appiahene, Asare, Donkoh, 2022). Mendeley Data, DOI: [10.17632/nt7r8hv2pz.1](https://data.mendeley.com/datasets/nt7r8hv2pz/1), CC BY 4.0.

710 original images of children under 6 (426 anaemic, 284 non-anaemic), augmented to ~4,260.
Download and extract the images into `Data/anemiadata/` (the data is not stored in this repo).

## Pipeline
See [docs/PROGRESS.md](docs/PROGRESS.md) for a detailed explanation of each step.

| Step | Script | Status |
|------|--------|--------|
| 1. Data cleaning | `notebooks/01_cleaning.ipynb`, `src/01_clean.py` | done |
| 2. Preprocessing | `notebooks/02_preprocessing.ipynb` | done |
| 3. EDA | | todo |
| 4. Baseline model | | todo |
| 5. Algorithm selection | | todo |
| 6. Model training | | todo |
| 7. API (FastAPI) | | todo |
| 8. Dashboard (Streamlit) | | todo |

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/01_clean.py
```
