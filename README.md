Save this as **`README.md`** in the root of your `spotify_music_genre_classification/` folder (right next to `.gitignore` and `requirements.txt`):

```markdown
# Spotify Music Genre Classification

Data preprocessing pipeline and machine learning classification project for the **Principles of Artificial Intelligence** assignment at UniKL MIIT.

The project predicts music genres across 10 classes strictly from Spotify audio features (`music_genre.csv`).

---

## Project Structure

```text
spotify_music_genre_classification/
├── dataset/
│   └── music_genre.csv             # Raw dataset (50,005 rows x 18 columns)
├── notebook/
│   ├── part1_preprocessing.ipynb   # Main Part 1 notebook (imports + function calls only)
│   └── preprocessing.py            # Modular preprocessing helper functions
├── output/
│   └── music_genre_cleaned.csv     # Cleaned, encoded & scaled dataset ready for Part 2
├── .gitignore
├── requirements.txt
└── README.md

```

---

## Dataset Summary

* **Source:** [Prediction of music genre on Kaggle](https://www.kaggle.com/datasets/vicsuperman/prediction-of-music-genre)
* **Target column:** `music_genre` (10 balanced genres: Alternative, Anime, Blues, Classical, Country, Electronic, Hip-Hop, Jazz, Rap, Rock)
* **Data quirks handled:**
* 5 completely empty rows (`NaN` across all columns)
* Disguised missing values: `'?'` in `tempo`, `-1.0` in `duration_ms`, and `"empty_field"` in `artist_name`
* 1 duplicate feature row exposed after dropping identifier columns (`Moby - Sunspot`)



---

## Setup & Installation

1. **Clone the repository**
```bash
git clone [https://github.com/sirdurden/spotify_music_genre_classification.git](https://github.com/sirdurden/spotify_music_genre_classification.git)
cd spotify_music_genre_classification

```


2. **Install dependencies**
```bash
pip install -r requirements.txt

```



---

## How to Run (Part 1: Data Preprocessing)

1. Open the folder in **VS Code**.
2. Open `notebook/part1_preprocessing.ipynb` and select your Python kernel.
3. Run all cells from top to bottom.
4. The cleaned dataset will be exported to `output/music_genre_cleaned.csv`.

### Pipeline Overview

1. **Setup & Exploration** — Load raw data, inspect types/missing values, and check duplicates.
2. **Data Cleaning** — Drop the 5 empty rows, drop non-predictive columns (`instance_id`, `artist_name`, `track_name`, `obtained_date`), and remove the 1 duplicate feature row.
3. **Imputation** — Replace `-1.0` in `duration_ms` and `'?'` in `tempo` with `NaN`, convert types, and fill missing numeric values using the **median**.
4. **Encoding** — One-hot encode `key`, binary encode `mode` (`Major=1`, `Minor=0`), and label-encode `music_genre` (`0`–`9`).
5. **Normalization** — Standardize continuous numerical features with `StandardScaler`.

---

## Part 2: Modelling (Next Step)

Using `output/music_genre_cleaned.csv`:

* Split into training, validation, and testing sets.
* Train 3 classification algorithms from the syllabus.
* Evaluate each model with **Accuracy**, **Precision**, and a **Confusion Matrix**.

```

Once you save it, push it to GitHub with:
```bash
git add README.md
git commit -m "Add README documentation"
git push

```
