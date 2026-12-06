# Indonesian Sentiment Lexicon Builder

Build an Indonesian sentiment lexicon from Google Play Store reviews using weak supervision (star ratings) and log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).

## Files

- `crawl_reviews.py` — Crawls Google Play Store reviews and ratings into a CSV file.
- `build_lexicon.py` — Preprocesses reviews, computes statistically significant word sentiment scores, exports the lexicon CSV, and evaluates it on a held-out 20% test split.
- `requirements.txt` — Python dependencies (`google-play-scraper`, `pandas`, `numpy`, `scikit-learn`).
- `reviews_shopee_balanced.csv` — Sample crawled review dataset.
- `sentiment_lexicon_balanced.csv` — Sample generated sentiment lexicon.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Crawl Google Play Store Reviews

```bash
# Fetch the newest 3,000 reviews (default)
python crawl_reviews.py com.gojek.app

# Fetch up to 5,000 reviews
python crawl_reviews.py com.gojek.app --max 5000

# Balanced sampling: N reviews per star rating (1 to 5)
python crawl_reviews.py com.shopee.id --per-score 1000 --out reviews_shopee_balanced.csv
```

Options for `crawl_reviews.py`:
- `app_id`: Google Play Store app ID (e.g. `com.gojek.app`).
- `--lang`: Review language code (default: `id`).
- `--country`: Store country code (default: `id`).
- `--max`: Maximum total reviews when `--per-score` is not set (default: `3000`).
- `--per-score`: If greater than `0`, fetch `N` reviews for each star rating `1`–`5`.
- `--sort`: Sort order, `newest` or `relevant` (default: `newest`).
- `--out`: Output CSV filename (default: `reviews_<app_id>.csv`).

### 2. Build & Evaluate the Sentiment Lexicon

```bash
python build_lexicon.py reviews_shopee_balanced.csv --out sentiment_lexicon_balanced.csv
```

Options for `build_lexicon.py`:
- `csv`: Input CSV produced by `crawl_reviews.py` (must contain `content` and `score` columns).
- `--min-freq`: Minimum document frequency across positive and negative reviews (default: `5`).
- `--z`: Minimum `|z-score|` threshold for statistical significance (default: `1.96`).
- `--out`: Output lexicon CSV path (default: `sentiment_lexicon.csv`).

## How It Works

1. **Weak Labeling**: Reviews with `score >= 4` are labeled `positif`, `score <= 2` are labeled `negatif`, and `score == 3` are discarded.
2. **Preprocessing (`tokenize`)**:
   - Lowercases text, strips URLs, non-letter characters, and repeated characters (3+ consecutive identical chars collapsed to 1).
   - Normalizes Indonesian slang via `SLANG` and negation words via `NEGATORS` (binding `tidak` with the following non-stopword token as `tidak_<word>`).
   - Filters out stopwords defined in `STOPWORDS` and single-character tokens.
3. **Lexicon Scoring (`build_lexicon`)**:
   - Splits data 80/20 (stratified) into train and test sets.
   - Counts document frequency per word on the training split and computes log-odds ratio (`log_odds`) with an informative Dirichlet prior (`alpha_prior = 1.0`) and `z_score`.
   - Keeps words with `|z_score| >= --z` and scales `log_odds` to `[-5, +5]` (`score`), assigning `polarity` (`positif` or `negatif`).
4. **Evaluation**: Sums lexicon `score` values per review on the 20% test split (`score > 0` → `positif`, otherwise `negatif`) and prints a `classification_report`.

## Output Format

The generated CSV contains the following columns:

| Column | Description |
| --- | --- |
| `word` | Normalized token (or `tidak_<word>` bigram) |
| `log_odds` | Raw log-odds ratio with informative Dirichlet prior |
| `z_score` | Significance z-score of the log-odds difference |
| `pos_df` | Document frequency in positive training reviews |
| `neg_df` | Document frequency in negative training reviews |
| `score` | Normalized sentiment score in `[-5, +5]` |
| `polarity` | `positif` or `negatif` |
