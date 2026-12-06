"""
Crawl review + rating Google Play Store.

Contoh:
    python crawl_reviews.py com.gojek.app
    python crawl_reviews.py com.gojek.app --max 5000
    python crawl_reviews.py com.gojek.app --per-score 1000   # seimbang: 1000 review per bintang
"""
import argparse
import time

import pandas as pd
from google_play_scraper import Sort, reviews

SORT_MAP = {
    "newest": Sort.NEWEST,
    "relevant": Sort.MOST_RELEVANT,
}

KEEP_COLS = [
    "reviewId", "userName", "content", "score", "thumbsUpCount",
    "reviewCreatedVersion", "at", "replyContent", "repliedAt", "appVersion",
]


def crawl(app_id, lang, country, limit, sort, score=None, batch=200, sleep=1.0):
    """Ambil sampai `limit` review (opsional hanya untuk bintang `score`)."""
    rows, token = [], None
    while len(rows) < limit:
        count = min(batch, limit - len(rows))
        try:
            result, token = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=SORT_MAP[sort],
                count=count,
                filter_score_with=score,
                continuation_token=token,
            )
        except Exception as e:  # koneksi putus / rate limit
            print(f"  ! error: {e} -> berhenti, data yang sudah ada tetap disimpan")
            break
        if not result:
            break
        rows.extend(result)
        label = f"bintang {score}" if score else "semua bintang"
        print(f"  [{label}] terkumpul {len(rows)}/{limit}")
        if token is None:
            break
        time.sleep(sleep)
    return rows


def main():
    p = argparse.ArgumentParser(description="Crawler review Google Play Store")
    p.add_argument("app_id", help="App ID, mis. com.gojek.app")
    p.add_argument("--lang", default="id", help="bahasa review (default: id)")
    p.add_argument("--country", default="id", help="negara store (default: id)")
    p.add_argument("--max", type=int, default=3000, help="jumlah maksimum review (default: 3000)")
    p.add_argument("--per-score", type=int, default=0,
                   help="jika diisi, ambil N review untuk TIAP bintang 1-5 (dataset seimbang)")
    p.add_argument("--sort", choices=list(SORT_MAP), default="newest")
    p.add_argument("--out", default=None, help="nama file CSV output")
    args = p.parse_args()

    print(f"Crawling app: {args.app_id} (lang={args.lang}, country={args.country})")
    rows = []
    if args.per_score > 0:
        for s in range(1, 6):
            rows += crawl(args.app_id, args.lang, args.country, args.per_score, args.sort, score=s)
    else:
        rows = crawl(args.app_id, args.lang, args.country, args.max, args.sort)

    if not rows:
        print("Tidak ada review yang berhasil diambil. Cek app id / koneksi.")
        return

    df = pd.DataFrame(rows)
    df = df[[c for c in KEEP_COLS if c in df.columns]]
    df = df.drop_duplicates(subset="reviewId")
    df = df.dropna(subset=["content", "score"])
    df = df[df["content"].str.strip() != ""]

    out = args.out or f"reviews_{args.app_id}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\nSelesai. {len(df)} review disimpan ke {out}")
    print("Distribusi rating:")
    print(df["score"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
