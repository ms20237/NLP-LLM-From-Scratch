"""Download the NLTK movie-review corpus (2,000 labelled IMDB reviews) and
convert it to data/movie_reviews.csv.   Run:  python -m src.download_data
"""
import csv
import io
import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
       "packages/corpora/movie_reviews.zip")
DATASET_PATH = "./NLP_Fundamentals/dataset"


def init():
    parser = argparse.ArgumentParser(description="Download the NLTK movie_reviews corpus and convert. it to a two-column CSV (review, label).")
    parser.add_argument("--url",
                        default=URL,
                        help="Direct URL to the movie_reviews ZIP archive. "
                            "Must point to a .zip containing a top-level 'movie_reviews/' "
                            "folder with 'pos/' and 'neg/' subdirectories of .txt files. "
                            f"(Default: {URL})")
    
    parser.add_argument("--dataset_path",
                        default=DATASET_PATH,
                        help="Directory where the output CSV will be stored. "
                            "The file is written as <dataset_path>/movie_reviews.csv. "
                            "(Default: ./NLP_Fundamentals/dataset)")
    
    return parser.parse_args()


def main(url: str, dataset_path: str):
    print("Downloading ...")
    raw = urllib.request.urlopen(url, timeout=120).read()
    rows = []
    
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if len(parts) == 3 and parts[1] in ("pos", "neg") and name.endswith(".txt"):
                text = " ".join(z.read(name).decode("utf-8", "ignore").split())
                rows.append((text, "positive" if parts[1] == "pos" else "negative"))
    
    with open(dataset_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review", "label"])
        w.writerows(rows)

    print(f"Saved {len(rows)} reviews -> {dataset_path}")


if __name__ == "__main__":
    args = init()
    main(args.url,
         args.dataset_path)
