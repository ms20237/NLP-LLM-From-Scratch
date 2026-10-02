"""Download training corpora from the NLTK data repo and save them as plain
text, one sentence per line:

    dataset/brown.txt             ~1.2M words of mixed English (news, fiction, ...)
    dataset/movie_reviews.txt     ~1.3M words of IMDB movie reviews

Run:  python download_data.py --corpus brown movie_reviews
"""
import argparse
import io
import re
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/"
DATASET_PATH = "./Word_Embeddings/dataset"


def init():
    parser = argparse.ArgumentParser(description="Download and convert text corpora for Word2Vec training.")
    parser.add_argument("--corpus", 
                        nargs="+", 
                        default=["brown"], 
                        choices=["brown", "movie_reviews"],
                        help="Which corpora to download (one or more).")
    
    parser.add_argument("--dataset_path", 
                        type=Path, 
                        default=DATASET_PATH,
                        help="Folder where the .txt corpora are written.")
    
    return parser.parse_args()


def fetch_zip(name: str) -> zipfile.ZipFile:
    print(f"Downloading {name} ...")
    raw = urllib.request.urlopen(BASE + name + ".zip", timeout=180).read()
    return zipfile.ZipFile(io.BytesIO(raw))


def prepare_brown(out: Path):
    """Brown files look like 'The/at Fulton/np-tl County/nn-tl ...' -> strip the POS tags."""
    z = fetch_zip("brown")
    lines = []
    for name in sorted(z.namelist()):
        base = name.split("/")[-1]
        if re.fullmatch(r"c[a-z]\d\d", base):
            for line in z.read(name).decode("utf-8", "ignore").splitlines():
                words = [tok.rsplit("/", 1)[0] for tok in line.split()]
                if words:
                    lines.append(" ".join(words))
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved {len(lines):,} sentences -> {out}")


def prepare_movie_reviews(out: Path):
    z = fetch_zip("movie_reviews")
    lines = []
    for name in sorted(z.namelist()):
        parts = name.split("/")
        if len(parts) == 3 and parts[1] in ("pos", "neg") and name.endswith(".txt"):
            lines += [l.strip() for l in z.read(name).decode("utf-8", "ignore").splitlines() if l.strip()]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved {len(lines):,} sentences -> {out}")


if __name__ == "__main__":
    args = init()
    args.dataset_path.mkdir(parents=True, exist_ok=True)
    for c in args.corpus:
        {"brown": prepare_brown, "movie_reviews": prepare_movie_reviews}[c](args.dataset_path / f"{c}.txt")
