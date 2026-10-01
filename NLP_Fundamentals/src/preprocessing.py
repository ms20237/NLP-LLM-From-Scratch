"""Step 1: turn raw text into a clean list of tokens.

Pipeline:  raw text -> lowercase -> expand contractions -> strip punctuation
           -> split on whitespace -> remove stopwords
"""
import re

# NOTE: negations ("not", "no", "nor") are deliberately NOT stopwords.
# "not good" and "good" mean opposite things for sentiment analysis.
STOPWORDS = frozenset("""
a an the and or but if of at by for with about to from in on out is am are was
were be been being have has had do does did i me my we our you your he him his
she her it its they them their this that these those as so than too very s t
just can will would could should there here what which who whom when where why
how all any both each few more most other some such only own same then once
also into over under again further up down off while during before after above
below through between because until against
""".split())

_CONTRACTIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"n't\b", " not"),
    (r"'m\b", " am"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"'s\b", ""),
]


def clean_text(text: str) -> str:
    """Lowercase, expand contractions, keep only letters and spaces."""
    text = text.lower()
    for pattern, repl in _CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"[^a-z\s]", " ", text)      # drop digits & punctuation
    return re.sub(r"\s+", " ", text).strip()   # collapse whitespace


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Return the list of tokens for one document."""
    tokens = clean_text(text).split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


if __name__ == "__main__":
    demo = "I didn't love this movie... It was NOT good!"
    print(clean_text(demo))
    print(tokenize(demo))
