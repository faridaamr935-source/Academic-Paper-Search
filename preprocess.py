"""Text preprocessing: lowercase -> tokenize -> stop-word removal -> stemming (Chapter 2)."""
import re
from nltk.stem import PorterStemmer

try:
    from nltk.corpus import stopwords
    STOP = set(stopwords.words("english"))
except LookupError:
    try:
        import nltk
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        STOP = set(stopwords.words("english"))
    except Exception:  # offline fallback so the app never crashes
        STOP = set("""a an and are as at be but by for from has have he in is it its of on or
        that the their there these they this to was were which will with we our can not no""".split())

_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase and split into alphanumeric tokens (surface forms, stop words kept)."""
    return _TOKEN.findall(text.lower())


def stem(token):
    return _stemmer.stem(token)


def preprocess(text):
    """Full pipeline. Returns the list of index terms (stemmed, stop words removed)."""
    return [stem(t) for t in tokenize(text) if t not in STOP]


def preprocess_with_surface(text):
    """Same as preprocess but returns (stem, surface_form) pairs; used for truncation."""
    return [(stem(t), t) for t in tokenize(text) if t not in STOP]
