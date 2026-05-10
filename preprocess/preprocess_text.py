import re, nltk

from nltk.tokenize import sent_tokenize


def clean(text):
    text = re.sub(r"<[^>]+>", "", text)        # strip HTML
    text = re.sub(r"[^\x00-\x7F]+", " ", text) # strip non-ASCII
    return text.strip()


