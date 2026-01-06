import re

URL_RE = re.compile(r"https?://\\S+")
WORD_RE = re.compile(r"\\w+", flags=re.UNICODE)


def extract_text_features(text):
    text = "" if text is None else str(text)

    url_count = len(URL_RE.findall(text))
    word_count = len(WORD_RE.findall(text))
    exclamation_count = text.count("!")
    question_count = text.count("?")

    length = len(text)
    digit_count = sum(ch.isdigit() for ch in text)
    alpha_count = sum(ch.isalpha() for ch in text)
    upper_count = sum(1 for ch in text if ch.isalpha() and ch.isupper())

    digit_ratio = (digit_count / length) if length else 0.0
    upper_ratio = (upper_count / alpha_count) if alpha_count else 0.0
    url_ratio = (url_count / word_count) if word_count else 0.0

    return {
        "url_count": url_count,
        "word_count": word_count,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "digit_ratio": digit_ratio,
        "upper_ratio": upper_ratio,
        "url_ratio": url_ratio,
    }
