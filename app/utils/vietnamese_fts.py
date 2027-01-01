import re

from pyvi import ViTokenizer

VIETNAMESE_STOPWORDS: frozenset[str] = frozenset(
    {
        "và",
        "hoặc",
        "nhưng",
        "mà",
        "thì",
        "là",
        "của",
        "với",
        "cho",
        "vì",
        "bởi",
        "nên",
        "nếu",
        "tuy",
        "để",
        "như",
        "rằng",
        "đã",
        "đang",
        "sẽ",
        "vẫn",
        "cũng",
        "cứ",
        "rất",
        "lắm",
        "các",
        "những",
        "này",
        "kia",
        "ấy",
        "đó",
        "đây",
        "đấy",
        "nọ",
        "nào",
        "tôi",
        "mình",
        "tớ",
        "tao",
        "bạn",
        "cậu",
        "mày",
        "nó",
        "hắn",
        "à",
        "ạ",
        "nhé",
        "nhỉ",
        "nha",
        "ơi",
        "chứ",
        "vậy",
        "thôi",
        "kìa",
        "gì",
        "đâu",
    }
)

_TOKEN_RE = re.compile(r"\w+")


def tokenize_vietnamese_for_fts(text: str) -> str:
    """Segment Vietnamese text with pyvi while preserving compound underscores for FTS."""
    if not text or not text.strip():
        return ""

    segmented = ViTokenizer.tokenize(text).lower()
    raw_tokens = [tok.strip("_") for tok in _TOKEN_RE.findall(segmented)]
    tokens = [tok for tok in raw_tokens if tok]
    if not tokens:
        return ""

    filtered = [tok for tok in tokens if tok not in VIETNAMESE_STOPWORDS]
    final_tokens = filtered if filtered else tokens
    return " ".join(final_tokens)
