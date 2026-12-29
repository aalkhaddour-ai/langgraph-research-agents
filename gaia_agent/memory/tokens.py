"""Size serialized text locally, with no first-use vocabulary downloads."""

import json
from functools import lru_cache

from bpe_openai.registry import cl100k_base, o200k_base
from tiktoken import Encoding, encoding_name_for_model

_VOCABULARIES = {"o200k_base": o200k_base, "cl100k_base": cl100k_base}


@lru_cache(maxsize=64)
def counting_method(model: str) -> str:
    """Use the model mapping only for encodings available offline.

    An arbitrary local model need not use the same tokenizer. Label the
    conservative UTF-8 byte estimate so a trace never presents it as exact.
    """
    try:
        encoding = encoding_name_for_model(model)
    except KeyError:
        return "utf8_bytes"
    return encoding if encoding in _VOCABULARIES else "utf8_bytes"


# Cache vocabulary objects only. Never cache evidence, prompts or user text.
@lru_cache(maxsize=2)
def _tokenizer(encoding: str) -> Encoding:
    # Use the packaged vocabulary with tiktoken itself. The vocabulary
    # provider's encode wrapper rejects long sources before we can size them.
    return Encoding(**_VOCABULARIES[encoding]())


def token_count(value, model: str) -> int:
    """Count ordinary text using the same compact Unicode JSON as Models.structured."""
    text = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), default=str)
    method = counting_method(model)
    if method == "utf8_bytes":
        return len(text.encode("utf-8", errors="surrogatepass"))
    return len(_tokenizer(method).encode_ordinary(text))
