"""ufw_score.py - Ultra-FineWeb classifier (openbmb/Ultra-FineWeb-classifier, apache-2.0) as a quality scorer ( 2026-11-30).
Replicates the official preprocessing (scripts/local_scripts/infer_single_content.py): collapse 3+ newlines, lower, strip
diacritics, segment with the bundled DeepSeek-V2 tokenizer (each token decoded on its own, joined by spaces), escape \n \r \t.
score(text, lang) = P(pos). Files live in /opt/fd1t/ufw_clf (classifiers/*.bin, local_tokenizer/tokenizer.json); loaded lazily."""
import re, unicodedata

ROOT = "/opt/fd1t/ufw_clf"
_M, _T = {}, []


def _tok():
    if not _T:
        from tokenizers import Tokenizer
        _T.append(Tokenizer.from_file(f"{ROOT}/local_tokenizer/tokenizer.json"))
    return _T[0]


def _model(lang):
    if lang not in _M:
        import fasttext
        _M[lang] = fasttext.load_model(f"{ROOT}/classifiers/ultra_fineweb_{lang}.bin")
    return _M[lang]


def prep(content):
    content = re.sub(r"\n{3,}", "\n\n", content).lower()
    content = "".join(c for c in unicodedata.normalize("NFKD", content) if unicodedata.category(c) != "Mn")
    tk = _tok(); ids = tk.encode(content, add_special_tokens=False).ids
    content = " ".join(tk.decode_batch([[i] for i in ids], skip_special_tokens=False))
    content = content.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return re.sub(r" +", " ", content).strip()


def score(text, lang):
    lang = "zh" if lang == "zh" else "en"
    # low-level call: FastText.predict() breaks under numpy 2 (np.array(copy=False)); f.predict returns [(prob, label)]
    p, lab = _model(lang).f.predict(prep(text[:20000]), 1, 0.0, "strict")[0]
    s = min(float(p), 1.0)
    return 1.0 - s if lab == "__label__neg" else s
