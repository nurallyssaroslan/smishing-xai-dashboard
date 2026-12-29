"""
dashboard_core.py - prediction and explanation logic of the prototype dashboard.

Selected best-balanced model : Logistic Regression (Section 6.4.7)
Explanation method           : SHAP with a zero (empty-message) baseline, phi_j = w_j * x_j  (exact)
Explanation summary          : top tokens mapped to the smishing cue categories of Table 3.3 (+ documented extension)
Free-text input              : preprocess_text() and structural_flags() copied from the RO1 pipeline, so a typed SMS
                               goes through exactly the same steps as the held-out test messages

The module is independent of Streamlit so that it can be validated automatically
(tests/validate_dashboard.py) against the saved experiment outputs.
"""
from __future__ import annotations
import os, re
import numpy as np
import pandas as pd
import joblib
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
STRUCT = ["URL_bin", "EMAIL_bin", "PHONE_bin"]
STRUCT_TOKEN = {"url_bin": "urltoken", "email_bin": "emailtoken", "phone_bin": "phonetoken"}
DISPLAY = {"phonetoken": "phone number", "urltoken": "link (URL)", "emailtoken": "email address"}

# ---- cue lexicon: Table 3.3 (predefined) + documented extension (Section 3.10.3.2) ----
CUE_LEXICON = {
    "Urgency": {"urgent", "urgently", "now", "immediately", "today", "expire", "expired", "expires", "asap", "alert", "warning", "final", "last", "chance", "act", "hurry"},
    "Action Request": {"click", "verify", "update", "confirm", "login", "log", "register", "call", "reply", "visit", "claim", "redeem", "activate", "validate", "submit", "open"},
    "Financial or Account": {"account", "bank", "banking", "payment", "pay", "refund", "prize", "reward", "cash", "money", "card", "credit", "debit", "balance", "transfer", "transaction", "won", "win", "winner", "free"},
    "Authority or Impersonation": {"government", "official", "service", "customer", "support", "delivery", "courier", "post", "parcel", "tax", "police", "department", "team", "security"},
}
EXTENSION = {"contact": "Action Request", "text": "Action Request", "txt": "Action Request", "send": "Action Request",
             "award": "Financial or Account", "guaranteed": "Financial or Account", "cost": "Financial or Account"}
PRIORITY = ["Structural Indicator", "Urgency", "Action Request", "Financial or Account", "Authority or Impersonation"]


# ---- preprocessing for free-text input: copied verbatim from the RO1 pipeline notebook (Steps 6b and 7) ----
url_pattern = re.compile(
    r"(?i)\b("
    r"https?://[^\s]+|"
    r"https?[:/][^\s]+|"
    r"www\.[^\s]+|"
    r"[a-z0-9][a-z0-9.-]*\."
    r"(?:co\.uk|com|net|org|edu|gov|mil|int|co|us|uk|my|in|io|info|biz|me|ly|site|online|xyz|top|shop|click|link|ru|cn|sg|au|ca|de|jp|kr|id|ph|th|vn)"
    r"(?:/[^\s]*)?"
    r")\b"
)
email_pattern = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
possible_number_pattern = re.compile(r"(?<!\w)\+?\d[\d\s\-().]{6,}\d(?!\w)")
shortcode_pattern = re.compile(
    r"(?i)"
    r"\b(?:text|txt|sms|reply|send|stop|call|dial)\b.{0,40}?\b\d{3,6}\b|"
    r"\b\d{3,6}\b.{0,40}?\b(?:text|txt|sms|reply|send|stop|call|dial)\b"
)


def detect_url(text):
    return int(bool(url_pattern.search(str(text))))


def detect_email(text):
    return int(bool(email_pattern.search(str(text))))


def detect_phone(text):
    text = str(text)
    for match in possible_number_pattern.findall(text):
        if len(re.sub(r"\D", "", match)) >= 8:
            return 1
    return int(bool(shortcode_pattern.search(text)))


def replace_phone_like_tokens(text):
    text = str(text)

    def phone_replacer(match):
        return " PHONETOKEN " if len(re.sub(r"\D", "", match.group(0))) >= 8 else match.group(0)
    text = possible_number_pattern.sub(phone_replacer, text)
    text = re.sub(r"(?i)(\b(?:text|txt|sms|reply|send|stop|call|dial)\b.{0,40}?\b)(\d{3,6})\b", r"\1 PHONETOKEN ", text)
    text = re.sub(r"(?i)\b(\d{3,6})(\b.{0,40}?\b(?:text|txt|sms|reply|send|stop|call|dial)\b)", r" PHONETOKEN \2", text)
    return text


def preprocess_text(text):
    """Raw SMS -> cleaned text, exactly as in the RO1 pipeline (lower case, EMAIL/URL/PHONE placeholders)."""
    text = str(text).lower()
    text = email_pattern.sub(" EMAILTOKEN ", text)
    text = url_pattern.sub(" URLTOKEN ", text)
    text = replace_phone_like_tokens(text)
    return re.sub(r"\s+", " ", text).strip()


def structural_flags(raw_text):
    """URL, EMAIL and PHONE indicators detected from the raw text (the dataset's own Yes/No columns are not available for new SMS)."""
    return [detect_url(raw_text), detect_email(raw_text), detect_phone(raw_text)]


def _base_forms(t):
    yield t
    for suf in ("ing", "ed", "es", "s", "ly"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            yield t[: -len(suf)]; yield t[: -len(suf)] + "e"


def cue_category(token: str) -> str:
    t = token.lower()
    if t in ("urltoken", "emailtoken", "phonetoken"):
        return "Structural Indicator"
    for b in _base_forms(t):
        hits = [c for c in PRIORITY[1:] if b in CUE_LEXICON[c]]
        if hits:
            return hits[0]
    if t in EXTENSION:
        return EXTENSION[t]
    if re.fullmatch(r"\d*ppm|£\d*|\d+p", t):
        return "Financial or Account"
    return "Not a smishing cue"


class SmishingExplainer:
    def __init__(self, assets=ASSETS):
        self.model = joblib.load(os.path.join(assets, "logistic_regression_model.pkl"))
        self.vec = joblib.load(os.path.join(assets, "tfidf_vectorizer.pkl"))
        self.fn = list(self.vec.get_feature_names_out()) + STRUCT
        self.w = self.model.coef_.ravel()
        self.b = float(self.model.intercept_[0])
        self.messages = pd.read_csv(os.path.join(assets, "test_messages.csv"))

    # ---- model input -------------------------------------------------------
    def features(self, clean_text: str, struct_flags) -> sparse.csr_matrix:
        return sparse.hstack([self.vec.transform([clean_text]), sparse.csr_matrix(np.asarray(struct_flags, float)[None, :])]).tocsr()

    # ---- prediction + explanation -----------------------------------------
    def explain(self, clean_text: str, struct_flags, k: int = 10) -> dict:
        x = self.features(clean_text, struct_flags)
        xd = x.toarray().ravel()
        nz = np.flatnonzero(xd)
        phi = self.w[nz] * xd[nz]                       # exact SHAP, zero baseline (log-odds)
        logit = self.b + float(phi.sum())
        prob = 1.0 / (1.0 + np.exp(-logit))
        tok = {}                                       # harmonise: bigrams split equally, *_bin -> placeholder token
        for j, v in zip(nz, phi):
            parts = self.fn[j].split()
            for p in parts:
                p = STRUCT_TOKEN.get(p.lower(), p.lower())
                tok[p] = tok.get(p, 0.0) + v / len(parts)
        ranked = sorted(((t, v) for t, v in tok.items() if v != 0), key=lambda kv: -abs(kv[1]))
        rows = [dict(token=t, shown_as=DISPLAY.get(t, t), contribution=float(v),
                     direction="towards smishing" if v > 0 else "towards non-smishing", cue=cue_category(t)) for t, v in ranked[:k]]
        return dict(probability=float(prob), prediction=int(prob >= 0.5), logit=logit, base_logit=self.b,
                    n_features=int(len(nz)), tokens=pd.DataFrame(rows, columns=["token", "shown_as", "contribution", "direction", "cue"]),
                    all_tokens=ranked)

    def summary(self, exp: dict, k: int = 3) -> str:
        t = exp["tokens"]
        if exp["n_features"] == 0:
            return ("The message contains no words from the model's vocabulary and no link, email or phone number, "
                    f"so the prediction (P(smishing) = {exp['probability']:.2f}) is based only on the model's baseline.")
        label = "SMISHING" if exp["prediction"] == 1 else "NOT SMISHING"
        pos, neg = t[t.contribution > 0].head(k), t[t.contribution < 0].head(k)
        def describe(df):
            return ", ".join(f"'{r.shown_as}'" + (f" ({r.cue})" if r.cue != "Not a smishing cue" else "") for r in df.itertuples())
        s = f"Predicted {label} with P(smishing) = {exp['probability']:.2f}. "
        main, other = (pos, neg) if exp["prediction"] == 1 else (neg, pos)
        if len(main): s += f"Main evidence {'for' if exp['prediction'] == 1 else 'against'} smishing: {describe(main)}. "
        elif exp["prediction"] == 0:
            s += (f"No word pushes against smishing; the smishing evidence found is not strong enough to overcome the model's "
                  f"starting point for an empty message (log-odds {exp['base_logit']:.1f}). ")
        if len(other): s += f"Evidence pointing the other way: {describe(other)}."
        cues = [c for c in pos.cue.tolist() if c != "Not a smishing cue"]
        if exp["prediction"] == 1 and cues:
            s += " Smishing cue types present: " + ", ".join(dict.fromkeys(cues)) + "."
        return s.strip()

    def explain_free_text(self, raw_text: str, k: int = 10) -> dict:
        """Any SMS typed by the user: same preprocessing, model and SHAP explanation as the held-out messages."""
        raw_text = "" if raw_text is None else str(raw_text)
        clean = preprocess_text(raw_text)
        flags = structural_flags(raw_text)
        exp = self.explain(clean, flags, k)
        exp.update(clean_text=clean, flags=dict(zip(STRUCT, flags)), raw_text=raw_text)
        return exp

    def explain_test_message(self, test_index: int, k: int = 10) -> dict:
        r = self.messages.loc[self.messages.test_index == test_index].iloc[0]
        exp = self.explain(r.clean_text, [r.URL_bin, r.EMAIL_bin, r.PHONE_bin], k)
        exp.update(record=r)
        return exp
