"""Automatic validation of the prototype dashboard logic against the saved experiment outputs.
Run:  python tests/validate_dashboard.py      (writes tests/validation_report.csv)"""
import os, sys, time, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from dashboard_core import SmishingExplainer, cue_category
ex = SmishingExplainer(); M = ex.messages; results = []
def add(test_id, name, criterion, value, passed): results.append(dict(id=test_id, test=name, criterion=criterion, result=value, status="PASS" if passed else "FAIL"))
# V1-V3: predictions for all 1,599 held-out SMS
t0 = time.time(); exps = {int(i): ex.explain_test_message(int(i), 10) for i in M.test_index}; dt = (time.time() - t0) / len(M)
p = np.array([exps[i]["probability"] for i in M.test_index]); yp = np.array([exps[i]["prediction"] for i in M.test_index])
d = float(np.abs(p - M.saved_lr_prob.values).max())
add("V1", "Probability reproduces saved experiment output", "max |P_dashboard − P_saved| < 1e-9 over 1,599 SMS", f"{d:.2e}", d < 1e-9)
mm = int((yp != M.saved_lr_pred.values).sum())
add("V2", "Predicted label reproduces saved experiment output", "0 mismatches over 1,599 SMS", f"{mm} mismatches", mm == 0)
from sklearn.metrics import f1_score, recall_score, precision_score
f1 = f1_score(M.y_true, yp)
add("V3", "Held-out performance reproduced", "F1 = 0.9718 (Table 5.7)", f"F1 = {f1:.4f}, recall = {recall_score(M.y_true, yp):.4f}, precision = {precision_score(M.y_true, yp):.4f}", abs(f1 - 0.9718) < 5e-5)
# V4 additivity
add_err = max(abs(e["base_logit"] + sum(v for _, v in e["all_tokens"]) - e["logit"]) for e in exps.values())
add_err2 = max(abs(1 / (1 + np.exp(-e["logit"])) - e["probability"]) for e in exps.values())
add("V4", "SHAP additivity", "base log-odds + Σ contributions = model log-odds", f"max error {max(add_err, add_err2):.1e}", max(add_err, add_err2) < 1e-9)
# V5 explanation reproduces the experiment records (346 explained SMS, LR SHAP)
rec = pd.read_csv(os.path.join(HERE, "expected_lr_shap_records.csv"))
worst, n_ok = 0.0, 0
for ti, g in rec.groupby("test_index"):
    ref = {}
    for f, v in zip(g.feature, g.value):
        parts = str(f).split()
        for q in parts:
            q = {"url_bin": "urltoken", "email_bin": "emailtoken", "phone_bin": "phonetoken"}.get(q.lower(), q.lower()); ref[q] = ref.get(q, 0) + v / len(parts)
    mine = dict(exps[int(ti)]["all_tokens"])
    keys = set(ref) | set(mine); diff = max(abs(ref.get(q, 0) - mine.get(q, 0)) for q in keys); worst = max(worst, diff); n_ok += diff < 1e-9
add("V5", "Explanation reproduces experiment records", f"all token contributions equal ({rec.test_index.nunique()} explained SMS with at least one feature)", f"{n_ok}/{rec.test_index.nunique()} identical; max diff {worst:.1e}", n_ok == rec.test_index.nunique())
# V6 cue mapping identical to the thesis analysis code (if available)
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "fyp2_code"))
    import fyp2_xai_analysis as XA, re
    EXT = {"contact": "Action Request", "text": "Action Request", "txt": "Action Request", "send": "Action Request", "award": "Financial or Account", "guaranteed": "Financial or Account", "cost": "Financial or Account"}
    def thesis_cue(t):
        c = XA.map_feature_to_cue(t)
        if c != "Unmatched": return c
        if t in EXT: return EXT[t]
        if re.fullmatch(r"\d*ppm|£\d*|\d+p", t): return "Financial or Account"
        return "Not a smishing cue"
    toks = {q for e in exps.values() for q, _ in e["all_tokens"]}
    pd.DataFrame(sorted((q, thesis_cue(q)) for q in toks), columns=["token", "cue"]).to_csv(os.path.join(HERE, "expected_cues.csv"), index=False)
except ImportError:
    pass
# reference mapping exported from the thesis analysis code, so the test also runs without it (e.g. in Colab)
ref_cue = pd.read_csv(os.path.join(HERE, "expected_cues.csv"), keep_default_na=False)
toks = {q for e in exps.values() for q, _ in e["all_tokens"]}
bad = [r.token for r in ref_cue.itertuples() if cue_category(r.token) != r.cue]
missing = toks - set(ref_cue.token)
add("V6", "Cue categories identical to thesis analysis", "same category for every token shown", f"{len(ref_cue) - len(bad)}/{len(ref_cue)} tokens identical", not bad and not missing)
# V7 determinism
a, b = ex.explain_test_message(243), ex.explain_test_message(243)
add("V7", "Deterministic output", "two runs give identical explanation", "identical" if a["tokens"].equals(b["tokens"]) and a["probability"] == b["probability"] else "different", a["tokens"].equals(b["tokens"]))
# V8 edge cases
empty = [int(i) for i in M.test_index if exps[int(i)]["n_features"] == 0]
ok = all(len(exps[i]["tokens"]) == 0 and "no words" in ex.summary(exps[i]) for i in empty)
add("V8", "Edge case: SMS with no known words", "no crash; empty token table; explanatory summary", f"{len(empty)} such SMS handled", ok and len(empty) > 0)
short = M.loc[M.clean_text.str.split().str.len() <= 3, "test_index"].astype(int).tolist()
add("V9", "Edge case: very short SMS (≤ 3 words)", "explanation returned without error", f"{len(short)} SMS handled", all(i in exps for i in short))
flag_no_tok = M[(M.PHONE_bin == 1) & ~M.clean_text.str.contains("PHONETOKEN")].test_index.astype(int).tolist()
okf = all(any(q == "phonetoken" for q, _ in exps[i]["all_tokens"]) for i in flag_no_tok)
add("V10", "Edge case: PHONE flag without phone token in text", "phone indicator still appears as 'phone number'", f"{len(flag_no_tok)} SMS handled", okf)
s243 = ex.summary(exps[243])
add("V11", "Explanation summary content (sample 243)", "names predicted label, probability and cue types", s243[:120] + "…", "SMISHING" in s243 and "Structural Indicator" in s243)
add("V12", "Response time", "< 0.5 s per explanation", f"{dt*1000:.1f} ms per SMS", dt < 0.5)
# V13 free-text preprocessing reproduces the dataset preprocessing (RO1 pipeline)
from dashboard_core import preprocess_text, structural_flags
cl_ok = sum(preprocess_text(r.raw_text) == r.clean_text for r in M.itertuples())
fl = np.array([structural_flags(t) for t in M.raw_text]); fl_ok = int((fl == M[["URL_bin", "EMAIL_bin", "PHONE_bin"]].values).all(axis=1).sum())
add("V13", "Free-text preprocessing matches the dataset", "raw text -> same cleaned text and URL/EMAIL/PHONE flags for all 1,599 test SMS",
    f"cleaned text {cl_ok}/{len(M)}; flags {fl_ok}/{len(M)}", cl_ok == len(M) and fl_ok == len(M))
# V14 typing a test SMS gives the same prediction and explanation as selecting it
dmax, same_tok = 0.0, 0
for r in M.itertuples():
    a_, b_ = ex.explain_free_text(r.raw_text, 10), exps[int(r.test_index)]
    dmax = max(dmax, abs(a_["probability"] - b_["probability"])); same_tok += a_["tokens"].equals(b_["tokens"])
add("V14", "Typed SMS = selected test SMS", "same probability and same top-10 tokens when a test SMS is typed in", f"max diff {dmax:.1e}; tokens identical {same_tok}/{len(M)}", dmax < 1e-12 and same_tok == len(M))
# V15 free-text edge cases: empty, non-English/unknown words, only a link
e0, e1, e2 = ex.explain_free_text(""), ex.explain_free_text("zzqx blorf"), ex.explain_free_text("http://abc.xyz/a")
ok15 = e0["n_features"] == 0 and e1["n_features"] == 0 and e2["flags"]["URL_bin"] == 1 and "urltoken" in [q for q, _ in e2["all_tokens"]]
add("V15", "Free-text edge cases", "empty text and unknown words handled; a bare link is detected as URL", f"empty: {e0['n_features']} features; unknown: {e1['n_features']}; link: URL={e2['flags']['URL_bin']}", ok15)
df = pd.DataFrame(results); df.to_csv(os.path.join(HERE, "validation_report.csv"), index=False)
print(df.to_string(index=False)); print("\nALL PASS" if (df.status == "PASS").all() else "\nSOME TESTS FAILED")
