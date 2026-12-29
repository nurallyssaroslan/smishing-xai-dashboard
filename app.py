"""
Prototype dashboard - Explainable SMS Smishing Detection (FYP, Nur Allyssa binti Roslan Sah, BI23110337)

Run:   pip install -r requirements.txt
       streamlit run app.py
Shows the selected best-balanced model (Logistic Regression) explained with zero-baseline SHAP.
Two modes:
  1. Held-out test SMS  - unseen messages from the test set (Section 3.12, Table 3.6), with their true labels
  2. Type your own SMS  - any message typed by the user; it goes through the same preprocessing as the dataset
"""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from dashboard_core import SmishingExplainer

st.set_page_config(page_title="Explainable Smishing Detection", layout="wide")


@st.cache_resource
def load():
    return SmishingExplainer()


ex = load()
M = ex.messages
LABEL = {1: "Smishing", 0: "Non-smishing"}

# example messages for the free-text mode (written for this prototype; not taken from the dataset)
EXAMPLES = {
    "Bank alert with link": "URGENT: Your bank account has been suspended. Verify your details now at www.secure-bank-check.com to avoid closure.",
    "Prize claim with number": "Congratulations! You have won a cash prize. Call 09061234567 now to claim your reward.",
    "Parcel delivery": "Your parcel could not be delivered. Pay the redelivery fee here: http://parcel-redeliver.info/pay",
    "Ordinary message": "Hi, are we still meeting for lunch tomorrow at 1pm? Let me know if you are running late.",
}


def unlink(text):
    """Show links and email addresses in scam messages as plain text, so that they cannot be clicked."""
    for mark in ("://", "www.", "@"):
        text = text.replace(mark, mark[0] + "\u200b" + mark[1:])
    return text


def show_explanation(exp, k):
    """Prediction summary, token chart and cue table - identical for both modes."""
    st.subheader("Explanation summary")
    (st.error if exp["prediction"] == 1 else st.success)(ex.summary(exp))
    left, right = st.columns([1, 1])
    t = exp["tokens"]
    with left:
        st.subheader("Top influential tokens")
        if len(t):
            cd = t.assign(towards=np.where(t.contribution > 0, "smishing", "non-smishing"))
            chart = alt.Chart(cd).mark_bar().encode(
                x=alt.X("contribution:Q", title="SHAP contribution (log-odds)"),
                y=alt.Y("shown_as:N", sort=list(cd.shown_as), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
                color=alt.Color("towards:N", scale=alt.Scale(domain=["smishing", "non-smishing"], range=["#d64545", "#2a78d6"]),
                                legend=alt.Legend(title="Pushes towards", orient="bottom")),
                tooltip=["shown_as", "cue", alt.Tooltip("contribution:Q", format=".3f")]).properties(height=max(220, 32 * len(cd)))
            st.altair_chart(chart, use_container_width=True)
            st.caption("Sorted by strength. Red = pushes towards smishing; blue = pushes towards non-smishing (SHAP value in log-odds).")
        else:
            st.write("No vocabulary words or structural indicators were found in this message.")
    with right:
        st.subheader("Cue categories")
        if len(t):
            tbl = pd.DataFrame({"token": t.shown_as, "cue category": t.cue,
                                "towards": np.where(t.contribution > 0, "smishing", "non-smishing"), "SHAP": t.contribution.round(3)})
            st.dataframe(tbl, hide_index=True, use_container_width=True)
            cues = t[(t.contribution > 0) & (t.cue != "Not a smishing cue")].cue.value_counts()
            if len(cues):
                st.write("Smishing cue types pushing towards smishing: " + ", ".join(f"**{c}** ({n})" for c, n in cues.items()))


# ---------------- sidebar ----------------
st.sidebar.title("Input")
mode = st.sidebar.radio("Mode", ["Held-out test SMS", "Type your own SMS"])
k = st.sidebar.slider("Number of tokens to show", 5, 15, 10)

st.title("Explainable SMS Smishing Detection")
st.caption("Model: Logistic Regression (best-balanced model) · Explanation: SHAP, zero baseline (empty message)")

if mode == "Held-out test SMS":
    view = st.sidebar.radio("Show", ["All test messages", "Case studies (Tier A)", "Correct: smishing", "Correct: non-smishing",
                                     "False positives", "False negatives"])
    pred = M.saved_lr_pred.values; yt = M.y_true.values
    mask = {"All test messages": np.ones(len(M), bool), "Case studies (Tier A)": M.case_study.fillna("").ne("").values,
            "Correct: smishing": (yt == 1) & (pred == 1), "Correct: non-smishing": (yt == 0) & (pred == 0),
            "False positives": (yt == 0) & (pred == 1), "False negatives": (yt == 1) & (pred == 0)}[view]
    pool = M.loc[mask, "test_index"].tolist()
    st.sidebar.caption(f"{len(pool)} messages in this view")
    if "idx" not in st.session_state or st.session_state.idx not in pool:
        st.session_state.idx = pool[0]
    if st.sidebar.button("Random message"):
        st.session_state.idx = int(np.random.choice(pool))
    st.session_state.idx = st.sidebar.selectbox("Test index", pool, index=pool.index(st.session_state.idx))

    exp = ex.explain_test_message(st.session_state.idx, k)
    r = exp["record"]
    st.caption("Data: held-out test set, never used for training")
    st.subheader("SMS message")
    st.info(unlink(r.raw_text))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True label", LABEL[int(r.y_true)])
    c2.metric("Predicted label", LABEL[exp["prediction"]])
    c3.metric("Confidence P(smishing)", f"{exp['probability']:.3f}")
    c4.metric("Outcome", "Correct" if exp["prediction"] == int(r.y_true) else ("False positive" if exp["prediction"] == 1 else "False negative"))
    if isinstance(r.case_study, str) and r.case_study:
        st.caption(f"Tier A case-study category: {r.case_study}")
    show_explanation(exp, k)
    with st.expander("Message details and model input"):
        st.write({"cleaned text": r.clean_text, "URL indicator": int(r.URL_bin), "EMAIL indicator": int(r.EMAIL_bin), "PHONE indicator": int(r.PHONE_bin),
                  "original label (3-class)": r.original_label, "features present": exp["n_features"],
                  "base log-odds (empty message)": round(exp["base_logit"], 3), "final log-odds": round(exp["logit"], 3)})

else:
    st.warning("Prototype only. The model was trained on the public SMS dataset described in Chapter 3. On real messages from outside "
               "that dataset it is less reliable (Section 6.6), so treat the result as an explanation of what the model sees, not as a security verdict. Do not enter personal information.")
    st.sidebar.caption("Or start from an example:")
    for name, text in EXAMPLES.items():
        if st.sidebar.button(name):
            st.session_state.free_text = text
    raw = st.text_area("Type or paste an SMS message", key="free_text", height=120,
                       placeholder="e.g. Your account is locked. Verify now at www.example.com")
    if not raw.strip():
        st.info("Type a message above, or pick an example in the sidebar, to see the prediction and its explanation.")
    else:
        exp = ex.explain_free_text(raw, k)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted label", LABEL[exp["prediction"]])
        c2.metric("Confidence P(smishing)", f"{exp['probability']:.3f}")
        c3.metric("Words/indicators recognised", exp["n_features"])
        show_explanation(exp, k)
        with st.expander("How the message was processed (same steps as the dataset)"):
            st.write({"cleaned text (model input)": exp["clean_text"],
                      "URL indicator": exp["flags"]["URL_bin"], "EMAIL indicator": exp["flags"]["EMAIL_bin"], "PHONE indicator": exp["flags"]["PHONE_bin"],
                      "features present": exp["n_features"],
                      "base log-odds (empty message)": round(exp["base_logit"], 3), "final log-odds": round(exp["logit"], 3)})
            st.caption("Lower-casing, then email addresses, links and phone numbers replaced by EMAILTOKEN, URLTOKEN and PHONETOKEN, "
                       "using the same rules as the RO1 preprocessing (Section 3.6).")

with st.expander("About this prototype"):
    st.markdown(
        "- Logistic Regression was selected as the best-balanced model (Section 6.4.7): equal detection performance to Random Forest and MLP, "
        "most faithful explanations under the deletion test, exact and deterministic SHAP values.\n"
        "- SHAP values are relative to an empty message, so only words present in this SMS receive a contribution; they add up exactly to the final log-odds.\n"
        "- Typed messages go through exactly the same preprocessing and model as the test messages (validation tests V13 and V14).\n"
        "- Limitation: the dataset was balanced with LLM-generated paraphrases; performance on unseen smishing templates is lower (F1 ≈ 0.89, Section 6.2.4), "
        "and lower again on real messages from outside the dataset (Section 6.6).")
