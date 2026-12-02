import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
DEFAULT_RATE = 0.217  # share of defaulters in the training data (about 21.7%)
st.set_page_config(page_title="Loan Risk Desk", page_icon="🏦", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
.block-container{padding-top:1.2rem;max-width:1180px}
@property --deg{syntax:'<angle>';inherits:true;initial-value:0deg}
@keyframes sweep{from{--deg:0deg}}
@keyframes drift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes pulseok{0%,100%{box-shadow:0 0 0 0 rgba(47,182,124,.55)}50%{box-shadow:0 0 0 14px rgba(47,182,124,0)}}
@keyframes pulsebad{0%,100%{box-shadow:0 0 0 0 rgba(229,72,77,.55)}50%{box-shadow:0 0 0 14px rgba(229,72,77,0)}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}

.hero{background:linear-gradient(120deg,#07122B,#0E3A6B,#0E7C86,#13437A,#07122B);background-size:300% 300%;
      animation:drift 14s ease infinite;color:#fff;padding:30px 36px;border-radius:20px;margin-bottom:18px;
      box-shadow:0 12px 34px rgba(7,18,43,.28)}
.hero .title{font-size:2.2rem;font-weight:800;letter-spacing:.3px;margin:0}
.hero .sub{margin:6px 0 0;color:#CFE3F1;font-size:1rem}
.chips{margin-top:14px}
.chip{display:inline-block;margin:0 8px 6px 0;padding:5px 14px;border-radius:999px;
      background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.22);font-size:.78rem;letter-spacing:.4px}

.section-title{font-size:1.05rem;font-weight:700;color:#0B2545;margin:0 0 .4rem 0}

.panel{background:radial-gradient(circle at 20% 0%,#16305F 0%,#0A1530 70%);color:#EAF1FB;border-radius:20px;
       padding:26px 30px;animation:rise .6s ease both;box-shadow:0 14px 36px rgba(10,21,48,.35)}
.panel .ptitle{font-size:.78rem;letter-spacing:2px;color:#7FA3D6;margin-bottom:6px}
.panel-grid{display:flex;flex-wrap:wrap;gap:26px;align-items:center;justify-content:center}
.gauge{position:relative;width:300px;height:150px;overflow:hidden;
       filter:drop-shadow(0 0 14px var(--c))}
.gauge .arc{position:absolute;top:0;left:0;width:300px;height:300px;border-radius:50%;
  background:conic-gradient(from 270deg,var(--c) 0deg,var(--c) var(--deg),#22345C var(--deg),#22345C 180deg,transparent 180deg);
  animation:sweep 1.5s cubic-bezier(.2,.8,.2,1) both}
.gauge .tick{position:absolute;left:148px;top:0;width:4px;height:150px;background:#fff;border-radius:2px;
  transform-origin:50% 100%;transform:rotate(calc(var(--t) * 180deg - 90deg))}
.gauge .hole{position:absolute;top:30px;left:30px;width:240px;height:240px;border-radius:50%;background:#0C1A38}
.gauge .val{position:absolute;bottom:2px;width:100%;text-align:center;font-size:2.6rem;font-weight:800;line-height:1.05}
.gauge .val small{display:block;font-size:.72rem;font-weight:500;color:#8FB0DC;letter-spacing:.5px}
.side{min-width:260px}
.verdict{display:inline-block;padding:10px 26px;border-radius:999px;font-weight:800;font-size:1.25rem;letter-spacing:.8px}
.verdict.ok{background:#12372B;color:#5BE3A2;border:1px solid #2FB67C;animation:pulseok 2s infinite}
.verdict.bad{background:#3B1519;color:#FF8A8E;border:1px solid #E5484D;animation:pulsebad 2s infinite}
.stats{display:flex;gap:12px;margin-top:18px}
.stat{flex:1;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:12px;
      padding:10px 14px;text-align:center;white-space:nowrap}
.stat .l{font-size:.68rem;color:#8FB0DC;text-transform:uppercase;letter-spacing:.8px}
.stat .n{font-size:1.2rem;font-weight:700;margin-top:2px}
.legend{margin-top:10px;font-size:.78rem;color:#8FB0DC;text-align:center}

.sim{border-radius:16px;padding:18px 20px;color:#fff;animation:rise .6s ease both}
.sim .l{font-size:.74rem;letter-spacing:1px;text-transform:uppercase;opacity:.85}
.sim .n{font-size:1.65rem;font-weight:800;margin-top:4px}
.sim .s{font-size:.8rem;opacity:.85;margin-top:2px}
.sim.a{background:linear-gradient(135deg,#5B6B7F,#3A4658)}
.sim.b{background:linear-gradient(135deg,#C98A00,#9A6700)}
.sim.c{background:linear-gradient(135deg,#0E7C86,#12703F)}
.save{background:linear-gradient(120deg,#12703F,#2FB67C);color:#fff;border-radius:16px;padding:22px 26px;
      margin-top:14px;animation:rise .8s ease both}
.save .big{font-size:2.3rem;font-weight:800}
.footnote{font-size:.8rem;color:#5B6B7F}
</style>
""",
    unsafe_allow_html=True,
)

LABELS = {
    "disbursed_amount": "Loan amount", "asset_cost": "Asset cost", "ltv": "Loan-to-value",
    "age": "Age", "Employment.Type": "Employment", "PERFORM_CNS.SCORE.DESCRIPTION": "Bureau score",
    "credit_hist_in_months": "Credit history (months)", "PRI.NO.OF.ACCTS": "Loan accounts",
    "PRI.OVERDUE.ACCTS": "Overdue accounts", "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS": "Delinquent accounts",
    "NO.OF_INQUIRIES": "Credit inquiries", "PRI.CURRENT.BALANCE": "Current balance",
    "has_secondary_account": "Secondary account", "manufacturer_id": "Manufacturer", "State_ID": "State",
}


def inr(x):
    x = float(x)
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:,.2f} crore"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} lakh"
    return f"₹{x:,.0f}"


def gauge_html(p, t):
    color = "#E5484D" if p >= t else ("#F5B83D" if p >= 0.5 * t else "#2FB67C")
    deg = min(max(p, 0.0), 1.0) * 180
    return (
        f'<div class="gauge" style="--deg:{deg}deg;--c:{color};--t:{t}">'
        f'<div class="arc"></div><div class="tick"></div><div class="hole"></div>'
        f'<div class="val" style="color:{color}">{p:.1%}<small>DEFAULT PROBABILITY</small></div></div>'
    )


def explain(model, X, row, columns):
    """Which inputs pushed this applicant's risk up or down (XGBoost contributions). None if unavailable."""
    try:
        import xgboost as xgb

        pre, clf = model[:-1], model[-1]
        Xt = pre.transform(X)
        names = list(pre.get_feature_names_out())
        contrib = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1]
        agg = {}
        for nm, c in zip(names, contrib):
            base = nm.split("__", 1)[-1]
            orig = base
            for col in sorted(columns, key=len, reverse=True):
                if base == col or base.startswith(col + "_"):
                    orig = col
                    break
            agg[orig] = agg.get(orig, 0.0) + float(c)
        rows = []
        for col, v in agg.items():
            label = LABELS.get(col, col)
            if col in row and col in LABELS:
                val = row[col]
                label = f"{label}: {val:,.0f}" if isinstance(val, (int, float)) and not isinstance(val, bool) else f"{label}: {val}"
            rows.append((label, v))
        df = pd.DataFrame(rows, columns=["label", "effect"])
        df = df.reindex(df["effect"].abs().sort_values(ascending=False).index).head(6)
        return df.sort_values("effect", ascending=False).reset_index(drop=True)
    except Exception:
        return None


def cost_chart(curve, best, cost_fn, cost_fp):
    a, b, c = "Defaulters we approve (loss)", "Good customers we reject (lost gain)", "Total cost"
    d = pd.DataFrame({
        "threshold": curve["threshold"],
        a: curve["fn_rate"] * cost_fn,
        b: curve["fp_rate"] * cost_fp,
        c: curve["cost"],
    }).melt("threshold", var_name="Line", value_name="INR")
    lines = alt.Chart(d).mark_line().encode(
        x=alt.X("threshold:Q", title="Cutoff: reject a loan if its default probability is at or above this"),
        y=alt.Y("INR:Q", title="Average cost per applicant (INR)"),
        color=alt.Color("Line:N", sort=[a, b, c], legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(domain=[a, b, c], range=["#E5484D", "#F5B83D", "#0B2545"])),
        strokeWidth=alt.condition(f"datum.Line == '{c}'", alt.value(4), alt.value(2)),
    )
    pt = pd.DataFrame({"x": [best], "y": [float(curve.loc[curve["threshold"] == best, "cost"].iloc[0])],
                       "label": [f"Best cutoff = {best:.2f}"]})
    rule = alt.Chart(pt).mark_rule(color="#0E7C86", strokeDash=[6, 4]).encode(x="x:Q")
    dot = alt.Chart(pt).mark_point(color="#0E7C86", filled=True, size=160).encode(x="x:Q", y="y:Q")
    txt = alt.Chart(pt).mark_text(align="left", dx=10, dy=-14, color="#0E7C86", fontWeight="bold",
                                  fontSize=13).encode(x="x:Q", y="y:Q", text="label:N")
    return (lines + rule + dot + txt).properties(height=320)


# ------------------------------------------------------------------ model
@st.cache_resource
def load():
    model = joblib.load(BASE / "model.pkl")
    meta = json.load(open(BASE / "model_meta.json"))
    return model, meta


try:
    model, meta = load()
except Exception as e:
    st.error("Could not load the model files (model.pkl and model_meta.json). "
             "Check that they are in the same folder as the app and that the library versions "
             "in requirements.txt match the ones used for training.")
    st.exception(e)
    st.stop()

opts = meta["cat_options"]

# ------------------------------------------------------------------ sidebar: bank costs
st.sidebar.markdown("### Bank's costs")
cost_fn = st.sidebar.number_input(
    "Loss if a customer defaults (INR)", 1000, 10_000_000, int(meta["cost_fn"]), step=1000)
cost_fp = st.sidebar.number_input(
    "Gain if a customer does not default (INR)", 1000, 10_000_000, int(meta["cost_fp"]), step=1000)

curve = pd.DataFrame(meta["curve"], columns=["threshold", "fn_rate", "fp_rate"])
curve["cost"] = curve["fn_rate"] * cost_fn + curve["fp_rate"] * cost_fp
threshold = float(curve.loc[curve["cost"].idxmin(), "threshold"])

st.sidebar.metric("Cutoff chosen by the app", f"{threshold:.2f}")
st.sidebar.caption(
    "Loans whose default probability is at or above this cutoff are rejected. "
    "Change the amounts above and everything on every tab updates."
)

# ------------------------------------------------------------------ header
st.markdown(
    """
<div class="hero">
  <div class="title">🏦 Loan Default Risk Prediction</div>
  <div class="sub">Machine-learning default scoring with an approval cutoff set by the bank's own costs</div>
  <div class="chips"><span class="chip">XGBoost model</span><span class="chip">Cost-based cutoff</span></div>
</div>
""",
    unsafe_allow_html=True,
)

PRESETS = {
    "Custom": dict(disbursed=60000, asset=75000, age=35, emp="Salaried", score="", hist=0, accts=0,
                   overdue=0, delinq=0, inq=0, balance=0, sec=0, manu=None, state=None),
    "Low-risk example": dict(disbursed=45000, asset=80000, age=45, emp="Salaried", score="A-Very Low Risk",
                             hist=60, accts=3, overdue=0, delinq=0, inq=0, balance=100000, sec=0,
                             manu=86, state=None),
    "High-risk example": dict(disbursed=70000, asset=75000, age=24, emp="Self employed",
                              score="M-Very High Risk", hist=12, accts=6, overdue=2, delinq=2, inq=4,
                              balance=300000, sec=1, manu=45, state=13),
}


def idx(options, value):
    return options.index(value) if value in options else 0


tab1, tab2, tab3 = st.tabs(["🎯  Assess an applicant", "📈  Cost strategy", "🏦  Portfolio simulator"])

# ================================================================== TAB 1
with tab1:
    preset_name = st.radio("Start from", list(PRESETS), horizontal=True)
    p0 = PRESETS[preset_name]
    k = preset_name  # changing the key resets the widgets to the preset values

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">🏦 Loan details</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            disbursed = a.number_input("Disbursed amount (INR)", 10000, 1000000, p0["disbursed"], step=1000, key=f"d{k}")
            asset_cost = b.number_input("Asset cost (INR)", 10000, 1500000, p0["asset"], step=1000, key=f"a{k}")
            ltv = min(max(round(disbursed / asset_cost * 100, 1), 10.0), 150.0)
            st.caption(f"Loan-to-value (LTV): **{ltv:.0f}%** = loan ÷ asset cost. "
                       'ㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤ'
                       'ㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤㅤ'
                       'ㅤ')
            manufacturer = a.selectbox("Manufacturer ID", opts["manufacturer_id"],
                                       index=idx(opts["manufacturer_id"], p0["manu"]), key=f"m{k}")
            state = b.selectbox("State ID", opts["State_ID"],
                                index=idx(opts["State_ID"], p0["state"]), key=f"s{k}")
    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">👤 Borrower details</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            age = a.number_input("Age", 18, 80, p0["age"], key=f"ag{k}")
            credit_hist = b.number_input("Credit history (months)", 0, 500, p0["hist"], key=f"h{k}")
            emp = st.selectbox("Employment type", opts["Employment.Type"],
                               index=idx(opts["Employment.Type"], p0["emp"]), key=f"e{k}")
            score_desc = st.selectbox("Bureau score category", opts["PERFORM_CNS.SCORE.DESCRIPTION"],
                                      index=idx(opts["PERFORM_CNS.SCORE.DESCRIPTION"], p0["score"]), key=f"sc{k}")

    with st.container(border=True):
        st.markdown('<div class="section-title">📊 Credit behaviour</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        n_accts = c1.number_input("Number of loan accounts", 0, 100, p0["accts"], key=f"n{k}")
        overdue = c2.number_input("Overdue accounts", 0, 20, p0["overdue"], key=f"o{k}")
        delinq = c3.number_input("Delinquent accounts (last 6 months)", 0, 20, p0["delinq"], key=f"dl{k}")
        inquiries = c1.number_input("Credit inquiries", 0, 30, p0["inq"], key=f"i{k}")
        cur_balance = c2.number_input("Current balance (INR)", 0, 20000000, p0["balance"], step=10000, key=f"b{k}")
        has_secondary = c3.selectbox("Has a secondary account?", [0, 1], index=p0["sec"], key=f"se{k}")

    if st.button("⚡ Assess risk", type="primary", use_container_width=True):
        row = dict(meta["defaults"])
        for c in ["manufacturer_id", "State_ID"]:       # JSON may store these as text
            row[c] = int(row[c])
        row.update({
            "disbursed_amount": disbursed, "asset_cost": asset_cost, "ltv": ltv,
            "manufacturer_id": int(manufacturer), "State_ID": int(state), "age": age,
            "Employment.Type": emp, "PERFORM_CNS.SCORE.DESCRIPTION": score_desc,
            "credit_hist_in_months": credit_hist, "PRI.NO.OF.ACCTS": n_accts,
            "PRI.OVERDUE.ACCTS": overdue, "DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS": delinq,
            "NO.OF_INQUIRIES": inquiries, "PRI.CURRENT.BALANCE": cur_balance,
            "has_secondary_account": has_secondary,
        })
        X = pd.DataFrame([row])[meta["columns"]]
        p = float(model.predict_proba(X)[0, 1])
        st.session_state["result"] = dict(row=row, X=X, p=p)  # kept so the result stays when you change tabs

    res = st.session_state.get("result")
    if res is None:
        st.info("Pick an example (or fill in the details) and press **Assess risk**.")
    else:
        p, row, X = res["p"], res["row"], res["X"]
        reject = p >= threshold
        band = "High" if reject else ("Medium" if p >= 0.5 * threshold else "Low")
        verdict = ('<span class="verdict bad">REJECT / REFER FOR REVIEW</span>' if reject
                   else '<span class="verdict ok">✔ APPROVE</span>')
        st.markdown(
            '<div class="panel"><div class="ptitle">RISK ENGINE</div><div class="panel-grid">'
            f'<div>{gauge_html(p, threshold)}<div class="legend">White marker = approval cutoff ({threshold:.2f})</div></div>'
            f'<div class="side">{verdict}<div class="stats">'
            f'<div class="stat"><div class="l">Risk band</div><div class="n">{band}</div></div>'
            f'<div class="stat"><div class="l">Cutoff</div><div class="n">{threshold:.2f}</div></div>'
            '</div></div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="footnote" style="margin-top:8px">Risk band: High = at or above the cutoff (rejected), '
            f'Medium = at least half the cutoff, Low = below that. The probability is a model score, not an exact risk. ',
            unsafe_allow_html=True,
        )

        why = explain(model, X, row, meta["columns"])
        if why is not None and len(why):
            with st.container(border=True):
                st.markdown('<div class="section-title">🔍 Why this decision?</div>', unsafe_allow_html=True)
                order = list(why["label"])
                why["note"] = why["effect"].apply(lambda v: "raises risk" if v > 0 else "lowers risk")
                lo, hi = min(why["effect"].min(), 0.0), max(why["effect"].max(), 0.0)
                dom = [lo * 1.15, hi * 1.35]
                why["zero"] = 0.0
                base = alt.Chart(why).encode(y=alt.Y("label:N", sort=order, title=None,
                                                     axis=alt.Axis(labelLimit=260, labelFontSize=13)))
                bars = base.mark_bar(cornerRadiusEnd=5, size=22).encode(
                    x=alt.X("effect:Q", title=None, axis=None, scale=alt.Scale(domain=dom)),
                    color=alt.condition("datum.effect > 0", alt.value("#E5484D"), alt.value("#2FB67C")),
                )
                txt_up = base.transform_filter("datum.effect > 0").mark_text(
                    align="left", dx=6, fontSize=12, color="#A12020").encode(
                    x=alt.X("effect:Q", scale=alt.Scale(domain=dom)), text="note:N")
                txt_dn = base.transform_filter("datum.effect <= 0").mark_text(
                    align="left", dx=8, fontSize=12, color="#12703F").encode(
                    x=alt.X("zero:Q", scale=alt.Scale(domain=dom)), text="note:N")
                zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#0B2545").encode(
                    x=alt.X("x:Q", scale=alt.Scale(domain=dom)))
                st.altair_chart((bars + txt_up + txt_dn + zero).properties(height=44 * len(why) + 10),
                                use_container_width=True)
                up, down = why.iloc[0], why.iloc[-1]
                msg = []
                if up["effect"] > 0:
                    msg.append(f"Biggest risk driver: **{up['label']}**.")
                if down["effect"] < 0:
                    msg.append(f"Biggest protective factor: **{down['label']}**.")
                st.caption(" ".join(msg) + " Red bars raise the risk, green bars lower it; a longer bar means a bigger effect.")

# ================================================================== TAB 2
with tab2:
    st.markdown("#### How does the app choose the cutoff?")
    st.markdown(
        "The model gives every applicant a default probability. The bank must decide where to draw the line:\n"
        "- **Line too high** (reject only the riskiest): defaulters slip through, so the **red line** rises.\n"
        "- **Line too low** (reject many): good customers are turned away, so the **yellow line** rises.\n"
        "- The **dark line** is the sum of both. The best cutoff is its lowest point."
    )
    st.altair_chart(cost_chart(curve, threshold, cost_fn, cost_fp), use_container_width=True)

# ================================================================== TAB 3
with tab3:
    st.markdown("#### What is the cutoff worth to a bank?")
    n = st.slider("Number of loan applicants", 1_000, 100_000, 10_000, step=1_000)

    def cost_at(t):
        return float(curve.loc[(curve["threshold"] - t).abs().idxmin(), "cost"])

    all_cost = DEFAULT_RATE * cost_fn * n
    std_cost = cost_at(0.5) * n
    smart_cost = cost_at(threshold) * n

    s1, s2, s3 = st.columns(3)
    s1.markdown(f'<div class="sim a"><div class="l">Approve everyone</div><div class="n">{inr(all_cost)}</div>'
                f'<div class="s">expected cost</div></div>', unsafe_allow_html=True)
    s2.markdown(f'<div class="sim b"><div class="l">Standard 0.50 cutoff</div><div class="n">{inr(std_cost)}</div>'
                f'<div class="s">expected cost</div></div>', unsafe_allow_html=True)
    s3.markdown(f'<div class="sim c"><div class="l">Smart cutoff ({threshold:.2f})</div><div class="n">{inr(smart_cost)}</div>'
                f'<div class="s">expected cost</div></div>', unsafe_allow_html=True)

    saved = max(std_cost - smart_cost, 0.0)
    st.markdown(
        f'<div class="save"><div>The smart cutoff saves the bank</div><div class="big">{inr(saved)}</div>'
        f'<div>compared with the standard 0.50 cutoff, on {n:,} applicants '
        f'({inr(max(all_cost - smart_cost, 0.0))} compared with approving everyone).</div></div>',
        unsafe_allow_html=True,
    )
    bars = pd.DataFrame({
        "Strategy": ["Approve everyone", "Standard 0.50 cutoff", f"Smart cutoff ({threshold:.2f})"],
        "Cost": [all_cost, std_cost, smart_cost],
    })
    bar = alt.Chart(bars).mark_bar(cornerRadiusEnd=6, size=60).encode(
        x=alt.X("Strategy:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Cost:Q", title="Expected cost (INR)"),
        color=alt.Color("Strategy:N", legend=None, sort=None,
                        scale=alt.Scale(range=["#5B6B7F", "#C98A00", "#0E7C86"])),
    ).properties(height=280)
    st.altair_chart(bar, use_container_width=True)
    st.caption("Costs count only the two mistakes: approving a defaulter and rejecting a good customer. "
               "Estimated from out-of-fold predictions on the training data, so real results will vary.")
