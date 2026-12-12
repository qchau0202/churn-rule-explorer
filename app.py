"""Churn Rule Explorer: a small demo of PSG-M for customer retention targeting."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src import charts, data, engine

ASSETS = Path(__file__).parent / "assets"
L_MIN, L_MAX, L_STEP = 1.25, 3.0, 0.25

st.set_page_config(page_title="Churn Rule Explorer", page_icon=":material/rule:", layout="wide")

# Streamlit 1.50 replaced use_container_width=True with width="stretch"; support both.
_VER = tuple(int(p) for p in st.__version__.split(".")[:2])
if _VER < (1, 42):
    st.error(f"Streamlit {st.__version__} is too old for this app. Run: pip install -U \"streamlit>=1.42\"")
    st.stop()
STRETCH = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}



# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def fit(dataset: str, L: float):
    X, y = data.load(dataset)
    return engine.run(X, y, engine.Config(L=L))


@st.cache_data(show_spinner=False)
def load_assets():
    sweep = pd.read_csv(ASSETS / "pr_sweep.csv").drop(columns=["Unnamed: 1"], errors="ignore")
    nb = pd.read_csv(ASSETS / "net_benefit.csv").set_index("R")
    cv = {d: pd.read_csv(ASSETS / f"cv_mean_{d}.csv") for d in data.DATASETS}
    return sweep, nb, cv


sweep_all, nb_telco, cv_all = load_assets()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### :material/rule: Churn Rule Explorer")
    dataset = st.selectbox("Dataset", list(data.DATASETS), format_func=lambda d: d,
                           help="Telco is the main study. The other two are for comparison.")
    st.caption(data.DATASETS[dataset])
    method = st.selectbox("Method", engine.METHODS, help="PSG-M is the proposed method; the others are baselines.")
    st.caption(engine.DESCRIPTION[method])
    L = st.slider("Precision floor (multiple of the base churn rate)", L_MIN, L_MAX, 2.0, L_STEP, key="L",
                  help="Higher values give shorter, more precise lists that find fewer churners.")

with st.spinner("Fitting the rules on the training customers"):
    run = fit(dataset, float(L))
res = run["results"][method]
tau, base = run["tau"], run["base"]

# ------------------------------------------------------------------ header
st.title("Which customers should we contact?")
st.markdown(
    "The app mines simple rules such as *fiber optic AND month-to-month contract*, keeps only rules that are "
    "reliable, and combines a few of them into a contact list. Every number below is measured on "
    f"**{run['n_test']:,} customers the rules never saw**."
)
with st.expander("How to read this page", icon=":material/help:", expanded=False):
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Choose**  \nPick a dataset, a method and a precision floor in the sidebar.")
    c2.markdown("**2. Read the list**  \nThe Rules tab shows which customer groups are flagged and why.")
    c3.markdown("**3. Check the trade-off**  \nA stricter floor flags fewer customers, with more churners among them.")
    st.markdown(
        f"**Precision** is the share of flagged customers who really churned. **Recall** is the share of all "
        f"churners that the list finds. The floor is {L:.2f} x the base churn rate of {base:.1%}, "
        f"which is {tau:.1%} here."
    )

# --------------------------------------------------------------------- KPIs
cols = st.columns(5)
vals = [
    ("Precision floor", f"{tau:.1%}", None, "Minimum share of churners wanted among flagged customers"),
    ("Rules selected", f"{res['rules']}", None, "Number of rules in the contact list"),
    ("Customers flagged", f"{res['flagged']:.1%}", None, "Share of all customers that match at least one rule"),
    ("Churners found", f"{res['recall']:.1%}", None, "Recall on unseen customers"),
    ("List precision", "n/a" if res["rules"] == 0 else f"{res['precision']:.1%}",
     None if res["rules"] == 0 else f"{(res['precision'] - tau) * 100:+.1f} pts vs floor",
     "Precision of the flagged customers on unseen customers"),
]
for col, (label, value, delta, tip) in zip(cols, vals):
    with col.container(border=True):
        st.metric(label, value, delta, help=tip)

if res["rules"] == 0:
    st.info("No rule reaches this floor. Lower the precision floor in the sidebar.", icon=":material/info:")
elif res["floor_met"]:
    st.success("The list meets the precision floor on unseen customers.", icon=":material/check_circle:")
else:
    st.warning(
        "The list is below the precision floor on unseen customers. Only the marginal-floor methods (PSG-M, PSG-B, G-M) "
        "guarantee it on the training data, and even they can miss it slightly on new data.",
        icon=":material/warning:",
    )

# --------------------------------------------------------------------- tabs
t_rules, t_trade, t_cost, t_evid = st.tabs([
    ":material/list_alt: Rules", ":material/show_chart: Trade-off", ":material/payments: Cost", ":material/fact_check: Evidence"])

with t_rules:
    rules = res["tables"]
    if rules.empty:
        st.info("No rules to show.", icon=":material/info:")
    else:
        show = rules.copy()
        for c in ["Train precision", "Test precision", "Cumulative recall"]:
            show[c] = show[c] * 100
        show = show.rename(columns={"Train precision": "Train prec.", "Test precision": "Test prec.", "Customers flagged": "Flagged",
                                    "New churners found": "New churners", "Cumulative recall": "Cum. recall"})
        pct = dict(format="%.0f%%", min_value=0, max_value=100, width="small")
        st.dataframe(
            show, hide_index=True, **STRETCH,
            column_config={
                "Rule": st.column_config.TextColumn(width="large"),
                "Train prec.": st.column_config.ProgressColumn(**pct),
                "Test prec.": st.column_config.ProgressColumn(**pct),
                "Cum. recall": st.column_config.ProgressColumn(**pct),
                "Flagged": st.column_config.NumberColumn(width="small", help="Customers matching the rule (test set)"),
                "New churners": st.column_config.NumberColumn(width="small", help="Churners not already found by earlier rules"),
            },
        )
        st.caption("Rules are listed in selection order. A customer matches a rule when every condition holds. "
                   "Q1 to Q4 are quartiles of a numeric attribute (Q1 is the lowest quarter).")
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.plotly_chart(charts.cumulative(rules), **STRETCH)
        with right:
            st.markdown("**Reading the chart**")
            st.markdown("Bars show how many churners each rule adds beyond the earlier rules. "
                        "The line shows the share of all churners found so far. Later rules usually add little.")

with t_trade:
    sweep = sweep_all[sweep_all.dataset == dataset]
    shown = st.multiselect("Methods to compare", [m for m in engine.METHODS if m in set(sweep.method)],
                           default=["PSG-M", "PSG-B", "G-M", "PSG", "Weighted covering", "Tree leaves"])
    live = (res["recall"], res["precision"]) if res["rules"] else None
    st.plotly_chart(charts.tradeoff(sweep, shown, live, f"Current setting: {method}, floor {L:.2f}x"), **STRETCH)
    st.caption("Each line connects the results for floors from 1.25x to 2.5x the base rate (cross-validation means). "
               "Up and to the right is better. The diamond is the current setting measured on the held-out customers, so it can "
               "sit slightly off its line.")

with t_cost:
    st.markdown("A retention offer costs money, so the floor should reflect what a retained customer is worth.")
    a, b, c = st.columns(3)
    cost = a.number_input("Cost of one contact", min_value=0.1, value=10.0, step=0.5)
    value = b.number_input("Value of a retained customer", min_value=1.0, value=60.0, step=5.0)
    success = c.slider("Offer success rate", 0.05, 1.0, 0.35, 0.05, format="%.2f")
    R = success * value / cost
    breakeven = 1 / R
    suggested = breakeven / base
    gain = 1000 * (res["recall"] * base * success * value - res["flagged"] * cost)
    m1, m2, m3 = st.columns(3)
    with m1.container(border=True):
        st.metric("Break-even precision", f"{breakeven:.1%}", help="A contacted group pays for itself only above this churn share")
    with m2.container(border=True):
        st.metric("Matching floor multiple", f"{suggested:.2f}x", help="Break-even precision divided by the base churn rate")
    with m3.container(border=True):
        st.metric("Expected gain per 1,000 customers", f"{gain:,.0f}",
                  help="Current method and floor, on unseen customers, using the three inputs above")
    if suggested < 1:
        st.warning("Break-even precision is below the base churn rate: contacting everyone already pays off.", icon=":material/warning:")
    else:
        target = min(max(round(suggested / L_STEP) * L_STEP, L_MIN), L_MAX)
        st.button("Apply this floor", icon=":material/tune:", on_click=lambda t=target: st.session_state.update(L=t),
                  help=f"Sets the slider to {target:.2f}x")
    if dataset == "Telco":
        st.markdown("**Illustration on Telco:** net benefit of each method when its floor equals the break-even precision.")
        st.plotly_chart(charts.net_benefit(nb_telco, ["PSG-M", "PSG-B", "G-M", "Tree leaves", "Jaccard filter", "Weighted covering", "PSG", "contact all"]),
                        **STRETCH)
        st.caption("Training-split estimates with an assumed constant success rate. PSG-M is never negative, but it is not the best. "
                   "PSG-B is exploratory and has no confidence interval.")

with t_evid:
    st.markdown(f"Cross-validation results for **{dataset}** (5 x 5 folds, all fitting inside each fold). Floor: 2 x base churn rate.")
    cv = cv_all[dataset].copy()
    cv = cv[["method", "recall", "precision", "flagged", "n_rules", "floor_met"]].rename(columns={
        "method": "Method", "recall": "Recall", "precision": "Precision", "flagged": "Flagged",
        "n_rules": "Rules", "floor_met": "Folds meeting floor"})
    st.dataframe(cv, hide_index=True, **STRETCH, column_config={
        c: st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)
        for c in ["Recall", "Precision", "Flagged", "Folds meeting floor"]})
    st.markdown("**What this shows**")
    st.markdown(
        "- Without the marginal floor, rule lists miss the precision floor in every Telco and Bank fold.\n"
        "- The marginal floor fixes precision, but it finds fewer churners than methods that flag more customers.\n"
        "- At the same precision, PSG-M is not better than G-M, and PSG-B (exploratory) is slightly better on Telco.\n"
        "- The datasets are fictional, artificial or of unverified origin, so the rules describe associations, not causes."
    )
