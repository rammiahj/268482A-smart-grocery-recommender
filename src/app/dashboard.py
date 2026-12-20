"""Smart Grocery Recommender: demo dashboard (Streamlit).

Uses the SAME shopping-list service as the REST API (src/api/service.py), so the dashboard
and the API always return identical results.

Tabs
  Shopping list        predicted list (replenishment) + "You might also like" (collaborative
                       filtering) + "Often bought with" (association rules), each checked
                       against what the customer actually bought next
  Purchase history     departments and most-bought items
  Model performance    replenishment models vs baselines, ablation, new-item recommenders,
                       hybrid trade-off, top association rules
  System performance   scalability and API latency / throughput (RQ5)

Requires: train, score, run_recommenders (and, for the last tab, scalability and benchmark).
Run:      streamlit run src/app/dashboard.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import duckdb
import pandas as pd
import streamlit as st

from src.api.service import GroceryService, UnknownUser
from src.config import FIGURES_DIR, PROCESSED_DIR, ROOT

st.set_page_config(page_title="Smart Grocery Recommender", page_icon="🛒", layout="wide")
REPORTS = ROOT / "reports"
P = lambda n: (PROCESSED_DIR / f"{n}.parquet").as_posix()  # noqa: E731
GREEN, GREY = "#2E7D32", "#90A4AE"
ML = {"lightgbm", "logistic_regression", "item_cf", "svd_mf", "als_mf", "assoc_rules"}


@st.cache_resource(show_spinner="Loading models and data (first time only)…")
def service() -> GroceryService:
    return GroceryService.load()


@st.cache_resource
def connect():
    con = duckdb.connect()
    con.execute(f"""
        CREATE VIEW truth AS SELECT * FROM '{P("truth_test")}';
        CREATE VIEW op AS SELECT * FROM '{P("order_products_clean")}';
        CREATE TABLE prod AS
            SELECT p.product_id, p.product_name, d.department
            FROM '{P("products")}' p JOIN '{P("departments")}' d USING (department_id);
    """)
    return con


def q(sql: str, params=None) -> pd.DataFrame:
    return connect().cursor().execute(sql, params or []).df()


def read_report(name: str):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


def bars(df: pd.DataFrame, x: str, y: str, title: str, ml=ML, fmt=".3f"):
    d = df[[y, x]].dropna().copy()
    d["type"] = d[y].map(lambda m: "Model" if m in ml else "Baseline")
    return alt.Chart(d, title=title).mark_bar().encode(
        x=alt.X(f"{x}:Q", title=None), y=alt.Y(f"{y}:N", sort="-x", title=None),
        color=alt.Color("type:N", scale=alt.Scale(domain=["Model", "Baseline"], range=[GREEN, GREY]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)],
    ).properties(height=alt.Step(30))


def show_items(items: list[dict], actual: set, value_col: str, value_label: str):
    if not items:
        st.caption("Nothing to suggest for this customer.")
        return
    df = pd.DataFrame(items)
    st.dataframe(pd.DataFrame({
        "Bought?": df["product_id"].isin(actual).map({True: "✅", False: "–"}),
        "Product": df["product_name"],
        "Department": df["department"],
        value_label: df[value_col].round(3) if value_col in df else None,
        "Why": df["reason"],
    }), hide_index=True, width="stretch", height=35 * (len(df) + 1) + 3,
        column_config={"Bought?": st.column_config.TextColumn(width="small"),
                       "Why": st.column_config.TextColumn(width="large")})


svc = service()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛒 Smart Grocery")
if "uid" not in st.session_state:
    st.session_state.uid = 87431 if 87431 in set(svc.users) else int(svc.users[0])
if st.sidebar.button("🎲 Random customer", width="stretch"):
    st.session_state.uid = int(pd.Series(svc.users).sample(1).iloc[0])
uid = int(st.sidebar.number_input("Customer ID", min_value=int(svc.users.min()), max_value=int(svc.users.max()),
                                  value=st.session_state.uid, step=1))
st.session_state.uid = uid
try:
    prof = svc.profile(uid)
except UnknownUser:
    st.warning("Unknown customer ID. Try another one.")
    st.stop()

method_label = st.sidebar.radio("Shopping-list ranking", ["LightGBM (ML model)", "Most frequent (baseline)"])
method = "lightgbm" if method_label.startswith("LightGBM") else "most_frequent"
k = st.sidebar.slider("Shopping-list length (K)", 3, 30, int(max(3, min(30, round(prof["avg_basket"])))),
                      help="Defaults to this customer's average basket size")
extras = st.sidebar.slider("Extra suggestions per section", 3, 10, 5)
st.sidebar.caption("Instacart 2017 · predicting each customer's last (held-out) order.")

# ---------------------------------------------------------------- header
st.title("Smart Grocery Shopping Recommender")
st.caption("Replenishment · personalised recommendations · frequently bought together — with a reason for every item.")
c = st.columns(5)
c[0].metric("Past orders", prof["orders"])
c[1].metric("Avg basket size", f"{prof['avg_basket']:.1f} items")
c[2].metric("Avg days between orders", f"{prof['avg_days_between_orders']:.1f}")
c[3].metric("Habit ratio", f"{prof['habit_ratio']:.0%}", help="Share of past items that were reorders")
c[4].metric("Next trip", f"in {prof['next_trip_in_days']:.0f} days")

tab_list, tab_hist, tab_models, tab_system = st.tabs(
    ["🧾 Shopping list", "📊 Purchase history", "📈 Model performance", "⚙️ System performance"])

# ---------------------------------------------------------------- shopping list
with tab_list:
    res = svc.full_list(uid, k, extras, method)
    actual = q("""SELECT t.product_id, p.product_name, p.department
                  FROM truth t JOIN prod p USING (product_id) WHERE t.user_id = ?""", [uid])
    actual_ids = set(actual.product_id)
    bought_before = set(svc.bought[svc._row(uid)].indices)
    repeats = len(actual_ids & bought_before)

    main_ids = {x["product_id"] for x in res["shopping_list"]}
    new_ids = {x["product_id"] for x in res["you_might_also_like"]}
    bw_ids = {x["product_id"] for x in res["often_bought_with"]}
    hits = len(main_ids & actual_ids)

    m = st.columns(5)
    m[0].metric("Shopping list correct", f"{hits} / {len(main_ids)}")
    m[1].metric("Precision", f"{hits / max(len(main_ids), 1):.0%}")
    m[2].metric("Recall (repeat items)", f"{hits / max(repeats, 1):.0%}",
                help="Of the items in the actual order that the customer had bought before")
    m[3].metric("New items found", len(new_ids & actual_ids), help="By “You might also like”")
    m[4].metric("Bought-together hits", len(bw_ids & actual_ids))

    st.subheader(f"🧾 Your shopping list (top {len(main_ids)}, {method_label})")
    show_items(res["shopping_list"], actual_ids, "score",
               "Probability" if method == "lightgbm" else "Times bought")

    a, b = st.columns(2)
    with a:
        st.subheader("✨ You might also like")
        st.caption("New items, from customers with similar purchases (item-based collaborative filtering).")
        show_items(res["you_might_also_like"], actual_ids, "score", "CF score")
    with b:
        st.subheader("🛒 Often bought with")
        st.caption("Association rules (FP-Growth) fired by the latest basket.")
        show_items(res["often_bought_with"], actual_ids, "confidence", "Confidence")

    st.subheader(f"Actual next order ({len(actual)} items)")
    st.caption(f"{repeats} repeat items · {len(actual) - repeats} new items. "
               "Repeat items are predictable from history; new items are much harder.")
    found_by = actual.product_id.map(lambda p: "🧾 Shopping list" if p in main_ids else "✨ Also like" if p in new_ids
                                     else "🛒 Bought with" if p in bw_ids else "–")
    st.dataframe(pd.DataFrame({
        "Found by": found_by,
        "Product": actual.product_name, "Department": actual.department,
        "Type": actual.product_id.map(lambda p: "🔁 Repeat" if p in bought_before else "🆕 New item"),
    }).sort_values(["Found by", "Type"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- history
with tab_hist:
    hist = q("""SELECT p.department, COUNT(*) AS purchases
                FROM op o JOIN prod p USING (product_id)
                WHERE o.user_id = ? AND o.split IN ('history', 'val') GROUP BY 1 ORDER BY 2 DESC""", [uid])
    fav = q("""SELECT p.product_name AS "Product", COUNT(*) AS "Times bought"
               FROM op o JOIN prod p USING (product_id)
               WHERE o.user_id = ? AND o.split IN ('history', 'val') GROUP BY 1 ORDER BY 2 DESC LIMIT 10""", [uid])
    a, b = st.columns(2)
    with a:
        st.subheader("Purchases by department")
        st.altair_chart(alt.Chart(hist).mark_bar(color=GREEN).encode(
            x=alt.X("purchases:Q", title="items bought"), y=alt.Y("department:N", sort="-x", title=None),
            tooltip=["department", "purchases"]).properties(height=alt.Step(22)), width="stretch")
    with b:
        st.subheader("Most bought items")
        st.dataframe(fav, hide_index=True, width="stretch")

# ---------------------------------------------------------------- model performance
with tab_models:
    st.header("1 · Replenishment: baselines vs ML models")
    comp = read_report("comparison_test.csv")
    if comp is not None:
        st.caption("Test set: each customer's last order, all 206K customers.")
        cols = ["method", "f1@basket", "precision@basket", "recall@basket", "hit_rate@basket", "recall@20", "pr_auc", "roc_auc"]
        st.dataframe(comp[[c for c in cols if c in comp]].round(3), hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.altair_chart(bars(comp, "f1@basket", "method", "F1@basket (shopping-list quality)"), width="stretch")
        b.altair_chart(bars(comp, "pr_auc", "method", "PR-AUC (ranking quality)"), width="stretch")
    a, b = st.columns(2)
    if (FIGURES_DIR / "11_feature_importance.png").exists():
        a.subheader("Feature importance")
        a.image(str(FIGURES_DIR / "11_feature_importance.png"))
    abl = read_report("ablation_test.csv")
    if abl is not None:
        b.subheader("Feature-group ablation")
        b.dataframe(abl[["run", "pr_auc", "f1@basket", "pr_auc_change", "f1@basket_change"]].round(4),
                    hide_index=True, width="stretch")
        b.caption("Negative change = removing that feature group hurt the model.")

    st.header("2 · New-item recommendation (RQ3)")
    rec = read_report("recommenders_new_items.csv")
    if rec is not None:
        st.caption(f"Items the customer had never bought, in their last order · "
                   f"{int(rec['users_with_new_items'].iloc[0]):,} evaluation customers.")
        cols = ["method", "precision@10", "recall@10", "hit_rate@10", "recall@20", "hit_rate@20", "catalog_coverage@10"]
        st.dataframe(rec[cols].round(4), hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.altair_chart(bars(rec, "recall@20", "method", "Recall@20 on new items"), width="stretch")
        b.altair_chart(bars(rec, "catalog_coverage@10", "method", "Catalog coverage@10", fmt=".2%"), width="stretch")

    hyb = read_report("hybrid_test.csv")
    if hyb is not None:
        st.subheader("Hybrid list: accuracy vs discovery")
        ev = hyb[hyb.users == "evaluation"]
        base = alt.Chart(ev).encode(x=alt.X("new_item_share_f:Q", title="share of list slots given to new items"))
        st.altair_chart(alt.layer(
            base.mark_line(point=True, color=GREEN).encode(y=alt.Y("f1:Q", title="F1 (whole basket)")),
            base.mark_line(point=True, color="#C8611F").encode(y=alt.Y("new_items_found_per_user:Q",
                                                                       title="new items found per customer")),
        ).resolve_scale(y="independent").properties(height=280), width="stretch")
        st.caption("Green = F1 (left axis) · orange = new items found (right axis). "
                   "Each new-item slot lowers F1, so the design keeps replenishment first and shows new items separately.")

    top_rules = read_report("association_rules_top.csv")
    if top_rules is not None:
        st.subheader("Top association rules (by lift)")
        st.dataframe(top_rules.head(15), hide_index=True, width="stretch")

# ---------------------------------------------------------------- system performance
with tab_system:
    st.header("Scalability: processing time vs data volume")
    sc = read_report("scalability.csv")
    if sc is not None:
        st.dataframe(sc.round(2), hide_index=True, width="stretch")
        st.caption("Memory column: from runs before the fix it is memory in use after each run, not the true peak.")
        long = sc.melt(id_vars="users", value_vars=["feature_engineering_s", "lightgbm_scoring_s", "item_cf_training_s"],
                       var_name="step", value_name="seconds")
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("users:Q", title="customers"), y=alt.Y("seconds:Q"), color=alt.Color("step:N", title=None),
            tooltip=["users", "step", alt.Tooltip("seconds:Q", format=".1f")]).properties(height=300), width="stretch")
    else:
        st.info("Run `python -m src.models.scalability` to fill this section.")

    st.header("API latency and throughput")
    lat, thr = read_report("api_latency.csv"), read_report("api_throughput.csv")
    if lat is not None:
        a, b = st.columns(2)
        a.subheader("Latency per function (in-process)")
        a.dataframe(lat[["function", "p50_ms", "p95_ms", "p99_ms"]].round(2), hide_index=True, width="stretch")
        a.caption(f"Service start-up: {lat['startup_seconds'].iloc[0]:.1f} s (first run builds a cache).")
        if thr is not None:
            b.subheader("HTTP throughput, /users/{id}/list")
            b.dataframe(thr[["concurrency", "requests_per_s", "p50_ms", "p95_ms"]].round(1), hide_index=True, width="stretch")
    else:
        st.info("Run `python -m src.api.benchmark` to fill this section.")
