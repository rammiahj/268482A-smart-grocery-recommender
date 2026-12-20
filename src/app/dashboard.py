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
from src.app import style
from src.config import FIGURES_DIR, PROCESSED_DIR, ROOT

st.set_page_config(page_title="Smart Grocery Recommender", page_icon="🛒", layout="wide")
st.markdown(style.CSS, unsafe_allow_html=True)
REPORTS = ROOT / "reports"
P = lambda n: (PROCESSED_DIR / f"{n}.parquet").as_posix()  # noqa: E731
GREEN, GREY = style.BLUE, "#AEB6C9"   # GREEN kept as name: model colour (royal blue)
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


svc = service()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛒 Smart Grocery")
if "uid" not in st.session_state:
    st.session_state.uid = 87431 if 87431 in set(svc.users) else int(svc.users[0])
st.sidebar.caption("Pick a customer to see what the system predicts for their next shopping trip.")
if st.sidebar.button("🎲 Show a random customer", width="stretch"):
    st.session_state.uid = int(pd.Series(svc.users).sample(1).iloc[0])
uid = int(st.sidebar.number_input("Customer ID", help="Try 87431 for a good example", min_value=int(svc.users.min()), max_value=int(svc.users.max()),
                                  value=st.session_state.uid, step=1))
st.session_state.uid = uid
try:
    prof = svc.profile(uid)
except UnknownUser:
    st.warning("Unknown customer ID. Try another one.")
    st.stop()

method_label = st.sidebar.radio("How to build the shopping list", ["Smart model (LightGBM)", "Simple rule: most bought items"],
                                help="Compare the machine-learning model with a simple rule")
method = "lightgbm" if method_label.startswith("Smart") else "most_frequent"
k = st.sidebar.slider("Items in the shopping list", 3, 30, int(max(3, min(30, round(prof["avg_basket"])))),
                      help="Defaults to this customer's average basket size")
extras = st.sidebar.slider("Extra suggestions to show", 3, 10, 5)
st.sidebar.caption("Data: Instacart 2017. The system only sees orders before the customer’s last one, then we check its predictions against that last order.")

# ---------------------------------------------------------------- header
st.markdown(style.hero(f"Hi, customer {uid} 👋",
                       f"Your next shopping trip is in {prof['next_trip_in_days']:.0f} days. "
                       "Here’s what we think you’ll need, with the reason for each item."), unsafe_allow_html=True)
st.markdown(style.tiles([
    ("🧾", "Past orders", prof["orders"], False),
    ("🧺", "Average basket", f"{prof['avg_basket']:.1f} items", False),
    ("📅", "Shops every", f"{prof['avg_days_between_orders']:.0f} days", False),
    ("🔁", "Habit ratio", f"{prof['habit_ratio']:.0%}", False),
    ("🚚", "Next trip", f"in {prof['next_trip_in_days']:.0f} days", False),
]), unsafe_allow_html=True)

tab_list, tab_hist, tab_models, tab_system = st.tabs(
    ["🧾 Shopping list", "📊 Shopping habits", "📈 How accurate is it?", "⚙️ How fast is it?"])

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

    st.markdown(style.howto(
        "<b>How to read this page:</b> the system predicts the customer’s next order from their past orders only. "
        "Cards with a <b>✓ Bought</b> badge and a green border are items the customer <b>really bought</b> next. "
        "Each card explains <b>why</b> it was suggested."), unsafe_allow_html=True)
    st.markdown(style.tiles([
        ("✅", "Correct items in the list", f"{hits} of {len(main_ids)}", hits > 0, "really bought next"),
        ("🎯", "List accuracy", f"{hits / max(len(main_ids), 1):.0%}", hits > 0, "share of the list that was bought"),
        ("🔁", "Usual items caught", f"{hits / max(repeats, 1):.0%}", hits > 0, f"of {repeats} items bought before"),
        ("✨", "New items found", len(new_ids & actual_ids), len(new_ids & actual_ids) > 0, "never bought before"),
        ("🛒", "Bought-together hits", len(bw_ids & actual_ids), len(bw_ids & actual_ids) > 0, "from the rules"),
    ]), unsafe_allow_html=True)

    st.markdown(style.section("🧾 Shopping list for the next trip", f"Items they usually buy, most likely first · {method_label}"), unsafe_allow_html=True)
    st.markdown(style.cards(res["shopping_list"], actual_ids, "list" if method == "lightgbm" else "baseline"),
                unsafe_allow_html=True)

    st.markdown(style.section("✨ You might also like", "New items that customers with similar shopping buy (collaborative filtering)"),
                unsafe_allow_html=True)
    st.markdown(style.cards(res["you_might_also_like"], actual_ids, "new"), unsafe_allow_html=True)

    st.markdown(style.section("🛒 Often bought together", "Items that usually go with what was in their last basket (association rules)"), unsafe_allow_html=True)
    st.markdown(style.cards(res["often_bought_with"], actual_ids, "together"), unsafe_allow_html=True)

    st.markdown(style.section("📦 What the customer actually bought next",
                              f"{len(actual)} items · {repeats} repeat · {len(actual) - repeats} new"), unsafe_allow_html=True)
    kind = lambda p: "main" if p in main_ids else "new" if p in new_ids else "bw" if p in bw_ids else ""  # noqa: E731
    rows = sorted(((n, kind(p)) for p, n in zip(actual.product_id, actual.product_name)), key=lambda r: r[1] == "")
    st.markdown(style.legend() + style.pills(rows), unsafe_allow_html=True)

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
    st.markdown(style.howto("<b>In short:</b> the machine-learning models (blue) beat simple rules (grey). "
                            "Higher is better on every chart."), unsafe_allow_html=True)
    st.header("1 · Usual items: model vs simple rules")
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

    st.header("2 · New items: which method finds them best?")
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
        st.subheader("Mixing new items into the list: accuracy vs discovery")
        ev = hyb[hyb.users == "evaluation"]
        base = alt.Chart(ev).encode(x=alt.X("new_item_share_f:Q", title="share of list slots given to new items"))
        st.altair_chart(alt.layer(
            base.mark_line(point=True, color=GREEN).encode(y=alt.Y("f1:Q", title="F1 (whole basket)")),
            base.mark_line(point=True, color=style.ORANGE).encode(y=alt.Y("new_items_found_per_user:Q",
                                                                       title="new items found per customer")),
        ).resolve_scale(y="independent").properties(height=280), width="stretch")
        st.caption("Blue = list accuracy (F1, left axis) · orange = new items found (right axis). "
                   "Each new-item slot lowers F1, so the design keeps replenishment first and shows new items separately.")

    top_rules = read_report("association_rules_top.csv")
    if top_rules is not None:
        st.subheader("Top association rules (by lift)")
        st.dataframe(top_rules.head(15), hide_index=True, width="stretch")

# ---------------------------------------------------------------- system performance
with tab_system:
    st.markdown(style.howto("<b>In short:</b> processing time grows in a straight line with the number of customers, "
                            "and a full personalised list is returned in about 20 ms."), unsafe_allow_html=True)
    st.header("Processing time vs number of customers")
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

    st.header("API speed: how quickly each answer comes back")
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
