"""Supermarket-app look for the Streamlit dashboard: CSS, product cards and KPI tiles.

Colours: royal blue for the brand and the model, green only for "really bought" (success),
orange for new items, grey for the simple baseline.
"""
from html import escape

BLUE, BLUE_DARK, BLUE_SOFT = "#2346C8", "#16308F", "#EAF0FF"
OK, OK_SOFT = "#14905A", "#E3F5EC"
ORANGE, ORANGE_SOFT = "#F26B1D", "#FFF0E6"
INK, MUTED, LINE = "#16203A", "#5B6582", "#DDE3F0"

DEPT_EMOJI = {
    "produce": "🥦", "dairy eggs": "🥛", "snacks": "🍿", "beverages": "🥤", "frozen": "🧊",
    "pantry": "🫙", "bakery": "🍞", "canned goods": "🥫", "deli": "🥪", "dry goods pasta": "🍝",
    "household": "🧻", "meat seafood": "🥩", "breakfast": "🥣", "personal care": "🧴",
    "babies": "🍼", "international": "🌍", "alcohol": "🍷", "pets": "🐾", "bulk": "📦",
    "missing": "🛍️", "other": "🛍️",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input {{ font-family: 'Plus Jakarta Sans', sans-serif !important; }}
.block-container {{ padding-top: 2.6rem; max-width: 1400px; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] h1 {{ color: {BLUE_DARK}; }}
h1, h2, h3 {{ font-weight: 800 !important; letter-spacing: -0.02em; color: {INK}; }}

/* hero banner */
.hero {{ background: linear-gradient(120deg, {BLUE_DARK} 0%, {BLUE} 55%, #4C7DFF 100%); color: #fff;
        border-radius: 22px; padding: 26px 30px; display: flex; justify-content: space-between; align-items: center;
        gap: 24px; box-shadow: 0 10px 30px rgba(35,70,200,.25); margin-bottom: 18px; }}
.hero h1 {{ color: #fff !important; font-size: 2.0rem; margin: 0 0 4px 0; }}
.hero p {{ color: #E3EAFF; margin: 0; font-size: 1.02rem; }}
.hero .cart {{ font-size: 3.4rem; line-height: 1; }}

/* help box */
.howto {{ background: {BLUE_SOFT}; border: 1px solid #C9D6FF; border-radius: 16px; padding: 12px 16px;
          color: {INK}; font-size: .9rem; line-height: 1.5; margin: 4px 0 14px; }}
.howto b {{ color: {BLUE_DARK}; }}

/* KPI tiles */
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 6px 0 18px; }}
.tile {{ background: #fff; border: 1px solid {LINE}; border-radius: 16px; padding: 14px 16px; }}
.tile .lbl {{ font-size: .82rem; color: {MUTED}; font-weight: 600; }}
.tile .val {{ font-size: 1.55rem; font-weight: 800; color: {INK}; margin-top: 2px; }}
.tile .sub {{ font-size: .74rem; color: {MUTED}; margin-top: 2px; }}
.tile .ico {{ float: right; font-size: 1.3rem; }}
.tile.good .val {{ color: {OK}; }}

/* section headers */
.sec {{ margin: 22px 0 10px; }}
.sec h3 {{ margin: 0 !important; font-size: 1.35rem; }}
.sec span {{ display: block; color: {MUTED}; font-size: .92rem; margin-top: 2px; }}

/* product cards */
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 18px; padding: 14px 14px 12px; position: relative;
         transition: box-shadow .15s ease; display: flex; flex-direction: column; gap: 8px; }}
.card:hover {{ box-shadow: 0 8px 24px rgba(22,32,58,.10); }}
.card.hit {{ border: 2px solid {OK}; }}
.card .top {{ display: flex; align-items: center; gap: 10px; padding-right: 64px; }}
.card .emoji {{ width: 46px; height: 46px; border-radius: 14px; background: {BLUE_SOFT}; display: flex;
                align-items: center; justify-content: center; font-size: 1.6rem; flex: none; }}
.card .name {{ font-weight: 700; color: {INK}; font-size: .98rem; line-height: 1.25; }}
.card .dept {{ display: inline-block; font-size: .72rem; font-weight: 700; color: {BLUE_DARK}; background: {BLUE_SOFT};
               padding: 2px 8px; border-radius: 999px; text-transform: capitalize; margin-top: 3px; }}
.card .chip {{ align-self: flex-start; font-size: .78rem; font-weight: 700; color: #fff; background: {BLUE};
               padding: 3px 10px; border-radius: 999px; }}
.card .chip.new {{ background: {ORANGE}; }}
.card .chip.grey {{ background: #7A849C; }}
.card .why {{ font-size: .82rem; color: #46506B; line-height: 1.35; }}
.card .badge {{ position: absolute; top: 10px; right: 10px; font-size: .72rem; font-weight: 800; color: {OK};
                background: {OK_SOFT}; padding: 3px 8px; border-radius: 999px; }}
.card .bar {{ height: 6px; background: #EDF1FA; border-radius: 99px; overflow: hidden; }}
.card .bar > div {{ height: 100%; background: linear-gradient(90deg, {BLUE}, #4C7DFF); border-radius: 99px; }}
.card .bar.new > div {{ background: linear-gradient(90deg, {ORANGE}, #FFA25C); }}

/* actual order pills */
.pills {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.pill {{ background: #fff; border: 1px solid {LINE}; border-radius: 999px; padding: 6px 12px; font-size: .84rem; color: {INK}; }}
.pill.main {{ background: {BLUE_SOFT}; border-color: {BLUE}; }}
.pill.new {{ background: {ORANGE_SOFT}; border-color: {ORANGE}; }}
.pill.bw {{ background: #F1EAFF; border-color: #7A4FD8; }}
.legend {{ font-size: .84rem; color: {MUTED}; margin: 6px 0 10px; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin: 0 4px 0 10px; vertical-align: middle; }}

/* tabs as evenly sized pill buttons (works with old and new Streamlit tab markup) */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] {{ gap: 8px; flex-wrap: wrap; border-bottom: none !important;
    box-shadow: none !important; padding-bottom: 4px; }}
.stTabs [role="tab"] {{ display: flex; align-items: center; height: 42px; padding: 0 18px !important; margin: 0 !important;
    background: #FFFFFF; border: 1px solid {LINE} !important; border-radius: 999px !important; cursor: pointer; }}
.stTabs [role="tab"] p {{ font-size: .95rem; font-weight: 600; color: {INK}; margin: 0; }}
.stTabs [role="tab"]:hover {{ border-color: {BLUE} !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {BLUE} !important; border-color: {BLUE} !important; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #FFFFFF !important; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{ display: none !important; height: 0 !important; }}
.stTabs [role="tabpanel"] {{ padding-top: 14px; }}
.stTabs div:has(> [role="tablist"]), .stTabs div:has(> [role="tablist"])::after {{ border-bottom: none !important;
    box-shadow: none !important; background-image: none !important; }}

/* sidebar buttons */
[data-testid="stSidebar"] .stButton button {{ background: {BLUE}; color: #fff; border: none; border-radius: 12px;
    height: 44px; font-weight: 700; }}
[data-testid="stSidebar"] .stButton button:hover {{ background: {BLUE_DARK}; color: #fff; }}
</style>
"""


def hero(title: str, subtitle: str) -> str:
    return (f'<div class="hero"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
            f'<div class="cart">🛒</div></div>')


def howto(html: str) -> str:
    return f'<div class="howto">{html}</div>'


def tiles(items) -> str:
    """items: list of (icon, label, value, good) or (icon, label, value, good, subtitle)."""
    out = []
    for it in items:
        ico, lbl, val, good = it[:4]
        sub = f'<div class="sub">{escape(it[4])}</div>' if len(it) > 4 else ""
        out.append(f'<div class="tile{" good" if good else ""}"><span class="ico">{ico}</span>'
                   f'<div class="lbl">{escape(lbl)}</div><div class="val">{escape(str(val))}</div>{sub}</div>')
    return f'<div class="tiles">{"".join(out)}</div>'


def section(title: str, note: str = "") -> str:
    return f'<div class="sec"><h3>{escape(title)}</h3><span>{escape(note)}</span></div>'


def cards(items: list[dict], actual: set, kind: str) -> str:
    """kind: 'list' (model probability), 'baseline' (times bought), 'new' (CF), 'together' (rules)."""
    if not items:
        return '<p class="legend">Nothing to suggest for this customer.</p>'
    top_score = max((i.get("score") or 0) for i in items) or 1
    html = []
    for it in items:
        dept = it.get("department", "")
        hit = it["product_id"] in actual
        if kind == "list":
            p = float(it.get("score") or 0)
            meta = (f'<div class="chip">{p:.0%} chance they need it</div>'
                    f'<div class="bar"><div style="width:{p:.0%}"></div></div>')
        elif kind == "baseline":
            meta = f'<div class="chip grey">Bought {int(it.get("score") or 0)} times before</div>'
        elif kind == "new":
            s = float(it.get("score") or 0) / top_score
            meta = (f'<div class="chip new">New for this customer</div>'
                    f'<div class="bar new"><div style="width:{s:.0%}"></div></div>')
        else:
            conf, lift = float(it.get("confidence") or 0), float(it.get("lift") or 0)
            meta = f'<div class="chip new">In {conf:.0%} of such baskets · {lift:.1f}× more than usual</div>'
        html.append(
            f'<div class="card{" hit" if hit else ""}">'
            + ('<div class="badge">✓ Bought</div>' if hit else "")
            + f'<div class="top"><div class="emoji">{DEPT_EMOJI.get(dept, "🛍️")}</div>'
              f'<div><div class="name">{escape(it["product_name"])}</div><span class="dept">{escape(dept)}</span></div></div>'
            + meta + f'<div class="why">💡 {escape(it["reason"])}</div></div>')
    return f'<div class="grid">{"".join(html)}</div>'


def pills(rows) -> str:
    """rows: list of (product_name, kind) with kind in main/new/bw/''."""
    return '<div class="pills">' + "".join(
        f'<span class="pill {k}">{escape(n)}</span>' for n, k in rows) + "</div>"


def legend() -> str:
    return (f'<div class="legend">Found by:'
            f'<span class="dot" style="background:{BLUE}"></span>the shopping list'
            f'<span class="dot" style="background:{ORANGE}"></span>“You might also like”'
            f'<span class="dot" style="background:#7A4FD8"></span>“Often bought with”'
            f'<span class="dot" style="background:#FFFFFF;border:1px solid {LINE}"></span>missed</div>')
