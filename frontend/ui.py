import streamlit as st
import pandas as pd
import numpy as np
from backend.portfolio import classify_risk, classify_esg


def inject_apple_theme():
    st.markdown(
        """
        <style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #060c1a;
  --surface: rgba(13, 28, 64, 0.95);
  --surface-strong: #0d1c40;
  --border: rgba(77, 159, 255, 0.18);
  --text: #e8edf8;
  --muted: #7b90b8;
  --accent: #4d9fff;
  --accent-soft: rgba(77, 159, 255, 0.12);
  --green: #34c759;
  --shadow: 0 20px 60px rgba(0, 0, 0, 0.5);
  --radius: 24px;
}

/* ── App background ── */
.stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse at top left, rgba(30,80,200,0.2), transparent 40%),
    radial-gradient(ellipse at bottom right, rgba(0,40,130,0.25), transparent 45%),
    linear-gradient(160deg, #060c1a 0%, #091428 50%, #0a1832 100%) !important;
  color: var(--text) !important;
  font-family: 'Inter', sans-serif;
}

/* ── Header ── */
[data-testid="stHeader"] {
  background: rgba(6, 12, 26, 0.85) !important;
  backdrop-filter: blur(16px);
  border-bottom: 1px solid var(--border);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: rgba(8, 16, 38, 0.97) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
  color: var(--text) !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
  color: var(--muted) !important;
}

/* ── All text globally ── */
h1, h2, h3, h4, h5, h6, p, span, div, label {
  color: var(--text) !important;
}
.stMarkdown, .stMarkdown p, .stMarkdown li {
  color: var(--text) !important;
}
.stCaption, [data-testid="stCaptionContainer"] {
  color: var(--muted) !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
  background: rgba(13, 28, 64, 0.6) !important;
  border-radius: 14px;
  padding: 4px;
  border: 1px solid var(--border);
}
[data-testid="stTabs"] [role="tab"] {
  color: var(--muted) !important;
  border-radius: 10px;
  font-weight: 500;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  background: var(--accent-soft) !important;
  color: var(--accent) !important;
  font-weight: 600;
}
[data-testid="stTabContent"] {
  background: transparent !important;
}

/* ── Inputs, selects, number inputs ── */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
.stNumberInput > div > div,
.stTextInput > div > div,
textarea {
  background: rgba(13, 28, 64, 0.8) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="select"] input,
.stTextInput input,
.stNumberInput input {
  color: var(--text) !important;
  -webkit-text-fill-color: var(--text) !important;
  background: transparent !important;
}

/* ── Radio buttons ── */
.stRadio label {
  background: rgba(13, 28, 64, 0.7) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 12px;
  padding: 0.5rem 0.8rem;
}
.stRadio label:hover {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
}

/* ── Sliders ── */
[data-testid="stSlider"] * {
  color: var(--text) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  background: var(--accent) !important;
}

/* ── Buttons ── */
.stButton > button {
  background: linear-gradient(135deg, #1a3a8f, #0d2060) !important;
  color: #ffffff !important;
  border: 1px solid rgba(77,159,255,0.35) !important;
  border-radius: 999px;
  padding: 0.72rem 1.4rem;
  font-weight: 600;
  box-shadow: 0 8px 24px rgba(0,0,0,0.4);
}
.stButton > button:hover {
  background: linear-gradient(135deg, #2048b0, #1a3a8f) !important;
  border-color: var(--accent) !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
  background: rgba(13, 28, 64, 0.7) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
}
[data-testid="stExpander"] summary {
  color: var(--text) !important;
  font-weight: 600;
}
[data-testid="stExpander"] * {
  color: var(--text) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
  background: rgba(13, 28, 64, 0.85) !important;
  border: 1px solid var(--border) !important;
  border-radius: 20px;
  padding: 1rem;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; }

/* ── Custom cards ── */
.hero-card {
  background: linear-gradient(135deg, rgba(13,28,64,0.95), rgba(9,20,48,0.9));
  border: 1px solid var(--border);
  border-radius: 30px;
  padding: 2rem 2.4rem;
  box-shadow: var(--shadow);
  margin-bottom: 1.4rem;
}
.hero-eyebrow {
  display: inline-block;
  padding: 0.35rem 0.85rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 0.82rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  margin-bottom: 0.9rem;
}
.hero-subtitle {
  margin-top: 0.6rem;
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--text) !important;
}
.hero-description {
  margin-top: 0.5rem;
  font-size: 0.95rem;
  line-height: 1.7;
  color: var(--muted) !important;
  max-width: 680px;
}
.metric-card {
  background: rgba(13, 28, 64, 0.85);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 1rem 1.1rem;
  box-shadow: 0 8px 24px rgba(0,0,0,0.3);
  min-height: 130px;
}
.metric-card-label {
  font-size: 0.85rem;
  color: var(--muted);
  margin-bottom: 0.5rem;
}
.metric-card-value {
  font-size: clamp(1.2rem, 1.8vw, 2rem);
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.03em;
}
.green-card {
  background: linear-gradient(135deg, rgba(52,199,89,0.15), rgba(52,199,89,0.06));
  border: 1px solid rgba(52,199,89,0.25);
  border-radius: 20px;
  padding: 1rem 1.2rem;
}
.green-card-title {
  font-size: 0.9rem;
  font-weight: 700;
  color: #34c759;
  margin-bottom: 0.5rem;
}
.green-card-line {
  font-size: 0.95rem;
  color: #a8f0bb;
  line-height: 1.6;
}
.section-title {
  font-size: 1.3rem;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.03em;
  margin: 1.2rem 0 0.7rem 0;
}
.warning-text {
  color: #ff6b6b;
  font-size: 0.9rem;
  font-weight: 700;
}
.sidebar-profile { margin: 0.04rem 0 0.45rem 0; }
.sidebar-company-name {
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--text);
  margin: 0 0 0.08rem 0;
}
.sidebar-company-name.sin-stock { color: #ff6b6b; }
.sidebar-company-line {
  font-size: 0.92rem;
  color: var(--muted);
  margin: 0;
}

/* ── Tables ── */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
  background: rgba(13,28,64,0.85) !important;
  border: 1px solid var(--border) !important;
  border-radius: 18px !important;
}
[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
  color: var(--text) !important;
  background: transparent !important;
}

/* ── Alerts / info boxes ── */
.stAlert {
  background: rgba(13,28,64,0.85) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  color: var(--text) !important;
}

/* ── Dropdown popover ── */
div[data-baseweb="popover"] *,
ul[role="listbox"],
li[role="option"] {
  background: #0d1c40 !important;
  color: var(--text) !important;
}
li[role="option"]:hover {
  background: var(--accent-soft) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #060c1a; }
::-webkit-scrollbar-thumb { background: rgba(77,159,255,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── Block container ── */
.block-container {
  padding-top: 2rem;
  padding-bottom: 2rem;
}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
<div class="hero-card">
  <div class="hero-eyebrow">Sustainable Portfolio Intelligence</div>
  <h1 class="hero-title">
    <span style="color:#4d9fff;font-size:clamp(2.8rem,5vw,4.2rem);font-weight:800;letter-spacing:-0.05em;">ESG</span><span
    style="color:#34c759;font-size:clamp(2.8rem,5vw,4.2rem);font-weight:800;letter-spacing:-0.05em;">enius</span>
  </h1>
  <p class="hero-subtitle">Invest smarter. Invest greener.</p>
  <p class="hero-description">
    Build a personalised two-asset portfolio optimised for your risk profile and ESG values — powered by mean-variance theory
    and real market data. Complete your investor profile in the first tab, enter your stocks in the sidebar, then hit
    <strong style="color:#4d9fff;">Run portfolio optimisation</strong>.
  </p>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def render_metric_card(column, label, value):
    column.markdown(
        f"""<div class="metric-card">
<div class="metric-card-label">{label}</div>
<div class="metric-card-value">{value}</div>
</div>""",
        unsafe_allow_html=True,
    )


def render_green_cost_card(sharpe_gap, esg_gain):
    st.markdown(
        f"""<div class="green-card">
<div class="green-card-title">Green Cost Calculator</div>
<div class="green-card-line"><strong>Sharpe ratio difference:</strong> {sharpe_gap:+.3f}</div>
<div class="green-card-line"><strong>ESG score gain:</strong> {esg_gain:+.2f} points</div>
<div class="green-card-line"><strong>Formula:</strong> Tangency Sharpe ratio - Recommended Sharpe ratio</div>
</div>""",
        unsafe_allow_html=True,
    )


def render_sin_warning():
    st.sidebar.markdown('<div class="warning-text">This is not green.</div>', unsafe_allow_html=True)


def render_sidebar_company_profile(profile, selected_sin_industries, esg_details=None):
    if not profile:
        if esg_details:
            esg_html = (
                f'<div class="sidebar-company-line">ESG: {esg_details["ESG"]:.3f}</div>'
                f'<div class="sidebar-company-line">E: {esg_details["E"]:.3f} | S: {esg_details["S"]:.3f} | G: {esg_details["G"]:.3f}</div>'
            )
        else:
            esg_html = (
                '<div class="sidebar-company-line">ESG: Unavailable</div>'
                '<div class="sidebar-company-line">E: Unavailable | S: Unavailable | G: Unavailable</div>'
            )
        st.sidebar.markdown(
            f'<div class="sidebar-profile"><div class="sidebar-company-line">Sector: Unavailable</div><div class="sidebar-company-line">Industry: Unavailable</div>{esg_html}</div>',
            unsafe_allow_html=True,
        )
        return

    is_sin = profile["industry"] in selected_sin_industries
    company_class = "sidebar-company-name sin-stock" if is_sin else "sidebar-company-name"
    warning_html = '<div class="warning-text">This is not green.</div>' if is_sin else ""
    if esg_details:
        esg_html = (
            f'<div class="sidebar-company-line">ESG: {esg_details["ESG"]:.3f}</div>'
            f'<div class="sidebar-company-line">E: {esg_details["E"]:.3f} | S: {esg_details["S"]:.3f} | G: {esg_details["G"]:.3f}</div>'
        )
    else:
        esg_html = (
            '<div class="sidebar-company-line">ESG: Unavailable</div>'
            '<div class="sidebar-company-line">E: Unavailable | S: Unavailable | G: Unavailable</div>'
        )

    st.sidebar.markdown(
        f"""<div class="sidebar-profile">
{warning_html}
<div class="{company_class}">{profile['name']}</div>
<div class="sidebar-company-line">Sector: {profile['sector']}</div>
<div class="sidebar-company-line">Industry: {profile['industry']}</div>
{esg_html}
</div>""",
        unsafe_allow_html=True,
    )


def style_table(df):
    df = df.reset_index(drop=True)
    return (
        df.style
        .hide(axis="index")
        .set_table_styles(
            [
                {
                    "selector": "table",
                    "props": [
                        ("width", "100%"),
                        ("border-collapse", "separate"),
                        ("border-spacing", "0"),
                        ("background", "#ffffff"),
                        ("color", "#111827"),
                        ("border", "1px solid rgba(15, 23, 42, 0.08)"),
                        ("border-radius", "18px"),
                        ("overflow", "hidden"),
                        ("box-shadow", "0 10px 30px rgba(15, 23, 42, 0.05)"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background", "#f8fafc"),
                        ("color", "#111827"),
                        ("font-weight", "600"),
                        ("text-align", "left"),
                        ("padding", "12px 14px"),
                        ("border-bottom", "1px solid rgba(15, 23, 42, 0.08)"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("background", "#ffffff"),
                        ("color", "#111827"),
                        ("padding", "12px 14px"),
                        ("border-bottom", "1px solid rgba(15, 23, 42, 0.06)"),
                    ],
                },
            ]
        )
    )


def render_table(df):
    st.markdown(style_table(df).to_html(), unsafe_allow_html=True)


def render_recommendation_summary(
    ticker1, ticker2, recommended, tangency, complete_portfolio,
    market_data, composite1, composite2, gamma, lambda_raw_avg,
    w_e, w_s, w_g, investment_amount, risk_free_rate, profile1, profile2, esg1, esg2,
):
    sharpe_gap = tangency["Sharpe_Ratio"] - recommended["Sharpe_Ratio"]
    esg_gain = recommended["ESG_Score"] - tangency["ESG_Score"]

    esg_ok = (composite1 is not None and composite1 >= 45) or (composite2 is not None and composite2 >= 45)
    green_cost_ok = abs(sharpe_gap) <= 0.15
    return_ok = recommended["Expected_Return"] > risk_free_rate + 0.02

    if esg_ok and green_cost_ok and return_ok:
        verdict, verdict_color, verdict_bg, verdict_border = (
            "Proceed with Confidence", "#166534", "rgba(52,199,89,0.1)", "rgba(52,199,89,0.3)"
        )
    elif esg_ok or (green_cost_ok and return_ok):
        verdict, verdict_color, verdict_bg, verdict_border = (
            "Proceed with Awareness", "#92400e", "rgba(245,158,11,0.1)", "rgba(245,158,11,0.3)"
        )
    else:
        verdict, verdict_color, verdict_bg, verdict_border = (
            "Consider Alternatives", "#991b1b", "rgba(239,68,68,0.1)", "rgba(239,68,68,0.3)"
        )

    risk_label = classify_risk(gamma)
    esg_label = classify_esg(lambda_raw_avg)
    dim_weights = {"E": w_e, "S": w_s, "G": w_g}
    primary_dim = max(dim_weights, key=dim_weights.get)
    dim_full = {"E": "Environmental", "S": "Social", "G": "Governance"}
    primary_focus = dim_full[primary_dim]

    rec_ret = recommended["Expected_Return"] * 100
    rec_vol = recommended["Risk_SD"] * 100
    rec_sharpe = recommended["Sharpe_Ratio"]
    rec_esg = recommended["ESG_Score"]
    rec_w1 = recommended["Weight_Asset1"] * 100
    rec_w2 = recommended["Weight_Asset2"] * 100
    tan_sharpe = tangency["Sharpe_Ratio"]

    align1_label = (
        "strong alignment" if (composite1 and composite1 >= 70)
        else ("moderate alignment" if (composite1 and composite1 >= 45) else "weak alignment")
    )
    align2_label = (
        "strong alignment" if (composite2 and composite2 >= 70)
        else ("moderate alignment" if (composite2 and composite2 >= 45) else "weak alignment")
    )

    if abs(sharpe_gap) < 0.02:
        green_cost_text = "at virtually no cost to risk-adjusted performance"
    elif sharpe_gap > 0:
        green_cost_text = (
            f"accepting a modest {abs(sharpe_gap):.3f} Sharpe ratio reduction "
            f"for a {esg_gain:+.2f} point ESG gain"
        )
    else:
        green_cost_text = f"while actually improving the Sharpe ratio by {abs(sharpe_gap):.3f}"

    sector1 = (profile1.get("sector") or "—") if profile1 else "—"
    sector2 = (profile2.get("sector") or "—") if profile2 else "—"

    amount_str = ""
    if investment_amount > 0:
        amt1 = investment_amount * recommended["Weight_Asset1"]
        amt2 = investment_amount * recommended["Weight_Asset2"]
        amount_str = (
            f" Investing <strong>${investment_amount:,.0f}</strong> here means "
            f"<strong>${amt1:,.2f}</strong> in {ticker1} and <strong>${amt2:,.2f}</strong> in {ticker2}."
        )

    points = []
    if rec_sharpe > 0.5:
        points.append(
            f"Strong risk-adjusted return — Sharpe of {rec_sharpe:.3f} indicates attractive reward per unit of risk."
        )
    else:
        points.append(
            f"Moderate risk-adjusted return — consider whether {rec_ret:.2f}% expected return justifies {rec_vol:.2f}% volatility."
        )
    if abs(sharpe_gap) < 0.05:
        points.append("Minimal green cost — your ESG preferences are financially compatible with this portfolio.")
    elif sharpe_gap > 0.1:
        points.append(
            f"Green cost of {sharpe_gap:.3f} SR — this reflects a conscious values-vs-returns trade-off."
        )
    if composite1 is not None and composite1 >= 70:
        points.append(f"{ticker1} is a high-compatibility holding — its ESG profile closely mirrors your stated values.")
    if composite2 is not None and composite2 >= 70:
        points.append(f"{ticker2} is a high-compatibility holding — its ESG profile closely mirrors your stated values.")
    if composite1 is not None and composite1 < 45:
        points.append(
            f"Review {ticker1} (compatibility {composite1:.1f}/100) — check the Alternative Recommendations for better-aligned options."
        )
    if composite2 is not None and composite2 < 45:
        points.append(
            f"Review {ticker2} (compatibility {composite2:.1f}/100) — check the Alternative Recommendations for better-aligned options."
        )
    if market_data["corr"] < 0.3:
        points.append(
            f"Low asset correlation ({market_data['corr']:.2f}) — strong diversification benefit in this pairing."
        )
    elif market_data["corr"] > 0.7:
        points.append(
            f"High correlation ({market_data['corr']:.2f}) — consider adding a third uncorrelated asset for stronger diversification."
        )

    points_html = "".join(
        f'<div style="display:flex;gap:0.6rem;align-items:flex-start;margin-bottom:0.4rem;">'
        f'<span style="color:#0071e3;font-weight:700;flex-shrink:0;">→</span>'
        f'<span style="font-size:0.92rem;line-height:1.6;color:#a8b8d8;">{p}</span></div>'
        for p in points[:6]
    )

    st.markdown(
        f"""<div style="background:rgba(13,28,64,0.85);
border:1px solid rgba(77,159,255,0.18);border-radius:28px;padding:2rem 2.2rem;
box-shadow:0 20px 60px rgba(0,0,0,0.4);margin-top:0.5rem;">

  <div style="display:flex;align-items:center;gap:1rem;margin-bottom:1.6rem;flex-wrap:wrap;">
    <div style="background:{verdict_bg};border:1.5px solid {verdict_border};border-radius:14px;
         padding:0.55rem 1.2rem;">
      <span style="font-size:1rem;font-weight:700;color:{verdict_color};">{verdict}</span>
    </div>
    <div style="font-size:0.82rem;color:#7b90b8;font-weight:500;">Portfolio recommendation summary</div>
  </div>

  <div style="margin-bottom:1.4rem;">
    <div style="font-size:0.74rem;font-weight:700;color:#0071e3;letter-spacing:0.07em;margin-bottom:0.5rem;">RECOMMENDED ALLOCATION</div>
    <p style="font-size:0.96rem;line-height:1.8;color:#e8edf8;margin:0;">
      As a <strong>{risk_label}</strong>, <strong>{esg_label}</strong> investor with a primary focus on
      <strong>{primary_focus}</strong>, your optimal portfolio allocates <strong>{rec_w1:.1f}%</strong> to
      <strong>{ticker1}</strong> ({sector1}) and <strong>{rec_w2:.1f}%</strong> to <strong>{ticker2}</strong> ({sector2}).
      Expected annual return: <strong>{rec_ret:.2f}%</strong> at <strong>{rec_vol:.2f}%</strong> annualised volatility
      (Sharpe ratio: <strong>{rec_sharpe:.3f}</strong>).{amount_str}
    </p>
  </div>

  <div style="margin-bottom:1.4rem;">
    <div style="font-size:0.74rem;font-weight:700;color:#5e5ce6;letter-spacing:0.07em;margin-bottom:0.5rem;">RISK &amp; SUSTAINABILITY BALANCE</div>
    <p style="font-size:0.96rem;line-height:1.8;color:#e8edf8;margin:0;">
      Your ESG-adjusted portfolio achieves a combined ESG score of <strong>{rec_esg:.2f}</strong>,
      {green_cost_text}.
      The pure financial optimum (tangency portfolio) offers a Sharpe ratio of <strong>{tan_sharpe:.3f}</strong>
      vs. <strong>{rec_sharpe:.3f}</strong> for your ESG-weighted portfolio —
      reflecting your sustainability commitment of <strong>{lambda_raw_avg:.1f}/4</strong>.
    </p>
  </div>

  <div style="margin-bottom:1.4rem;">
    <div style="font-size:0.74rem;font-weight:700;color:#34c759;letter-spacing:0.07em;margin-bottom:0.5rem;">ESG COMPATIBILITY</div>
    <p style="font-size:0.96rem;line-height:1.8;color:#e8edf8;margin:0;">
      <strong>{ticker1}</strong> shows <strong>{align1_label}</strong> with your ESG profile
      {f"(score: {composite1:.1f}/100)" if composite1 is not None else "(data unavailable)"}.
      <strong>{ticker2}</strong> shows <strong>{align2_label}</strong>
      {f"(score: {composite2:.1f}/100)" if composite2 is not None else "(data unavailable)"}.
      Your {primary_focus} emphasis ({dim_weights[primary_dim]:.0%} weight) is the primary lens
      through which these holdings are evaluated.
    </p>
  </div>

  <div>
    <div style="font-size:0.74rem;font-weight:700;color:#a8b8d8;letter-spacing:0.07em;margin-bottom:0.65rem;">KEY TAKEAWAYS</div>
    {points_html}
  </div>

</div>""",
        unsafe_allow_html=True,
    )
