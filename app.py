import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from backend.portfolio import (
    SIN_INDUSTRIES, ESG_DEFAULT_SOURCE, weighted_esg,
    _ticker_variants, load_esg_data_from_path, load_esg_data_from_uploaded,
    fetch_ticker_profile, fetch_market_data, fetch_universe_returns,
    find_sustainable_alternatives, portfolio_return, portfolio_variance,
    portfolio_esg, esg_utility_function, build_portfolio_table,
    select_recommended_portfolio, select_max_sharpe_portfolio,
    build_complete_portfolio, classify_risk, classify_esg,
    make_frontier_figure, make_cml_figure, make_esg_tradeoff_figure,
    make_esg_efficient_frontier_figure, make_price_history_figure,
    compute_portfolio_compatibility,
)
from frontend.ui import (
    inject_apple_theme, render_hero, render_section_title, render_metric_card,
    render_green_cost_card, render_sidebar_company_profile,
    render_table, render_recommendation_summary,
)

st.set_page_config(page_title="ESGenius", page_icon="🌿", layout="wide")

inject_apple_theme()
render_hero()

# ── Session state defaults ────────────────────────────────────
_q_defaults = {
    "q_exp":       "B: Basic knowledge (e.g. savings, ETFs)",
    "q_goal":      "C: Grow my wealth steadily",
    "q_horizon":   "C: 3–7 years",
    "q_safety":    "C: 3–6 months",
    "q_r1":        "A: Return 5%, Risk 5%, ESG 60",
    "q_r2":        "A: Return 6%, Risk 7%, ESG 60",
    "q_r3":        "A: Return 7%, Risk 9%, ESG 60",
    "q_drop":      "C: Do nothing and wait for recovery",
    "q_esg_focus": "D: All equally",
    "q_esg_imp":   "B: ESG is a minor consideration",
    "q_esg_att":   "B: Some (e.g. tobacco, weapons)",
}
for _k, _v in _q_defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════

st.sidebar.markdown("### ESG Data")
uploaded_esg_file = st.sidebar.file_uploader(
    "Upload ESG file",
    type=["csv", "xlsx", "xls"],
    help="Optional. If empty, the app uses the default GitHub ESG file.",
)
st.sidebar.caption("Expected fields: `ticker`, `fieldid` (4/5/6), `valuescore`.")

if uploaded_esg_file is not None:
    esg_filtered_df, esg_scores_df, esg_lookup = load_esg_data_from_uploaded(uploaded_esg_file)
else:
    esg_filtered_df, esg_scores_df, esg_lookup = load_esg_data_from_path(ESG_DEFAULT_SOURCE)

# ── Scoring (from Investor Profile tab) ──────────────────────
_abcd = {"A": 1, "B": 2, "C": 3, "D": 4}
_ab   = {"A": 1, "B": 4}

risk_scores = [
    _abcd[st.session_state["q_exp"][0]],
    _abcd[st.session_state["q_goal"][0]],
    _abcd[st.session_state["q_horizon"][0]],
    _abcd[st.session_state["q_safety"][0]],
    _ab[st.session_state["q_r1"][0]],
    _ab[st.session_state["q_r2"][0]],
    _ab[st.session_state["q_r3"][0]],
    _abcd[st.session_state["q_drop"][0]],
]
risk_avg = sum(risk_scores) / len(risk_scores)
gamma = 10 - 2 * risk_avg
gamma = max(2.0, min(8.0, gamma))

esg_scores_list = [
    _abcd[st.session_state["q_esg_imp"][0]],
    _abcd[st.session_state["q_esg_att"][0]],
]
esg_avg = sum(esg_scores_list) / len(esg_scores_list)
lambda_raw_avg = esg_avg
lambda_esg = (esg_avg - 1) / 300

_esg_focus_weights = {
    "A: Environmental (climate, emissions)": (1.0, 0.0, 0.0),
    "B: Social (labour, diversity)":         (0.0, 1.0, 0.0),
    "C: Governance (ethics, transparency)":  (0.0, 0.0, 1.0),
    "D: All equally":                        (1/3, 1/3, 1/3),
}
w_e, w_s, w_g = _esg_focus_weights[st.session_state["q_esg_focus"]]

if st.session_state["q_esg_att"][0] != "A":
    sin_stock_exclusions = st.sidebar.multiselect(
        "Exclude these sin industries",
        SIN_INDUSTRIES,
        default=[],
    )
else:
    sin_stock_exclusions = []

# ── Asset Inputs ──────────────────────────────────────────────
st.sidebar.header("Asset Inputs")
ticker1 = st.sidebar.text_input("Ticker for Asset 1", value="AAPL").strip().upper()
profile1 = fetch_ticker_profile(ticker1)
esg1_data = None
for key in _ticker_variants(ticker1):
    esg1_data = esg_lookup.get(key)
    if esg1_data is not None:
        break
if esg1_data is not None:
    esg1_data = dict(esg1_data)
    esg1_data["ESG"] = weighted_esg(esg1_data["E"], esg1_data["S"], esg1_data["G"], w_e, w_s, w_g)
if esg1_data is None or pd.isna(esg1_data.get("E")) or pd.isna(esg1_data.get("S")) or pd.isna(esg1_data.get("G")):
    st.sidebar.caption(f"ESG data unavailable for {ticker1 or 'Asset 1'}. Enter E, S, G manually.")
    e1_manual = st.sidebar.slider(f"E score for {ticker1 or 'Asset 1'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="e1_manual")
    s1_manual = st.sidebar.slider(f"S score for {ticker1 or 'Asset 1'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="s1_manual")
    g1_manual = st.sidebar.slider(f"G score for {ticker1 or 'Asset 1'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="g1_manual")
    esg1_data = {
        "E": e1_manual,
        "S": s1_manual,
        "G": g1_manual,
        "ESG": weighted_esg(e1_manual, s1_manual, g1_manual, w_e, w_s, w_g),
    }
if ticker1:
    render_sidebar_company_profile(profile1, sin_stock_exclusions, esg1_data)

ticker2 = st.sidebar.text_input("Ticker for Asset 2", value="MSFT").strip().upper()
profile2 = fetch_ticker_profile(ticker2)
esg2_data = None
for key in _ticker_variants(ticker2):
    esg2_data = esg_lookup.get(key)
    if esg2_data is not None:
        break
if esg2_data is not None:
    esg2_data = dict(esg2_data)
    esg2_data["ESG"] = weighted_esg(esg2_data["E"], esg2_data["S"], esg2_data["G"], w_e, w_s, w_g)
if esg2_data is None or pd.isna(esg2_data.get("E")) or pd.isna(esg2_data.get("S")) or pd.isna(esg2_data.get("G")):
    st.sidebar.caption(f"ESG data unavailable for {ticker2 or 'Asset 2'}. Enter E, S, G manually.")
    e2_manual = st.sidebar.slider(f"E score for {ticker2 or 'Asset 2'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="e2_manual")
    s2_manual = st.sidebar.slider(f"S score for {ticker2 or 'Asset 2'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="s2_manual")
    g2_manual = st.sidebar.slider(f"G score for {ticker2 or 'Asset 2'}", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="g2_manual")
    esg2_data = {
        "E": e2_manual,
        "S": s2_manual,
        "G": g2_manual,
        "ESG": weighted_esg(e2_manual, s2_manual, g2_manual, w_e, w_s, w_g),
    }
if ticker2:
    render_sidebar_company_profile(profile2, sin_stock_exclusions, esg2_data)

lookback_years = st.sidebar.slider(
    "Historical lookback period (years)",
    min_value=1.0,
    max_value=10.0,
    value=3.0,
    step=1.0,
)
period = f"{int(lookback_years)}y"
esg1 = esg1_data["ESG"] if esg1_data is not None else np.nan
esg2 = esg2_data["ESG"] if esg2_data is not None else np.nan

investment_amount = st.sidebar.number_input("Total amount to invest (optional)", min_value=0.0, value=0.0, step=100.0)
risk_free_rate_pct = st.sidebar.slider("Risk-free rate (%)", min_value=0.0, max_value=10.0, value=2.0, step=0.1)
risk_free_rate = risk_free_rate_pct / 100

run_button = st.sidebar.button("Run portfolio optimisation")

# ═══════════════════════════════════════════════════════════════
# MAIN OUTPUT
# ═══════════════════════════════════════════════════════════════

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Investor Profile",
    "🏠 Dashboard",
    "📊 Portfolio Analysis",
    "🌿 ESG Breakdown",
    "🔍 Alternative Stocks",
    "🎯 Your Compatibility Score",
])

# ── Tab 0: Investor Profile ──────────────────────────────────
with tab0:
    st.caption(
        "Complete your investor profile below. "
        "Your answers shape the portfolio optimisation — risk aversion (γ) and ESG preference (λ)."
    )
    with st.expander("About You", expanded=True):
        st.radio(
            "1. How experienced are you with investing?",
            ["A: No experience", "B: Basic knowledge (e.g. savings, ETFs)",
             "C: Some experience (stocks, funds)", "D: Advanced (active trading, portfolio management)"],
            key="q_exp",
        )
        st.radio(
            "2. What is your primary investment objective?",
            ["A: Preserve my capital", "B: Generate stable income",
             "C: Grow my wealth steadily", "D: Maximise long-term returns"],
            key="q_goal",
        )
        st.radio(
            "3. When do you expect to need this money?",
            ["A: Less than 1 year", "B: 1–3 years", "C: 3–7 years", "D: More than 7 years"],
            key="q_horizon",
        )
        st.radio(
            "4. Do you have emergency savings?",
            ["A: None", "B: Less than 3 months of expenses", "C: 3–6 months", "D: More than 6 months"],
            key="q_safety",
        )
    with st.expander("Risk Preference", expanded=True):
        st.markdown("**Choose the portfolio you prefer in each round:**")
        st.radio(
            "Round 1",
            ["A: Return 5%, Risk 5%, ESG 60", "B: Return 8%, Risk 12%, ESG 60"],
            key="q_r1",
        )
        st.radio(
            "Round 2",
            ["A: Return 6%, Risk 7%, ESG 60", "B: Return 10%, Risk 18%, ESG 60"],
            key="q_r2",
        )
        st.radio(
            "Round 3",
            ["A: Return 7%, Risk 9%, ESG 60", "B: Return 12%, Risk 22%, ESG 60"],
            key="q_r3",
        )
        st.radio(
            "If the stock market dropped 20–30%, how would you react?",
            [
                "A: Sell all immediately to avoid further losses",
                "B: Sell part of my investments to reduce risk",
                "C: Do nothing and wait for recovery",
                "D: Invest more to take advantage of lower prices",
            ],
            key="q_drop",
        )
    with st.expander("ESG Preferences", expanded=True):
        st.radio(
            "Which sustainability areas matter most to you?",
            ["A: Environmental (climate, emissions)", "B: Social (labour, diversity)",
             "C: Governance (ethics, transparency)", "D: All equally"],
            key="q_esg_focus",
        )
        st.radio(
            "How important is ESG impact vs financial returns?",
            ["A: Returns are my only priority", "B: ESG is a minor consideration",
             "C: I want a balance of ESG and returns", "D: ESG is a top priority"],
            key="q_esg_imp",
        )
        st.radio(
            "Are there industries you would prefer to avoid?",
            ["A: No exclusions", "B: Some (e.g. tobacco, weapons)",
             "C: Several sectors", "D: Strict exclusions (only sustainable investments)"],
            key="q_esg_att",
        )
    st.markdown("---")
    st.caption("Your current profile:")
    _pc1, _pc2, _pc3, _pc4 = st.columns(4)
    render_metric_card(_pc1, "Risk attitude", classify_risk(gamma))
    render_metric_card(_pc2, "Sustainability profile", classify_esg(lambda_raw_avg))
    render_metric_card(_pc3, "Risk aversion (γ)", f"{gamma:.2f}")
    render_metric_card(_pc4, "ESG preference", f"{lambda_raw_avg:.2f} / 4")

if run_button:
    if not ticker1 or not ticker2:
        with tab1:
            st.error("Please enter both tickers.")
    elif ticker1 == ticker2:
        with tab1:
            st.error("Please choose two different tickers.")
    elif profile1 and profile1["industry"] in sin_stock_exclusions:
        with tab1:
            st.error(f"{ticker1} belongs to an excluded sin industry: {profile1['industry']}.")
    elif profile2 and profile2["industry"] in sin_stock_exclusions:
        with tab1:
            st.error(f"{ticker2} belongs to an excluded sin industry: {profile2['industry']}.")
    else:
        try:
            # ── Core calculations (computed once, shared across tabs) ──
            market_data = fetch_market_data(ticker1, ticker2, period)

            df = build_portfolio_table(
                r1=market_data["r1"],
                r2=market_data["r2"],
                sd1=market_data["sd1"],
                sd2=market_data["sd2"],
                corr=market_data["corr"],
                rf=risk_free_rate,
                esg1=esg1,
                esg2=esg2,
                gamma=gamma,
                lambda_esg=lambda_esg,
            )

            recommended = select_recommended_portfolio(df)
            tangency = select_max_sharpe_portfolio(df)
            complete_portfolio = build_complete_portfolio(tangency, risk_free_rate, gamma)

            # ── ESG universe for alternatives ──
            esg_scores_weighted = esg_scores_df.copy()
            esg_scores_weighted["ESG"] = weighted_esg(
                esg_scores_weighted["E"],
                esg_scores_weighted["S"],
                esg_scores_weighted["G"],
                w_e, w_s, w_g,
            )
            universe_returns = fetch_universe_returns(esg_scores_df["ticker"].tolist(), period)
            candidates = esg_scores_weighted.merge(universe_returns, on="ticker", how="inner")
            candidates = candidates.dropna(subset=["Expected_Return", "ESG"])
            candidates = candidates[~candidates["ticker"].isin([ticker1, ticker2])]

            # ── Shared alignment helpers ──
            dim_weights = {"E": w_e, "S": w_s, "G": w_g}
            primary_dim = max(dim_weights, key=dim_weights.get)
            primary_focus_labels = {"E": "Environmental (E)", "S": "Social (S)", "G": "Governance (G)"}
            primary_focus_colors = {"E": "#166534", "S": "#1e40af", "G": "#6b21a8"}
            primary_focus = primary_focus_labels[primary_dim]
            focus_color = primary_focus_colors[primary_dim]

            def compute_profile_alignment(esg_data, w_e, w_s, w_g):
                if esg_data is None:
                    return (None,) * 7
                E = esg_data.get("E") or 0
                S = esg_data.get("S") or 0
                G = esg_data.get("G") or 0
                if pd.isna(E) or pd.isna(S) or pd.isna(G):
                    return (None,) * 7
                E, S, G = float(E), float(S), float(G)
                weighted_quality = (w_e * E + w_s * S + w_g * G) * 100
                total_esg = E + S + G
                if total_esg > 0:
                    se, ss, sg = E / total_esg, S / total_esg, G / total_esg
                else:
                    se = ss = sg = 1 / 3
                dot = w_e * se + w_s * ss + w_g * sg
                mag_inv = np.sqrt(w_e ** 2 + w_s ** 2 + w_g ** 2) or 1e-9
                mag_stock = np.sqrt(se ** 2 + ss ** 2 + sg ** 2) or 1e-9
                profile_match = (dot / (mag_inv * mag_stock)) * 100
                e_contrib = w_e * E * 100
                s_contrib = w_s * S * 100
                g_contrib = w_g * G * 100
                gaps = (w_e - E, w_s - S, w_g - G)
                composite = 0.6 * weighted_quality + 0.4 * profile_match
                return composite, profile_match, weighted_quality, e_contrib, s_contrib, g_contrib, gaps

            def alignment_badge(score):
                if score is None:
                    return "No Data", "#6b7280"
                if score >= 70:
                    return "Strong Alignment", "#166534"
                elif score >= 45:
                    return "Moderate Alignment", "#92400e"
                return "Weak Alignment", "#991b1b"

            a1 = compute_profile_alignment(esg1_data, w_e, w_s, w_g)
            a2 = compute_profile_alignment(esg2_data, w_e, w_s, w_g)
            composite1, pm1, q1_val, e1c, s1c, g1c, gaps1 = a1
            composite2, pm2, q2_val, e2c, s2c, g2c, gaps2 = a2

            # ── Charts (built once) ──
            fig0 = make_price_history_figure(market_data["prices"], ticker1, ticker2)
            fig1 = make_frontier_figure(
                df, tangency, recommended, ticker1, ticker2,
                market_data["r1"], market_data["r2"], market_data["sd1"], market_data["sd2"],
            )
            fig2 = make_cml_figure(
                df, tangency, complete_portfolio, risk_free_rate, ticker1, ticker2,
                market_data["r1"], market_data["r2"], market_data["sd1"], market_data["sd2"],
            )
            fig3 = make_esg_tradeoff_figure(df, recommended)
            fig4 = make_esg_efficient_frontier_figure(df, tangency, recommended)

            # ── Compatibility scores ──
            compat = compute_portfolio_compatibility(
                gamma=gamma,
                lambda_raw_avg=lambda_raw_avg,
                w_e=w_e, w_s=w_s, w_g=w_g,
                recommended=recommended,
                esg1_data=esg1_data,
                esg2_data=esg2_data,
                w1=float(recommended["Weight_Asset1"]),
                w2=float(recommended["Weight_Asset2"]),
            )

            # ──────────────────────────────────────────────────
            # TAB 1 — Dashboard
            # ──────────────────────────────────────────────────
            with tab1:
                render_section_title("Investor Profile")
                c1, c2, c3, c4 = st.columns(4)
                render_metric_card(c1, "Risk attitude", classify_risk(gamma))
                render_metric_card(c2, "Sustainability profile", classify_esg(lambda_raw_avg))
                render_metric_card(c3, "Risk aversion score (γ)", f"{gamma:.2f}")
                render_metric_card(c4, "ESG preference score", f"{lambda_raw_avg:.2f} / 4")

                render_section_title("Your Portfolio at a Glance")
                p1, p2, p3, p4, p5 = st.columns(5)
                render_metric_card(p1, "Expected return", f"{recommended['Expected_Return']*100:.2f}%")
                render_metric_card(p2, "Volatility", f"{recommended['Risk_SD']*100:.2f}%")
                render_metric_card(p3, "ESG score", f"{recommended['ESG_Score']:.2f}")
                render_metric_card(p4, "Sharpe ratio", f"{recommended['Sharpe_Ratio']:.3f}")
                render_metric_card(p5, "ESG utility", f"{recommended['Utility']:.4f}")

                render_green_cost_card(
                    sharpe_gap=tangency["Sharpe_Ratio"] - recommended["Sharpe_Ratio"],
                    esg_gain=recommended["ESG_Score"] - tangency["ESG_Score"],
                )

                if st.button("Next →", key="next_tab1"):
                    st.session_state["active_tab"] = 1

            # ──────────────────────────────────────────────────
            # TAB 2 — Portfolio Analysis
            # ──────────────────────────────────────────────────
            with tab2:
                render_section_title("Market Data Summary")
                md = pd.DataFrame({
                    "Metric": ["Expected annual return", "Annual volatility", "ESG score used"],
                    ticker1: [market_data["r1"], market_data["sd1"], esg1],
                    ticker2: [market_data["r2"], market_data["sd2"], esg2],
                })
                md[ticker1] = [
                    f"{md.loc[0, ticker1]*100:.2f}%",
                    f"{md.loc[1, ticker1]*100:.2f}%",
                    f"{md.loc[2, ticker1]:.2f}",
                ]
                md[ticker2] = [
                    f"{md.loc[0, ticker2]*100:.2f}%",
                    f"{md.loc[1, ticker2]*100:.2f}%",
                    f"{md.loc[2, ticker2]:.2f}",
                ]
                render_table(md)
                st.write(f"Correlation between {ticker1} and {ticker2}: **{market_data['corr']:.3f}**")
                st.write(f"Risk-free rate used: **{risk_free_rate * 100:.2f}%**")

                render_section_title("Tangency Portfolio")
                tangency_weights_df = pd.DataFrame({
                    "Asset": [ticker1, ticker2],
                    "Tangency Weight": [tangency["Weight_Asset1"], tangency["Weight_Asset2"]],
                    "Amount if fully invested in tangency portfolio": [
                        investment_amount * tangency["Weight_Asset1"],
                        investment_amount * tangency["Weight_Asset2"],
                    ],
                })
                tangency_weights_df["Tangency Weight"] = tangency_weights_df["Tangency Weight"].map(
                    lambda x: f"{x*100:.2f}%"
                )
                tangency_weights_df["Amount if fully invested in tangency portfolio"] = tangency_weights_df[
                    "Amount if fully invested in tangency portfolio"
                ].map(lambda x: f"{x:,.2f}")
                render_table(tangency_weights_df)

                t1, t2, t3, t4 = st.columns(4)
                render_metric_card(t1, "Expected return", f"{tangency['Expected_Return']*100:.2f}%")
                render_metric_card(t2, "Volatility", f"{tangency['Risk_SD']*100:.2f}%")
                render_metric_card(t3, "Sharpe ratio", f"{tangency['Sharpe_Ratio']:.3f}")
                render_metric_card(t4, "ESG score", f"{tangency['ESG_Score']:.2f}")

                render_section_title("Recommended ESG Portfolio")
                recommended_weights_df = pd.DataFrame({
                    "Asset": [ticker1, ticker2],
                    "Recommended Weight": [recommended["Weight_Asset1"], recommended["Weight_Asset2"]],
                    "Amount": [
                        investment_amount * recommended["Weight_Asset1"],
                        investment_amount * recommended["Weight_Asset2"],
                    ],
                })
                recommended_weights_df["Recommended Weight"] = recommended_weights_df["Recommended Weight"].map(
                    lambda x: f"{x*100:.2f}%"
                )
                recommended_weights_df["Amount"] = recommended_weights_df["Amount"].map(lambda x: f"{x:,.2f}")
                render_table(recommended_weights_df)

                r1c, r2c, r3c, r4c, r5c = st.columns(5)
                render_metric_card(r1c, "Expected return", f"{recommended['Expected_Return']*100:.2f}%")
                render_metric_card(r2c, "Volatility", f"{recommended['Risk_SD']*100:.2f}%")
                render_metric_card(r3c, "ESG score", f"{recommended['ESG_Score']:.2f}")
                render_metric_card(r4c, "Sharpe ratio", f"{recommended['Sharpe_Ratio']:.3f}")
                render_metric_card(r5c, "ESG utility", f"{recommended['Utility']:.4f}")

                render_section_title("Risky Portfolio Comparison")
                risky_compare_df = pd.DataFrame({
                    "Metric": [
                        "Weight in Asset 1", "Weight in Asset 2", "ESG score",
                        "ESG utility", "Sharpe ratio", "Expected return", "Volatility",
                    ],
                    "Recommended ESG Portfolio": [
                        f"{recommended['Weight_Asset1']*100:.2f}%",
                        f"{recommended['Weight_Asset2']*100:.2f}%",
                        f"{recommended['ESG_Score']:.2f}",
                        f"{recommended['Utility']:.4f}",
                        f"{recommended['Sharpe_Ratio']:.3f}",
                        f"{recommended['Expected_Return']*100:.2f}%",
                        f"{recommended['Risk_SD']*100:.2f}%",
                    ],
                    "Tangency Portfolio": [
                        f"{tangency['Weight_Asset1']*100:.2f}%",
                        f"{tangency['Weight_Asset2']*100:.2f}%",
                        f"{tangency['ESG_Score']:.2f}",
                        "N/A",
                        f"{tangency['Sharpe_Ratio']:.3f}",
                        f"{tangency['Expected_Return']*100:.2f}%",
                        f"{tangency['Risk_SD']*100:.2f}%",
                    ],
                })
                render_table(risky_compare_df)

                render_section_title("Complete Portfolio")
                complete_weights_df = pd.DataFrame({
                    "Asset": [ticker1, ticker2, "Risk-free asset"],
                    "Complete Portfolio Weight": [
                        complete_portfolio["Weight_Asset1"],
                        complete_portfolio["Weight_Asset2"],
                        complete_portfolio["weight_risk_free"],
                    ],
                    "Amount": [
                        investment_amount * complete_portfolio["Weight_Asset1"],
                        investment_amount * complete_portfolio["Weight_Asset2"],
                        investment_amount * complete_portfolio["weight_risk_free"],
                    ],
                })
                complete_weights_df["Complete Portfolio Weight"] = complete_weights_df[
                    "Complete Portfolio Weight"
                ].map(lambda x: f"{x*100:.2f}%")
                complete_weights_df["Amount"] = complete_weights_df["Amount"].map(lambda x: f"{x:,.2f}")
                render_table(complete_weights_df)

                cp1, cp2, cp3, cp4, cp5 = st.columns(5)
                render_metric_card(cp1, "Tangency portfolio weight", f"{complete_portfolio['y']:.3f}")
                render_metric_card(cp2, "Weight in risk-free asset", f"{complete_portfolio['weight_risk_free']:.3f}")
                render_metric_card(cp3, "Expected Return", f"{complete_portfolio['Expected_Return']*100:.2f}%")
                render_metric_card(cp4, "Volatility", f"{complete_portfolio['Risk_SD']*100:.2f}%")
                render_metric_card(cp5, "Utility", f"{complete_portfolio['Utility']:.4f}")

                st.caption(
                    "Complete portfolio formulas: "
                    "Expected Return = rf + y(E[Rt] - rf), Variance = y² Var(Rt), "
                    "U = Expected Return - 0.5 × γ × Variance."
                )

                render_section_title("Complete Portfolio Comparison")
                cp_compare_df = pd.DataFrame({
                    "Metric": [
                        "Weight in Asset 1", "Weight in Asset 2", "Weight in risk-free asset",
                        "Expected return", "Volatility", "Variance", "Sharpe ratio", "Utility",
                    ],
                    "Tangency Portfolio": [
                        f"{tangency['Weight_Asset1']*100:.2f}%",
                        f"{tangency['Weight_Asset2']*100:.2f}%",
                        "0.00%",
                        f"{tangency['Expected_Return']*100:.2f}%",
                        f"{tangency['Risk_SD']*100:.2f}%",
                        f"{tangency['Variance']:.4f}",
                        f"{tangency['Sharpe_Ratio']:.3f}",
                        "N/A",
                    ],
                    "Complete Portfolio": [
                        f"{complete_portfolio['Weight_Asset1']*100:.2f}%",
                        f"{complete_portfolio['Weight_Asset2']*100:.2f}%",
                        f"{complete_portfolio['weight_risk_free']*100:.2f}%",
                        f"{complete_portfolio['Expected_Return']*100:.2f}%",
                        f"{complete_portfolio['Risk_SD']*100:.2f}%",
                        f"{complete_portfolio['Variance']:.4f}",
                        f"{tangency['Sharpe_Ratio']:.3f}",
                        f"{complete_portfolio['Utility']:.4f}",
                    ],
                })
                render_table(cp_compare_df)

                render_section_title("What-if Weight Simulator")
                st.caption(
                    "Drag the slider to explore how different allocations affect your portfolio metrics — "
                    "updates instantly without re-running the optimisation."
                )
                whatif_w1 = st.slider(
                    f"Weight in {ticker1} (%) — remainder goes to {ticker2}",
                    min_value=0,
                    max_value=100,
                    value=int(recommended["Weight_Asset1"] * 100),
                    step=1,
                    key="whatif_w1",
                )
                wi_w1 = whatif_w1 / 100
                wi_ret = portfolio_return(wi_w1, market_data["r1"], market_data["r2"])
                wi_var = portfolio_variance(wi_w1, market_data["sd1"], market_data["sd2"], market_data["corr"])
                wi_sd = np.sqrt(wi_var)
                wi_esg_score = portfolio_esg(wi_w1, esg1, esg2)
                wi_sharpe = (wi_ret - risk_free_rate) / wi_sd if wi_sd > 0 else 0.0
                wi_utility = esg_utility_function(wi_ret, wi_var, wi_esg_score, gamma, lambda_esg)

                wi_c1, wi_c2, wi_c3, wi_c4, wi_c5 = st.columns(5)
                render_metric_card(wi_c1, f"Split — {ticker1} / {ticker2}", f"{whatif_w1}% / {100 - whatif_w1}%")
                render_metric_card(wi_c2, "Expected return", f"{wi_ret * 100:.2f}%")
                render_metric_card(wi_c3, "Volatility", f"{wi_sd * 100:.2f}%")
                render_metric_card(wi_c4, "Sharpe ratio", f"{wi_sharpe:.3f}")
                render_metric_card(wi_c5, "ESG score", f"{wi_esg_score:.2f}")

                util_delta = wi_utility - float(recommended["Utility"])
                st.caption(
                    f"Your custom split gives utility {wi_utility:.4f}. "
                    f"The recommended portfolio gives {recommended['Utility']:.4f}. "
                    f"Difference: {util_delta:+.4f}"
                )

                render_section_title("Charts")
                st.pyplot(fig0)
                st.pyplot(fig1)
                st.pyplot(fig2)

                if st.button("Next →", key="next_tab2"):
                    st.session_state["active_tab"] = 2

            # ──────────────────────────────────────────────────
            # TAB 3 — ESG Breakdown
            # ──────────────────────────────────────────────────
            with tab3:
                render_section_title("ESG Pillar Breakdown")

                def _pillar_color(v):
                    if v >= 70:
                        return "#34c759"
                    elif v >= 45:
                        return "#f59e0b"
                    return "#ef4444"

                _esg_col1, _esg_col2 = st.columns(2)
                for _col, _tk, _esg_d in [(_esg_col1, ticker1, esg1_data), (_esg_col2, ticker2, esg2_data)]:
                    with _col:
                        if _esg_d is None:
                            st.warning(f"No ESG data for {_tk}")
                        else:
                            _E = min(max(float(_esg_d.get("E") or 0) * 100, 0), 100)
                            _S = min(max(float(_esg_d.get("S") or 0) * 100, 0), 100)
                            _G = min(max(float(_esg_d.get("G") or 0) * 100, 0), 100)
                            _overall = (_E + _S + _G) / 3
                            st.markdown(
                                f"""<div class="metric-card" style="padding:1.2rem 1.4rem;margin-bottom:0.5rem;">
<div style="font-size:1.1rem;font-weight:700;margin-bottom:0.2rem;">{_tk}</div>
<div style="font-size:2.4rem;font-weight:800;color:{_pillar_color(_overall)};line-height:1.1;">{_overall:.1f} / 100</div>
<div style="font-size:0.75rem;color:#8899bb;margin-bottom:1rem;">Overall ESG (avg of pillars)</div>""",
                                unsafe_allow_html=True,
                            )
                            for _label, _val in [("Environmental (E)", _E), ("Social (S)", _S), ("Governance (G)", _G)]:
                                _color = _pillar_color(_val)
                                st.markdown(
                                    f'<div style="font-size:0.8rem;color:#8899bb;margin-bottom:0.15rem;">'
                                    f'{_label} — <strong style="color:{_color};">{_val:.0f}</strong></div>',
                                    unsafe_allow_html=True,
                                )
                                st.progress(_val / 100)
                            st.markdown("</div>", unsafe_allow_html=True)

                render_section_title("ESG Trade-off")
                st.pyplot(fig3)

                render_section_title("ESG-Efficient Frontier")
                st.pyplot(fig4)

                render_section_title("ESG Traffic Lights")
                tl1, tl2 = st.columns(2)
                for col, ticker_label, esg_d in [(tl1, ticker1, esg1_data), (tl2, ticker2, esg2_data)]:
                    if esg_d is None:
                        col.warning(f"No ESG data for {ticker_label}")
                        continue
                    E_v = float(esg_d.get("E") or 0)
                    S_v = float(esg_d.get("S") or 0)
                    G_v = float(esg_d.get("G") or 0)
                    def _light(v):
                        if v >= 0.70:
                            return "🟢"
                        elif v >= 0.45:
                            return "🟡"
                        return "🔴"
                    col.markdown(
                        f"""<div class="metric-card" style="padding:1rem 1.2rem;">
<div style="font-size:1rem;font-weight:700;margin-bottom:0.6rem;">{ticker_label}</div>
<div style="font-size:0.95rem;line-height:2;">
  {_light(E_v)} Environmental (E): <strong>{E_v:.3f}</strong><br>
  {_light(S_v)} Social (S): <strong>{S_v:.3f}</strong><br>
  {_light(G_v)} Governance (G): <strong>{G_v:.3f}</strong>
</div>
<div style="font-size:0.75rem;color:#7b90b8;margin-top:0.5rem;">🟢 ≥ 0.70 &nbsp;·&nbsp; 🟡 0.45–0.70 &nbsp;·&nbsp; 🔴 &lt; 0.45</div>
</div>""",
                        unsafe_allow_html=True,
                    )

                if st.button("Next →", key="next_tab3"):
                    st.session_state["active_tab"] = 3

            # ──────────────────────────────────────────────────
            # TAB 4 — Alternative Stocks
            # ──────────────────────────────────────────────────
            with tab4:
                render_section_title("Alternative Sustainable Stock Finder")
                st.caption(
                    "Criteria: alternative stock must have Expected Return >= selected stock "
                    "and ESG >= selected stock."
                )

                alt1 = find_sustainable_alternatives(
                    base_ticker=ticker1,
                    base_return=market_data["r1"],
                    base_esg=esg1,
                    candidates_df=candidates,
                    top_n=5,
                )
                st.markdown(f"**Alternatives for {ticker1}**")
                st.caption(f"Base thresholds: Return >= {market_data['r1']*100:.2f}%, ESG >= {esg1:.3f}")
                if alt1.empty:
                    st.info(f"No alternatives found for {ticker1} with both higher/same return and ESG.")
                else:
                    alt1_view = alt1[["ticker", "Expected_Return", "ESG", "E", "S", "G", "Volatility"]].copy()
                    alt1_view = alt1_view.rename(columns={"ticker": "Ticker"})
                    alt1_view["Expected_Return"] = alt1_view["Expected_Return"].map(lambda x: f"{x:.2%}")
                    alt1_view["ESG"] = alt1_view["ESG"].map(lambda x: f"{x:.3f}")
                    alt1_view["E"] = alt1_view["E"].map(lambda x: f"{x:.3f}")
                    alt1_view["S"] = alt1_view["S"].map(lambda x: f"{x:.3f}")
                    alt1_view["G"] = alt1_view["G"].map(lambda x: f"{x:.3f}")
                    alt1_view["Volatility"] = alt1_view["Volatility"].map(lambda x: f"{x:.2%}")
                    render_table(alt1_view)

                alt2 = find_sustainable_alternatives(
                    base_ticker=ticker2,
                    base_return=market_data["r2"],
                    base_esg=esg2,
                    candidates_df=candidates,
                    top_n=5,
                )
                st.markdown(f"**Alternatives for {ticker2}**")
                st.caption(f"Base thresholds: Return >= {market_data['r2']*100:.2f}%, ESG >= {esg2:.3f}")
                if alt2.empty:
                    st.info(f"No alternatives found for {ticker2} with both higher/same return and ESG.")
                else:
                    alt2_view = alt2[["ticker", "Expected_Return", "ESG", "E", "S", "G", "Volatility"]].copy()
                    alt2_view = alt2_view.rename(columns={"ticker": "Ticker"})
                    alt2_view["Expected_Return"] = alt2_view["Expected_Return"].map(lambda x: f"{x:.2%}")
                    alt2_view["ESG"] = alt2_view["ESG"].map(lambda x: f"{x:.3f}")
                    alt2_view["E"] = alt2_view["E"].map(lambda x: f"{x:.3f}")
                    alt2_view["S"] = alt2_view["S"].map(lambda x: f"{x:.3f}")
                    alt2_view["G"] = alt2_view["G"].map(lambda x: f"{x:.3f}")
                    alt2_view["Volatility"] = alt2_view["Volatility"].map(lambda x: f"{x:.2%}")
                    render_table(alt2_view)

                render_section_title("Verdant Match Recommendations")
                if not candidates.empty:
                    rec_uni = candidates.dropna(subset=["E", "S", "G", "Expected_Return"]).copy()
                    if not rec_uni.empty:
                        rec_uni = rec_uni[~rec_uni["ticker"].isin([ticker1, ticker2])]
                        tot = rec_uni["E"] + rec_uni["S"] + rec_uni["G"]
                        tot = tot.replace(0, np.nan)
                        se_col = (rec_uni["E"] / tot).fillna(1 / 3)
                        ss_col = (rec_uni["S"] / tot).fillna(1 / 3)
                        sg_col = (rec_uni["G"] / tot).fillna(1 / 3)
                        dot_col = w_e * se_col + w_s * ss_col + w_g * sg_col
                        mag_inv_val = float(np.sqrt(w_e ** 2 + w_s ** 2 + w_g ** 2)) or 1e-9
                        mag_stock_col = np.sqrt(se_col ** 2 + ss_col ** 2 + sg_col ** 2).replace(0, 1e-9)
                        rec_uni["_profile_match"] = (dot_col / (mag_inv_val * mag_stock_col)) * 100
                        rec_uni["_quality"] = (w_e * rec_uni["E"] + w_s * rec_uni["S"] + w_g * rec_uni["G"]) * 100
                        rec_uni["_composite"] = 0.6 * rec_uni["_quality"] + 0.4 * rec_uni["_profile_match"]
                        ret_threshold = min(market_data["r1"], market_data["r2"]) * 0.9
                        rec_filtered = rec_uni[rec_uni["Expected_Return"] >= ret_threshold].sort_values("_composite", ascending=False)
                        top3 = rec_filtered.head(3)

                        if top3.empty:
                            st.info("No profile-matched alternatives found in the ESG universe with sufficient return data.")
                        else:
                            dim_full = {"E": "Environmental", "S": "Social", "G": "Governance"}
                            for _, row in top3.iterrows():
                                cs = float(row["_composite"])
                                pm_val = float(row["_profile_match"])
                                q_val = float(row["_quality"])
                                badge_label, badge_color = alignment_badge(cs)
                                E_r = float(row.get("E") or 0)
                                S_r = float(row.get("S") or 0)
                                G_r = float(row.get("G") or 0)
                                exp_ret = float(row.get("Expected_Return") or 0)
                                vol_val = float(row.get("Volatility") or 0)
                                best_dim = max(
                                    {"E": E_r * w_e, "S": S_r * w_s, "G": G_r * w_g},
                                    key=lambda k: {"E": E_r * w_e, "S": S_r * w_s, "G": G_r * w_g}[k],
                                )
                                why = (
                                    f"Strong {dim_full[best_dim]} score ({best_dim}: {row.get(best_dim, 0):.3f}), "
                                    f"matching your {dim_full[best_dim]} priority ({dim_weights[best_dim]:.0%} weight)."
                                )
                                vs_note = ""
                                if composite1 is not None and cs > composite1:
                                    vs_note = f" Alignment +{cs - composite1:.1f}pts vs {ticker1}."
                                elif composite2 is not None and cs > composite2:
                                    vs_note = f" Alignment +{cs - composite2:.1f}pts vs {ticker2}."
                                st.markdown(
                                    f"""<div class="green-card" style="margin-bottom:0.75rem;">
<div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.5rem;">
  <div>
    <div style="font-size:1.08rem;font-weight:700;color:#e8edf8;">{row['ticker']}</div>
    <div style="font-size:0.83rem;color:#a8b8d8;margin-top:0.2rem;">{why}{vs_note}</div>
  </div>
  <div style="text-align:right;">
    <span style="display:inline-block;padding:0.2rem 0.6rem;border-radius:999px;background:{badge_color}22;color:{badge_color};font-size:0.8rem;font-weight:600;">{badge_label}</span>
    <div style="font-size:0.92rem;color:#34c759;font-weight:700;margin-top:0.2rem;">Alignment: {cs:.1f}/100</div>
  </div>
</div>
<div style="display:flex;gap:1.4rem;flex-wrap:wrap;margin-top:0.55rem;font-size:0.84rem;color:#a8f0bb;">
  <div>Return: <strong>{exp_ret:.2%}</strong></div>
  <div>Volatility: <strong>{vol_val:.2%}</strong></div>
  <div>E: <strong>{E_r:.3f}</strong> | S: <strong>{S_r:.3f}</strong> | G: <strong>{G_r:.3f}</strong></div>
  <div>Profile Match: <strong>{pm_val:.1f}%</strong> | ESG Quality: <strong>{q_val:.1f}%</strong></div>
</div>
</div>""",
                                    unsafe_allow_html=True,
                                )
                else:
                    st.info("ESG universe data is not available for profile-matched recommendations.")

                render_section_title("ESG Investor Profile & Portfolio Match")
                st.markdown(
                    f"""<div class="hero-card" style="padding:1.2rem 1.6rem; margin-bottom:1rem;">
<div style="font-size:0.82rem;font-weight:600;color:#0071e3;margin-bottom:0.6rem;letter-spacing:0.04em;">YOUR ESG INVESTOR PROFILE</div>
<div style="display:flex;gap:2.5rem;flex-wrap:wrap;">
  <div><div style="font-size:0.78rem;color:#7b90b8;margin-bottom:0.15rem;">Primary ESG Focus</div><strong style="font-size:1rem;color:{focus_color};">{primary_focus}</strong></div>
  <div><div style="font-size:0.78rem;color:#7b90b8;margin-bottom:0.15rem;">ESG Intensity</div><strong style="font-size:1rem;">{classify_esg(lambda_raw_avg)}</strong></div>
  <div><div style="font-size:0.78rem;color:#7b90b8;margin-bottom:0.15rem;">Risk Profile</div><strong style="font-size:1rem;">{classify_risk(gamma)}</strong></div>
  <div><div style="font-size:0.78rem;color:#7b90b8;margin-bottom:0.15rem;">E / S / G Weights</div><strong style="font-size:1rem;">{w_e:.0%} / {w_s:.0%} / {w_g:.0%}</strong></div>
</div>
</div>""",
                    unsafe_allow_html=True,
                )

                st.markdown("**Stock-to-Profile Alignment**")
                st.caption(
                    "Composite score = 60% weighted ESG quality + 40% profile match."
                )
                acol1, acol2 = st.columns(2)

                def render_alignment_card(col, ticker_label, composite, profile_match, quality, e_contrib, s_contrib, g_contrib, gaps, esg_data):
                    badge_label, badge_color = alignment_badge(composite)
                    if composite is None:
                        col.markdown(
                            f"""<div class="metric-card"><div class="metric-card-label">{ticker_label}</div>
<div style="color:#7b90b8;font-size:0.9rem;margin-top:0.4rem;">ESG data unavailable</div></div>""",
                            unsafe_allow_html=True,
                        )
                        return
                    E_raw = float(esg_data.get("E") or 0)
                    S_raw = float(esg_data.get("S") or 0)
                    G_raw = float(esg_data.get("G") or 0)
                    e_gap, s_gap, g_gap = gaps
                    worst = max([("E", e_gap), ("S", s_gap), ("G", g_gap)], key=lambda x: x[1])
                    gap_html = (
                        f'<div style="font-size:0.82rem;color:#92400e;margin-top:0.55rem;padding:0.35rem 0.6rem;'
                        f'background:rgba(245,158,11,0.08);border-radius:8px;">'
                        f'Underdelivers on: <strong>{worst[0]}</strong> (gap {worst[1]:+.2f})</div>'
                        if worst[1] > 0.05
                        else '<div style="font-size:0.82rem;color:#34c759;margin-top:0.55rem;padding:0.35rem 0.6rem;'
                             'background:rgba(52,199,89,0.08);border-radius:8px;">Delivers well across all your priorities</div>'
                    )

                    def _pbar(label, value, color, investor_w):
                        pct = min(max(float(value) * 100, 0), 100)
                        inv_pct = min(max(float(investor_w) * 100, 0), 100)
                        return (
                            f'<div style="margin-bottom:0.5rem;">'
                            f'<div style="display:flex;justify-content:space-between;font-size:0.76rem;'
                            f'color:#7b90b8;margin-bottom:0.18rem;">'
                            f'<span>{label}</span>'
                            f'<span><strong style="color:#e8edf8;">{pct:.0f}</strong>'
                            f'<span style="color:#d1d5db;"> / you: {inv_pct:.0f}</span></span></div>'
                            f'<div style="position:relative;background:rgba(13,28,64,0.85);border-radius:999px;height:6px;overflow:hidden;">'
                            f'<div style="width:{pct}%;height:100%;background:{color};border-radius:999px;"></div>'
                            f'<div style="position:absolute;top:0;left:{inv_pct}%;width:2px;height:100%;'
                            f'background:#374151;opacity:0.5;"></div>'
                            f'</div></div>'
                        )

                    bars_html = (
                        _pbar("Environmental (E)", E_raw, "#166534", w_e) +
                        _pbar("Social (S)", S_raw, "#1e40af", w_s) +
                        _pbar("Governance (G)", G_raw, "#6b21a8", w_g)
                    )
                    ring_pct = min(int(composite), 100)
                    col.markdown(
                        f"""<div class="metric-card" style="padding:1.15rem 1.25rem;">
<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.8rem;">
  <div>
    <div style="font-size:0.95rem;font-weight:700;color:#e8edf8;margin-bottom:0.3rem;">{ticker_label}</div>
    <span style="padding:0.2rem 0.6rem;border-radius:999px;background:{badge_color}22;color:{badge_color};font-size:0.74rem;font-weight:600;">{badge_label}</span>
  </div>
  <div style="text-align:center;min-width:58px;">
    <div style="font-size:2.2rem;font-weight:700;color:{badge_color};line-height:1;">{ring_pct}</div>
    <div style="font-size:0.69rem;color:#7b90b8;font-weight:500;">/100 match</div>
  </div>
</div>
<div style="font-size:0.78rem;color:#7b90b8;margin-bottom:0.7rem;">
  Profile match: <strong style="color:#e8edf8;">{profile_match:.1f}%</strong>
  &nbsp;·&nbsp; ESG quality: <strong style="color:#e8edf8;">{quality:.1f}%</strong>
</div>
<div style="font-size:0.72rem;color:#9ca3af;margin-bottom:0.5rem;font-style:italic;">Bar = stock score &nbsp;|&nbsp; tick = your priority weight</div>
{bars_html}
{gap_html}
</div>""",
                        unsafe_allow_html=True,
                    )

                render_alignment_card(acol1, ticker1, composite1, pm1, q1_val, e1c, s1c, g1c, gaps1, esg1_data)
                render_alignment_card(acol2, ticker2, composite2, pm2, q2_val, e2c, s2c, g2c, gaps2, esg2_data)

                if st.button("Next →", key="next_tab4"):
                    st.session_state["active_tab"] = 4

            # ──────────────────────────────────────────────────
            # TAB 5 — Your Compatibility Score
            # ──────────────────────────────────────────────────
            with tab5:
                render_section_title("Recommendation Summary")
                render_recommendation_summary(
                    ticker1=ticker1,
                    ticker2=ticker2,
                    recommended=recommended,
                    tangency=tangency,
                    complete_portfolio=complete_portfolio,
                    market_data=market_data,
                    composite1=composite1,
                    composite2=composite2,
                    gamma=gamma,
                    lambda_raw_avg=lambda_raw_avg,
                    w_e=w_e,
                    w_s=w_s,
                    w_g=w_g,
                    investment_amount=investment_amount,
                    risk_free_rate=risk_free_rate,
                    profile1=profile1,
                    profile2=profile2,
                    esg1=esg1,
                    esg2=esg2,
                )

                render_section_title("Portfolio-Profile Compatibility Score")

                overall = compat["overall_compatibility"]
                risk_fit = compat["risk_compatibility"]
                esg_fit = compat["esg_compatibility"]
                pillar_fit = compat["pillar_alignment"]

                if overall >= 80:
                    verdict_text = "Excellent fit — this portfolio closely reflects your risk and sustainability values."
                    verdict_color = "#166534"
                    verdict_bg = "rgba(52,199,89,0.10)"
                elif overall >= 60:
                    verdict_text = "Good fit — minor trade-offs between your ESG priorities and financial goals."
                    verdict_color = "#92400e"
                    verdict_bg = "rgba(245,158,11,0.10)"
                elif overall >= 40:
                    verdict_text = "Partial fit — consider adjusting your asset choices or preferences."
                    verdict_color = "#b45309"
                    verdict_bg = "rgba(245,158,11,0.07)"
                else:
                    verdict_text = "Low fit — the selected stocks may not align well with your stated values."
                    verdict_color = "#991b1b"
                    verdict_bg = "rgba(239,68,68,0.10)"

                st.markdown(
                    f"""<div style="display:flex;flex-direction:column;align-items:center;
padding:2rem;background:{verdict_bg};border-radius:24px;margin-bottom:1.4rem;
border:1px solid rgba(15,23,42,0.08);">
  <div style="font-size:5rem;font-weight:800;color:{verdict_color};line-height:1;">
    {int(overall)}%
  </div>
  <div style="font-size:1rem;font-weight:600;color:{verdict_color};margin-top:0.4rem;">
    Overall Compatibility
  </div>
  <div style="font-size:0.95rem;color:#a8b8d8;margin-top:0.8rem;text-align:center;max-width:540px;">
    {verdict_text}
  </div>
</div>""",
                    unsafe_allow_html=True,
                )

                def _progress_bar(label, value, color):
                    pct = min(max(int(value), 0), 100)
                    st.markdown(
                        f"""<div style="margin-bottom:1rem;">
<div style="display:flex;justify-content:space-between;font-size:0.88rem;
color:#a8b8d8;margin-bottom:0.3rem;">
  <span><strong>{label}</strong></span>
  <span style="color:{color};font-weight:700;">{pct}%</span>
</div>
<div style="background:rgba(13,28,64,0.85);border-radius:999px;height:10px;overflow:hidden;">
  <div style="width:{pct}%;height:100%;background:{color};border-radius:999px;
  transition:width 0.4s ease;"></div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )

                _progress_bar("Risk Fit", risk_fit, "#0071e3")
                _progress_bar("ESG Fit", esg_fit, "#34c759")
                _progress_bar("Pillar Alignment", pillar_fit, "#5e5ce6")

                # Download report
                report_lines = [
                    "SUSTAINABLE PORTFOLIO RECOMMENDER — INVESTMENT SUMMARY",
                    "=" * 56,
                    "",
                    "INVESTOR PROFILE",
                    f"  Risk attitude      : {classify_risk(gamma)}",
                    f"  Sustainability     : {classify_esg(lambda_raw_avg)}",
                    f"  Risk aversion (γ)  : {gamma:.2f}",
                    f"  ESG preference (λ) : {lambda_raw_avg:.2f} / 4",
                    f"  E / S / G weights  : {w_e:.0%} / {w_s:.0%} / {w_g:.0%}",
                    "",
                    "RECOMMENDED PORTFOLIO",
                    f"  {ticker1} weight    : {recommended['Weight_Asset1']*100:.2f}%",
                    f"  {ticker2} weight    : {recommended['Weight_Asset2']*100:.2f}%",
                    f"  Expected return    : {recommended['Expected_Return']*100:.2f}%",
                    f"  Volatility         : {recommended['Risk_SD']*100:.2f}%",
                    f"  Sharpe ratio       : {recommended['Sharpe_Ratio']:.3f}",
                    f"  ESG score          : {recommended['ESG_Score']:.2f}",
                    "",
                    "COMPATIBILITY SCORES",
                    f"  Overall            : {overall:.1f}%",
                    f"  Risk Fit           : {risk_fit:.1f}%",
                    f"  ESG Fit            : {esg_fit:.1f}%",
                    f"  Pillar Alignment   : {pillar_fit:.1f}%",
                    "",
                    "VERDICT",
                    f"  {verdict_text}",
                    "",
                    "Generated by Sustainable Portfolio Recommender",
                ]
                report_text = "\n".join(report_lines)

                st.download_button(
                    label="Download My Report",
                    data=report_text,
                    file_name="portfolio_report.txt",
                    mime="text/plain",
                )

        except Exception as e:
            with tab1:
                st.error(str(e))
else:
    with tab1:
        st.info("Set your inputs in the sidebar, then click 'Run portfolio optimisation'.")
