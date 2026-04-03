import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import yfinance as yf
import streamlit as st


def classify_risk(gamma):
    if gamma >= 6.5:
        return "Defensive"
    elif gamma >= 4.5:
        return "Balanced"
    return "Growth-Oriented"


def classify_esg(lambda_raw_avg):
    if lambda_raw_avg >= 3.5:
        return "Sustainability-Led"
    elif lambda_raw_avg >= 2.5:
        return "ESG-Aware"
    return "Low ESG Priority"


SIN_INDUSTRIES = [
    "Tobacco",
    "Gambling",
    "Resorts & Casinos",
    "Oil & Gas E&P",
    "Oil & Gas Integrated",
    "Oil & Gas Midstream",
    "Oil & Gas Refining & Marketing",
    "Oil & Gas Equipment & Services",
    "Oil & Gas Drilling",
    "Thermal Coal",
]


def is_sin_industry(industry):
    return industry in SIN_INDUSTRIES


ESG_DEFAULT_SOURCE = "https://raw.githubusercontent.com/jyew0812/Sustainable-Finance/main/S.Data.xlsx"


def _normalise_ticker(value):
    if value is None:
        return ""
    return str(value).strip().upper()


def _ticker_variants(ticker):
    t = _normalise_ticker(ticker)
    if not t:
        return []
    variants = [t]
    if "-" in t:
        variants.append(t.replace("-", "."))
    if "." in t:
        variants.append(t.replace(".", "-"))
    return list(dict.fromkeys(variants))


def weighted_esg(e, s, g, w_e, w_s, w_g):
    return w_e * e + w_s * s + w_g * g


def _to_raw_github_url(source):
    if not isinstance(source, str):
        return source
    if "github.com" in source and "/blob/" in source:
        source = source.replace("https://github.com/", "https://raw.githubusercontent.com/")
        source = source.replace("/blob/", "/")
    return source


def _load_esg_data_impl(path_or_file):
    # 'valuedate' or 'year' both accepted as the date column
    required_strict = ["ticker", "fieldid", "valuescore"]
    date_col_candidates = ["valuedate", "year"]
    all_accepted = set(required_strict) | set(date_col_candidates)
    source = _to_raw_github_url(path_or_file)
    source_name = getattr(path_or_file, "name", str(source)).lower()

    if source_name.endswith(".xlsx") or source_name.endswith(".xls"):
        try:
            esg_raw = pd.read_excel(source, dtype=str)
        except Exception as exc:
            raise ValueError(f"Unable to read ESG Excel file: {exc}")
        esg_raw.columns = [str(c).strip().lower() for c in esg_raw.columns]
        missing = [c for c in required_strict if c not in esg_raw.columns]
        if missing:
            raise ValueError(f"Missing required ESG columns in Excel file: {missing}")
        date_col = next((c for c in date_col_candidates if c in esg_raw.columns), None)
        cols_to_load = required_strict + ([date_col] if date_col else [])
        esg_filtered = esg_raw[cols_to_load].copy()
        esg_filtered = esg_filtered[esg_filtered["fieldid"].isin(["4", "5", "6"])]
    else:
        chunks = []
        last_error = None
        for enc in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
            try:
                reader = pd.read_csv(
                    source,
                    usecols=lambda c: str(c).strip().lower() in all_accepted,
                    dtype=str,
                    chunksize=300000,
                    encoding=enc,
                )
                for chunk in reader:
                    chunk.columns = [str(c).strip().lower() for c in chunk.columns]
                    missing_cols = [c for c in required_strict if c not in chunk.columns]
                    if missing_cols:
                        continue
                    chunk = chunk[chunk["fieldid"].isin(["4", "5", "6"])]
                    chunks.append(chunk)
                last_error = None
                break
            except Exception as exc:
                chunks = []
                last_error = exc

        if last_error is not None:
            raise ValueError(f"Unable to read ESG CSV file: {last_error}")
        if not chunks:
            raise ValueError("No ESG rows were found for fieldid 4, 5, 6 in the ESG CSV file.")
        esg_filtered = pd.concat(chunks, ignore_index=True)

    # Normalise date column: accept 'year' as fallback for 'valuedate'
    if "valuedate" not in esg_filtered.columns and "year" in esg_filtered.columns:
        esg_filtered = esg_filtered.rename(columns={"year": "valuedate"})

    esg_filtered["ticker"] = esg_filtered["ticker"].map(_normalise_ticker)
    esg_filtered["fieldid"] = pd.to_numeric(esg_filtered["fieldid"], errors="coerce").astype("Int64")
    esg_filtered["valuescore"] = pd.to_numeric(esg_filtered["valuescore"], errors="coerce")

    if "valuedate" in esg_filtered.columns:
        # If the column contains plain 4-digit years, convert to end-of-year dates
        sample = esg_filtered["valuedate"].dropna().head(20)
        if all(str(v).strip().isdigit() and len(str(v).strip()) == 4 for v in sample):
            esg_filtered["valuedate"] = pd.to_datetime(
                esg_filtered["valuedate"].astype(str).str.strip() + "-12-31", errors="coerce"
            )
        else:
            esg_filtered["valuedate"] = pd.to_datetime(esg_filtered["valuedate"], errors="coerce")
    else:
        esg_filtered["valuedate"] = pd.NaT

    # Convert 0–1 scale to 0–100 for display consistency
    valid_scores = esg_filtered["valuescore"].dropna()
    if len(valid_scores) > 0 and valid_scores.max() <= 1.0:
        esg_filtered["valuescore"] = esg_filtered["valuescore"] * 100

    esg_filtered = esg_filtered.dropna(subset=["ticker", "fieldid", "valuescore"])
    esg_filtered = esg_filtered.sort_values(["ticker", "fieldid", "valuedate"])
    latest_by_ticker = esg_filtered.drop_duplicates(subset=["ticker", "fieldid"], keep="last")

    pivot = latest_by_ticker.pivot(index="ticker", columns="fieldid", values="valuescore").reset_index()
    pivot = pivot.rename(columns={4: "E", 5: "G", 6: "S"})

    for col in ["E", "G", "S"]:
        if col not in pivot.columns:
            pivot[col] = np.nan

    pivot["ESG"] = 0.33 * pivot["E"] + 0.33 * pivot["G"] + 0.33 * pivot["S"]
    esg_lookup = pivot.set_index("ticker")[["E", "G", "S", "ESG"]].to_dict(orient="index")

    return esg_filtered, pivot[["ticker", "E", "G", "S", "ESG"]], esg_lookup


@st.cache_data(show_spinner=False)
def load_esg_data_from_path(path):
    return _load_esg_data_impl(path)


def load_esg_data_from_uploaded(uploaded_file):
    uploaded_file.seek(0)
    return _load_esg_data_impl(uploaded_file)


@st.cache_data(show_spinner=False)
def fetch_ticker_profile(ticker):
    if not ticker:
        return None

    ticker_obj = yf.Ticker(ticker)
    info = {}

    try:
        info = ticker_obj.get_info() or {}
    except Exception:
        info = {}

    if not info:
        try:
            info = ticker_obj.info or {}
        except Exception:
            info = {}

    sector = (
        info.get("sector")
        or info.get("sectorDisp")
        or info.get("sectorKey")
        or "Unavailable"
    )
    industry = (
        info.get("industry")
        or info.get("industryDisp")
        or info.get("industryKey")
        or "Unavailable"
    )
    short_name = (
        info.get("shortName")
        or info.get("longName")
        or info.get("displayName")
        or ticker
    )

    if sector == "Unavailable" or industry == "Unavailable":
        try:
            search = yf.Search(ticker, max_results=1)
            quotes = getattr(search, "quotes", []) or []
        except Exception:
            quotes = []

        if quotes:
            quote = quotes[0]
            short_name = (
                quote.get("shortname")
                or quote.get("longname")
                or quote.get("dispSecIndFlag")
                or short_name
            )
            sector = (
                quote.get("sector")
                or quote.get("sectorDisp")
                or quote.get("sectorKey")
                or sector
            )
            industry = (
                quote.get("industry")
                or quote.get("industryDisp")
                or quote.get("industryKey")
                or industry
            )

    if sector == "Unavailable" or industry == "Unavailable":
        try:
            quote_type = ticker_obj.get_history_metadata() or {}
        except Exception:
            quote_type = {}

        short_name = quote_type.get("shortName") or short_name

    return {
        "name": short_name,
        "sector": sector,
        "industry": industry,
    }


@st.cache_data(show_spinner=False)
def fetch_market_data(ticker1, ticker2, period):
    data = yf.download([ticker1, ticker2], period=period, auto_adjust=True, progress=False)

    if data.empty:
        raise ValueError("No data was downloaded. Check the tickers and try again.")

    if "Close" in data.columns:
        prices = data["Close"].copy()
    else:
        prices = data.copy()

    if isinstance(prices, pd.Series):
        raise ValueError("Could not retrieve both tickers properly.")

    prices = prices[[ticker1, ticker2]].dropna()

    if prices.empty or len(prices) < 30:
        raise ValueError("Insufficient price history. Choose different tickers or a longer period.")

    returns = prices.pct_change().dropna()

    mean_returns = returns.mean() * 252
    volatilities = returns.std() * np.sqrt(252)
    correlation = returns[ticker1].corr(returns[ticker2])
    return {
        "prices": prices,
        "returns": returns,
        "r1": float(mean_returns[ticker1]),
        "r2": float(mean_returns[ticker2]),
        "sd1": float(volatilities[ticker1]),
        "sd2": float(volatilities[ticker2]),
        "corr": float(correlation),
    }


@st.cache_data(show_spinner=False)
def fetch_universe_returns(tickers, period):
    # Keep the universe manageable for app responsiveness.
    clean_tickers = [t for t in tickers if isinstance(t, str) and t and len(t) <= 8]
    clean_tickers = list(dict.fromkeys(clean_tickers))[:600]
    if not clean_tickers:
        return pd.DataFrame(columns=["ticker", "Expected_Return", "Volatility"])

    all_rows = []
    chunk_size = 120
    for i in range(0, len(clean_tickers), chunk_size):
        chunk = clean_tickers[i:i + chunk_size]
        try:
            data = yf.download(chunk, period=period, auto_adjust=True, progress=False)
            if data.empty:
                continue
            prices = data["Close"].copy() if "Close" in data.columns else data.copy()
            if isinstance(prices, pd.Series):
                prices = prices.to_frame(name=chunk[0])
            prices = prices.dropna(how="all")
            returns = prices.pct_change().dropna(how="all")
            if returns.empty:
                continue
            mean_returns = returns.mean() * 252
            volatilities = returns.std() * np.sqrt(252)
            chunk_df = pd.DataFrame(
                {
                    "ticker": mean_returns.index.astype(str),
                    "Expected_Return": mean_returns.values.astype(float),
                    "Volatility": volatilities.values.astype(float),
                }
            )
            all_rows.append(chunk_df)
        except Exception:
            continue

    if not all_rows:
        return pd.DataFrame(columns=["ticker", "Expected_Return", "Volatility"])

    out = pd.concat(all_rows, ignore_index=True)
    out["ticker"] = out["ticker"].astype(str).str.upper().str.strip()
    out = out.drop_duplicates(subset=["ticker"], keep="last")
    return out


def find_sustainable_alternatives(base_ticker, base_return, base_esg, candidates_df, top_n=5):
    filtered = candidates_df[
        (candidates_df["ticker"] != base_ticker)
        & (candidates_df["Expected_Return"] >= base_return)
        & (candidates_df["ESG"] >= base_esg)
    ].copy()
    if filtered.empty:
        return filtered
    filtered = filtered.sort_values(["Expected_Return", "ESG"], ascending=[False, False])
    return filtered.head(top_n)


def portfolio_return(w1, r1, r2):
    w2 = 1 - w1
    return w1 * r1 + w2 * r2


def portfolio_variance(w1, sd1, sd2, corr):
    w2 = 1 - w1
    return (w1 ** 2) * (sd1 ** 2) + (w2 ** 2) * (sd2 ** 2) + 2 * w1 * w2 * corr * sd1 * sd2


def portfolio_esg(w1, esg1, esg2):
    w2 = 1 - w1
    return w1 * esg1 + w2 * esg2


def esg_utility_function(port_return_value, port_variance, port_esg_score, gamma, lambda_esg):
    return port_return_value - 0.5 * gamma * port_variance + lambda_esg * port_esg_score


def utility_function(expected_complete_return, complete_variance, gamma):
    return expected_complete_return - 0.5 * gamma * complete_variance


def build_portfolio_table(r1, r2, sd1, sd2, corr, rf, esg1, esg2, gamma, lambda_esg):
    weights = np.linspace(0, 1, 1001)
    rows = []

    for w1 in weights:
        w2 = 1 - w1
        ret = portfolio_return(w1, r1, r2)
        var = portfolio_variance(w1, sd1, sd2, corr)
        risk = np.sqrt(var)
        esg_score = portfolio_esg(w1, esg1, esg2)
        sharpe = (ret - rf) / risk if risk > 0 else np.nan
        utility = esg_utility_function(ret, var, esg_score, gamma, lambda_esg)

        rows.append({
            "Weight_Asset1": w1,
            "Weight_Asset2": w2,
            "Expected_Return": ret,
            "Variance": var,
            "Risk_SD": risk,
            "ESG_Score": esg_score,
            "Sharpe_Ratio": sharpe,
            "Utility": utility,
        })

    return pd.DataFrame(rows)


def select_recommended_portfolio(df):
    return df.loc[df["Utility"].idxmax()]


def select_max_sharpe_portfolio(df):
    return df.loc[df["Sharpe_Ratio"].idxmax()]


def build_complete_portfolio(tangency_portfolio, rf, gamma):
    tangency_excess_return = tangency_portfolio["Expected_Return"] - rf
    tangency_variance = tangency_portfolio["Variance"]

    if tangency_variance <= 0:
        raise ValueError("Tangency portfolio variance must be positive to compute the complete portfolio.")

    y = tangency_excess_return / (gamma * tangency_variance)
    expected_complete_return = rf + y * tangency_excess_return
    complete_variance = (y ** 2) * tangency_variance
    complete_risk = np.sqrt(complete_variance)
    utility = utility_function(expected_complete_return, complete_variance, gamma)

    return {
        "y": y,
        "weight_risk_free": 1 - y,
        "Expected_Return": expected_complete_return,
        "Variance": complete_variance,
        "Risk_SD": complete_risk,
        "Utility": utility,
        "Weight_Asset1": y * tangency_portfolio["Weight_Asset1"],
        "Weight_Asset2": y * tangency_portfolio["Weight_Asset2"],
        "ESG_Score": tangency_portfolio["ESG_Score"],
        "Sharpe_Ratio": tangency_portfolio["Sharpe_Ratio"],
    }


def compute_portfolio_compatibility(
    gamma, lambda_raw_avg, w_e, w_s, w_g,
    recommended, esg1_data, esg2_data, w1, w2
):
    import numpy as np

    # 1. Risk compatibility
    vol = recommended.get("Risk_SD", 0)
    if vol < 0.12:
        vol_level = 1      # Low
    elif vol < 0.22:
        vol_level = 2      # Medium
    else:
        vol_level = 3      # High

    # gamma>=6.5 wants Low, >=4.5 Medium, else High
    if gamma >= 6.5:
        preferred_vol = 1
    elif gamma >= 4.5:
        preferred_vol = 2
    else:
        preferred_vol = 3

    risk_compatibility = max(0, 100 - abs(vol_level - preferred_vol) * 40)

    # 2. ESG compatibility
    e1 = (esg1_data or {}).get("ESG", 50)
    e2 = (esg2_data or {}).get("ESG", 50)
    blended_esg = w1 * e1 + w2 * e2
    expected_esg = ((lambda_raw_avg - 1) / 3) * 100
    esg_compatibility = max(0, 100 - abs(blended_esg - expected_esg))

    # 3. Pillar alignment (cosine similarity)
    E1 = (esg1_data or {}).get("E", 33)
    S1 = (esg1_data or {}).get("S", 33)
    G1 = (esg1_data or {}).get("G", 33)
    E2 = (esg2_data or {}).get("E", 33)
    S2 = (esg2_data or {}).get("S", 33)
    G2 = (esg2_data or {}).get("G", 33)
    bE = (w1 * E1 + w2 * E2) / 100
    bS = (w1 * S1 + w2 * S2) / 100
    bG = (w1 * G1 + w2 * G2) / 100
    inv = np.array([w_e, w_s, w_g])
    stock = np.array([bE, bS, bG])
    denom = (np.linalg.norm(inv) * np.linalg.norm(stock))
    pillar_alignment = float(np.dot(inv, stock) / denom) * 100 if denom > 0 else 50.0

    # 4. Overall
    overall = 0.4 * risk_compatibility + 0.35 * esg_compatibility + 0.25 * pillar_alignment

    return {
        "risk_compatibility": round(risk_compatibility, 1),
        "esg_compatibility": round(esg_compatibility, 1),
        "pillar_alignment": round(pillar_alignment, 1),
        "overall_compatibility": round(overall, 1),
    }


def style_axis(ax, x_percent=False, y_percent=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors="#374151", labelsize=11)
    ax.grid(True, color="#e5e7eb", linewidth=0.9, alpha=0.9)
    ax.set_axisbelow(True)
    ax.title.set_color("#111827")
    ax.xaxis.label.set_color("#374151")
    ax.yaxis.label.set_color("#374151")

    if x_percent:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:.0f}%"))
    if y_percent:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 100:.0f}%"))


def add_end_label(ax, x_value, y_value, label, color):
    ax.annotate(
        label,
        (x_value, y_value),
        textcoords="offset points",
        xytext=(8, 0),
        va="center",
        fontsize=10,
        color=color,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e5e7eb", alpha=0.95)
    )


def make_frontier_figure(df, tangency, recommended, ticker1, ticker2, r1, r2, sd1, sd2):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    frontier_color = "#0071e3"
    tangency_color = "#111827"
    recommended_color = "#34c759"

    ax.plot(df["Risk_SD"], df["Expected_Return"], linewidth=2.8, color=frontier_color)
    ax.scatter(
        tangency["Risk_SD"], tangency["Expected_Return"], s=150, marker="X",
        color=tangency_color, linewidths=1.2
    )
    ax.scatter(
        recommended["Risk_SD"], recommended["Expected_Return"], s=150, marker="D",
        color=recommended_color, edgecolors="white", linewidths=1.2
    )
    ax.scatter([sd1, sd2], [r1, r2], s=105, color="#a1a1aa")

    add_end_label(ax, df["Risk_SD"].iloc[-1], df["Expected_Return"].iloc[-1], "Frontier", frontier_color)
    add_end_label(ax, tangency["Risk_SD"], tangency["Expected_Return"], "Tangency portfolio", tangency_color)
    add_end_label(ax, recommended["Risk_SD"], recommended["Expected_Return"], "Recommended portfolio", recommended_color)
    ax.annotate(ticker1, (sd1, r1), textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.annotate(ticker2, (sd2, r2), textcoords="offset points", xytext=(6, 6), fontsize=10)

    ax.set_xlabel("Portfolio Risk (Standard Deviation)")
    ax.set_ylabel("Expected Annual Return")
    ax.set_title("Risky Asset Frontier")
    style_axis(ax, x_percent=True, y_percent=True)
    fig.tight_layout()
    return fig


def make_cml_figure(df, tangency, complete_portfolio, rf, ticker1, ticker2, r1, r2, sd1, sd2):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    frontier_color = "#0071e3"
    cml_color = "#34c759"
    tangency_color = "#111827"
    complete_color = "#ff9f0a"
    risk_free_color = "#5e5ce6"

    cml_risk = np.linspace(0, max(df["Risk_SD"].max(), complete_portfolio["Risk_SD"]) * 1.15, 300)
    cml_return = rf + tangency["Sharpe_Ratio"] * cml_risk

    ax.plot(df["Risk_SD"], df["Expected_Return"], linewidth=2.8, color=frontier_color)
    ax.plot(cml_risk, cml_return, linewidth=2.8, color=cml_color, linestyle="--")
    ax.scatter(
        tangency["Risk_SD"], tangency["Expected_Return"], s=160, marker="X",
        color=tangency_color, linewidths=1.2
    )
    ax.scatter(
        complete_portfolio["Risk_SD"], complete_portfolio["Expected_Return"], s=150, marker="D",
        color=complete_color, edgecolors="white", linewidths=1.2
    )
    ax.scatter(0, rf, s=110, color=risk_free_color)
    ax.scatter([sd1, sd2], [r1, r2], s=95, color="#a1a1aa")

    add_end_label(ax, df["Risk_SD"].iloc[-1], df["Expected_Return"].iloc[-1], "Frontier", frontier_color)
    add_end_label(ax, cml_risk[-1], cml_return[-1], "Capital market line", cml_color)
    add_end_label(ax, tangency["Risk_SD"], tangency["Expected_Return"], "Tangency portfolio", tangency_color)
    add_end_label(
        ax,
        complete_portfolio["Risk_SD"],
        complete_portfolio["Expected_Return"],
        "Optimal complete portfolio",
        complete_color,
    )
    ax.annotate("Risk-free", (0, rf), textcoords="offset points", xytext=(8, 8), fontsize=10)
    ax.annotate(ticker1, (sd1, r1), textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.annotate(ticker2, (sd2, r2), textcoords="offset points", xytext=(6, 6), fontsize=10)

    ax.set_xlabel("Portfolio Risk (Standard Deviation)")
    ax.set_ylabel("Expected Annual Return")
    ax.set_title("Efficient Frontier and Capital Market Line")
    style_axis(ax, x_percent=True, y_percent=True)
    fig.tight_layout()
    return fig


def make_esg_tradeoff_figure(df, recommended):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    tradeoff_color = "#5e5ce6"
    recommended_color = "#34c759"

    ax.plot(df["ESG_Score"], df["Expected_Return"], linewidth=2.8, color=tradeoff_color)
    ax.scatter(
        recommended["ESG_Score"], recommended["Expected_Return"], s=150, marker="D",
        color=recommended_color, edgecolors="white", linewidths=1.2
    )

    add_end_label(ax, df["ESG_Score"].iloc[-1], df["Expected_Return"].iloc[-1], "Trade-off", tradeoff_color)
    add_end_label(ax, recommended["ESG_Score"], recommended["Expected_Return"], "Recommended portfolio", recommended_color)

    ax.set_xlabel("Portfolio ESG Score")
    ax.set_ylabel("Expected Annual Return")
    ax.set_title("ESG Portfolio Frontier and Recommended Portfolio")
    style_axis(ax, y_percent=True)
    fig.tight_layout()
    return fig


def make_esg_efficient_frontier_figure(df, tangency, recommended):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    curve = df.sort_values("ESG_Score")
    frontier_color = "#5e5ce6"
    tangency_color = "#ff6b6b"
    recommended_color = "#34c759"
    guide_color = "#f59e0b"

    ax.plot(curve["ESG_Score"], curve["Sharpe_Ratio"], linewidth=2.8, color=frontier_color)
    ax.scatter(
        tangency["ESG_Score"], tangency["Sharpe_Ratio"], s=220, marker="*",
        color=tangency_color, edgecolors="white", linewidths=1.0
    )
    ax.scatter(
        recommended["ESG_Score"], recommended["Sharpe_Ratio"], s=180, marker="D",
        color=recommended_color, edgecolors="white", linewidths=1.2
    )

    ax.hlines(
        tangency["Sharpe_Ratio"],
        xmin=tangency["ESG_Score"],
        xmax=recommended["ESG_Score"],
        colors=tangency_color,
        linestyles="--",
        linewidth=2.0,
        alpha=0.9,
    )
    ax.vlines(
        recommended["ESG_Score"],
        ymin=recommended["Sharpe_Ratio"],
        ymax=tangency["Sharpe_Ratio"],
        colors=guide_color,
        linestyles="-",
        linewidth=2.0,
        alpha=0.95,
    )

    add_end_label(ax, curve["ESG_Score"].iloc[-1], curve["Sharpe_Ratio"].iloc[-1], "Sharpe-ESG trade-off", frontier_color)
    add_end_label(
        ax,
        tangency["ESG_Score"],
        tangency["Sharpe_Ratio"],
        f"Tangency | SR {tangency['Sharpe_Ratio']:.3f}",
        tangency_color,
    )
    add_end_label(
        ax,
        recommended["ESG_Score"],
        recommended["Sharpe_Ratio"],
        f"Recommended | SR {recommended['Sharpe_Ratio']:.3f}",
        recommended_color,
    )

    sharpe_gap = tangency["Sharpe_Ratio"] - recommended["Sharpe_Ratio"]
    esg_gain = recommended["ESG_Score"] - tangency["ESG_Score"]
    ax.annotate(
        f"Green cost: {sharpe_gap:+.3f} SR\nESG gain: {esg_gain:+.2f}",
        (recommended["ESG_Score"], tangency["Sharpe_Ratio"]),
        textcoords="offset points",
        xytext=(14, -58),
        fontsize=10,
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#f59e0b", alpha=0.98)
    )

    ax.set_xlabel("Portfolio ESG Score")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("ESG-Efficient Frontier (Sharpe-ESG Trade-off)")
    style_axis(ax)
    fig.tight_layout()
    return fig


def make_price_history_figure(prices, ticker1, ticker2):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    color1 = "#0071e3"
    color2 = "#f97316"

    ax.plot(prices.index, prices[ticker1], linewidth=2.8, color=color1)
    ax.plot(prices.index, prices[ticker2], linewidth=2.8, color=color2)

    add_end_label(ax, prices.index[-1], prices[ticker1].iloc[-1], ticker1, color1)
    add_end_label(ax, prices.index[-1], prices[ticker2].iloc[-1], ticker2, color2)

    ax.set_title("Historical Price Performance")
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Closing Price")
    style_axis(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def make_esg_radar_figure(esg1_data, esg2_data, ticker1, ticker2, w_e, w_s, w_g):
    categories = ["Environmental (E)", "Social (S)", "Governance (G)"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    def _get_vals(esg_data):
        if esg_data is None:
            return [0.5, 0.5, 0.5]
        return [
            min(max(float(esg_data.get("E") or 0.5), 0), 1),
            min(max(float(esg_data.get("S") or 0.5), 0), 1),
            min(max(float(esg_data.get("G") or 0.5), 0), 1),
        ]

    vals1 = _get_vals(esg1_data) + _get_vals(esg1_data)[:1]
    vals2 = _get_vals(esg2_data) + _get_vals(esg2_data)[:1]
    inv_w = [w_e, w_s, w_g, w_e]

    ax.plot(angles, vals1, color="#0071e3", linewidth=2.5, label=ticker1)
    ax.fill(angles, vals1, color="#0071e3", alpha=0.12)
    ax.plot(angles, vals2, color="#5e5ce6", linewidth=2.5, label=ticker2)
    ax.fill(angles, vals2, color="#5e5ce6", alpha=0.12)
    ax.plot(angles, inv_w, color="#34c759", linewidth=2.0, linestyle="--", label="Your ESG Priorities")
    ax.fill(angles, inv_w, color="#34c759", alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10, color="#374151")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=8, color="#9ca3af")
    ax.grid(color="#e5e7eb", linewidth=0.8)
    ax.spines["polar"].set_color("#e5e7eb")
    ax.set_title("ESG Dimension Radar", size=13, color="#111827", pad=20, fontweight="600")
    ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.15), framealpha=0.95, fontsize=9)
    fig.tight_layout()
    return fig
