# -*- coding: utf-8 -*-
"""
Verdant -- ESG Portfolio Optimiser (Manual Input Version)
=========================================================
Console app: enter asset details manually, get a full
ESG-adjusted portfolio recommendation with behavioural profiling.

Run with:
    py main.py
"""

import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd

# ======================================================================
#  CORE PORTFOLIO MATHS
# ======================================================================

def portfolio_ret(w1, r1, r2):
    return w1 * r1 + (1 - w1) * r2


def portfolio_sd(w1, sd1, sd2, rho):
    var = (w1**2 * sd1**2
           + (1 - w1)**2 * sd2**2
           + 2 * rho * w1 * (1 - w1) * sd1 * sd2)
    return np.sqrt(var)


def portfolio_esg(w1, esg1, esg2):
    return w1 * esg1 + (1 - w1) * esg2


def esg_utility(w1, r1, r2, sd1, sd2, rho, esg1, esg2, gamma, lam):
    ret = portfolio_ret(w1, r1, r2)
    var = portfolio_sd(w1, sd1, sd2, rho) ** 2
    esg = portfolio_esg(w1, esg1, esg2) / 100
    return ret - (gamma / 2) * var + lam * esg


# ======================================================================
#  INPUT HELPERS
# ======================================================================

def get_float(prompt, lo=None, hi=None):
    """Keep prompting until the user enters a valid float in range."""
    while True:
        try:
            v = float(input(prompt))
            if lo is not None and v < lo:
                print(f"  Please enter a value >= {lo}.")
                continue
            if hi is not None and v > hi:
                print(f"  Please enter a value <= {hi}.")
                continue
            return v
        except ValueError:
            print("  Invalid input -- please enter a number.")


SECTORS = [
    "Renewable Energy", "Technology", "Healthcare",
    "Real Estate", "Fossil Fuels", "Tobacco",
    "Weapons", "Gambling", "Other",
]

SIN_SECTORS = {"Fossil Fuels", "Tobacco", "Weapons", "Gambling"}


def get_sector(asset_label):
    """Display a numbered sector menu and return the chosen sector string."""
    print(f"\n  Select sector for {asset_label}:")
    for i, s in enumerate(SECTORS, 1):
        print(f"    {i}. {s}")
    while True:
        try:
            choice = int(input("  Enter number: "))
            if 1 <= choice <= len(SECTORS):
                return SECTORS[choice - 1]
            print(f"  Enter a number between 1 and {len(SECTORS)}.")
        except ValueError:
            print("  Invalid input.")


def sep(char="=", width=62):
    print(char * width)


# ======================================================================
#  FEATURE 1 -- DERIVE GAMMA FROM BEHAVIOUR
# ======================================================================

def get_gamma():
    """
    Ask how much of GBP 1,000 the user would invest in a risky asset,
    then derive risk-aversion coefficient gamma from that choice.
    gamma = 0.3 / ((amount/1000) * 0.09 + 0.001), clipped to [1, 15].
    """
    print("\n  PART A -- RISK AVERSION")
    print("  " + "-" * 48)
    amount = get_float(
        "\n  You have GBP 1,000 to invest. How much would you put\n"
        "  in a risky asset that could gain 20% or lose 10%?\n"
        "  Enter amount (0-1000): GBP ",
        lo=0, hi=1000,
    )
    gamma = 0.3 / ((amount / 1000) * 0.09 + 0.001)
    gamma = max(1.0, min(15.0, gamma))
    print(f"\n  => Risk Aversion gamma = {gamma:.4f}")
    return gamma


# ======================================================================
#  FEATURE 2 -- FETCH ASSET DATA (Yahoo Finance + ESG inputs)
# ======================================================================

def fetch_asset(asset_num):
    """
    Fetch 3 years of daily price data from Yahoo Finance for a ticker.
    Computes annualised return and SD automatically.
    ESG score is pulled from yfinance sustainability tab if available,
    otherwise the user is asked to enter it manually.
    Sector is mapped to the app's sector list (or chosen manually).
    """
    # Map yfinance sector strings to our sector list
    SECTOR_MAP = {
        "technology":                  "Technology",
        "healthcare":                  "Healthcare",
        "real estate":                 "Real Estate",
        "energy":                      "Fossil Fuels",
        "oil":                         "Fossil Fuels",
        "utilities":                   "Renewable Energy",
        "consumer staples":            "Other",
        "consumer discretionary":      "Other",
        "industrials":                 "Other",
        "materials":                   "Other",
        "communication services":      "Technology",
        "financial services":          "Other",
        "financials":                  "Other",
        "basic materials":             "Other",
    }

    while True:
        ticker_raw = input(f"\n  Enter ticker for Asset {asset_num} (e.g. AAPL): ").strip().upper()
        if not ticker_raw:
            continue
        try:
            print(f"  Fetching data for {ticker_raw}...")
            stock = yf.Ticker(ticker_raw)
            hist  = stock.history(period="3y")

            if hist.empty:
                raise ValueError("No price history returned.")

            daily_rets = hist["Close"].pct_change().dropna()
            r  = float(daily_rets.mean() * 252)
            sd = float(daily_rets.std()  * np.sqrt(252))

            info    = stock.info
            name    = info.get("longName", ticker_raw)
            about   = info.get("longBusinessSummary", "")
            if len(about) > 300:
                about = about[:297] + "..."

            # Map yfinance sector to our list
            yf_sector = info.get("sector", "").lower()
            sector = next(
                (v for k, v in SECTOR_MAP.items() if k in yf_sector),
                None,
            )

            # Try to pull ESG score
            esg = None
            try:
                sust = stock.sustainability
                if sust is not None and not sust.empty and "totalEsg" in sust.index:
                    esg = float(sust.loc["totalEsg"].iloc[0])
            except Exception:
                pass

            # Print fetched summary
            print(f"\n  --- Asset {asset_num}: {name} ---")
            print(f"  Ticker:         {ticker_raw}")
            print(f"  Sector:         {info.get('sector', 'Unknown')}")
            if about:
                print(f"  About:          {about}")
            print(f"  Annual Return:  {r*100:.2f}%  (3-year annualised)")
            print(f"  Annual Std Dev: {sd*100:.2f}%")
            if esg is not None:
                print(f"  ESG Score:      {esg:.1f} / 100  (from Yahoo Finance)")
            else:
                print("  ESG Score:      not available via Yahoo Finance")

            # Ask user to confirm or override return/SD
            override = input("\n  Use these return/SD values? (y/n, default y): ").strip().lower()
            if override == "n":
                r  = get_float("  Expected Annual Return (%): ") / 100
                sd = get_float("  Annual Standard Deviation (%): ", lo=0) / 100

            # ESG score — use fetched or ask
            if esg is None:
                esg = get_float("  Enter ESG Score [0-100]: ", lo=0, hi=100)
            else:
                manual = input(f"  Use ESG score {esg:.1f}? (y/n, default y): ").strip().lower()
                if manual == "n":
                    esg = get_float("  Enter ESG Score [0-100]: ", lo=0, hi=100)

            # Sector — use mapped or ask
            if sector is None:
                print(f"  Could not auto-map sector '{info.get('sector', 'Unknown')}'.")
                sector = get_sector(name)
            else:
                print(f"  Mapped sector:  {sector}")
                override_s = input("  Use this sector? (y/n, default y): ").strip().lower()
                if override_s == "n":
                    sector = get_sector(name)

            return {
                "name":        name,
                "ticker":      ticker_raw,
                "r":           r,
                "sd":          sd,
                "esg":         esg,
                "sector":      sector,
                "daily_rets":  daily_rets,
            }

        except Exception as e:
            print(f"  Error: {e}  — please try a different ticker.")


def get_lambda():
    """
    Derive ESG preference lambda from 4 questions (A/B/C/D).
    Each answer scores 0-3; lambda is the average, rounded to 1 dp.
    """
    print("\n  PART B -- ESG PREFERENCE")
    print("  " + "-" * 48)

    questions = [
        (
            "\n  Q1: How important is sustainability in your investment decisions?\n"
            "    A) Not important at all\n"
            "    B) Slightly important\n"
            "    C) Quite important\n"
            "    D) It is my top priority"
        ),
        (
            "\n  Q2: Would you accept lower returns for a greener portfolio?\n"
            "    A) No, returns come first\n"
            "    B) Only if the difference is small\n"
            "    C) Yes, up to a point\n"
            "    D) Yes, without hesitation"
        ),
        (
            "\n  Q3: Do you want to exclude harmful industries from your portfolio?\n"
            "    A) No exclusions needed\n"
            "    B) Maybe for the worst ones\n"
            "    C) Yes, exclude sin stocks\n"
            "    D) Strict exclusions only"
        ),
        (
            "\n  Q4: Which best describes your ESG focus?\n"
            "    A) I do not focus on ESG\n"
            "    B) I care about governance\n"
            "    C) I care about climate\n"
            "    D) Full ESG integration"
        ),
    ]

    score_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    scores = []

    for q in questions:
        print(q)
        while True:
            ans = input("    Your answer (A/B/C/D): ").strip().upper()
            if ans in score_map:
                scores.append(score_map[ans])
                break
            print("    Please enter A, B, C, or D.")

    lam = round(sum(scores) / len(scores), 1)
    print(f"\n  => ESG Preference lambda = {lam}")
    return lam


# ======================================================================
#  FEATURE 4 -- INVESTOR PERSONA
# ======================================================================

def get_persona(gamma, lam):
    if gamma > 7 and lam >= 2:
        return ("Cautious Green Investor",
                "You value capital protection and sustainability above all else.")
    elif gamma > 7:
        return ("Cautious Traditional Investor",
                "Capital preservation is your primary focus.")
    elif gamma <= 4 and lam >= 2:
        return ("Growth-Oriented ESG Investor",
                "You seek strong returns while championing sustainability.")
    elif gamma <= 4:
        return ("Aggressive Return Seeker",
                "You're here for performance -- risk is a tool, not a threat.")
    else:
        return ("Balanced Investor",
                "You seek the sweet spot between returns, risk, and values.")


# ======================================================================
#  CORE OPTIMISATION
# ======================================================================

def optimise(r1, r2, sd1, sd2, rho, esg1, esg2, r_free, gamma, lam):
    """
    Step 1: Find tangency portfolio (max Sharpe -- pure financial).
    Step 2: Find ESG-optimal portfolio (max esg_utility).
    Step 3: Scale each with its own w_star via the CAPM allocation rule.
    """
    weights = np.linspace(0, 1, 1000)

    # Pre-compute all SDs to identify the efficient (upper) half
    sds_all = np.array([portfolio_sd(w, sd1, sd2, rho) for w in weights])
    min_var_idx = int(np.argmin(sds_all))

    # -- Tangency: max Sharpe ------------------------------------------
    sharpes = []
    for w in weights:
        sd = portfolio_sd(w, sd1, sd2, rho)
        sharpes.append(
            (portfolio_ret(w, r1, r2) - r_free) / sd if sd > 0 else -np.inf
        )

    ti   = int(np.argmax(sharpes))
    w1t  = weights[ti]
    r_t  = portfolio_ret(w1t, r1, r2)
    sd_t = portfolio_sd(w1t, sd1, sd2, rho)
    sr_t = float(sharpes[ti])

    w_star_t = (r_t - r_free) / (gamma * sd_t ** 2) if sd_t > 0 else 0.0
    w_star_t = min(max(w_star_t, 0.0), 1.0)   # capped at 1.0 — no leverage

    tang = {
        "w1":    w_star_t * w1t,
        "w2":    w_star_t * (1.0 - w1t),
        "wrf":   1.0 - w_star_t,
        "ret":   r_free + w_star_t * (r_t - r_free),
        "sd":    abs(w_star_t) * sd_t,
        "sharpe": sr_t,
        "esg":   portfolio_esg(w1t, esg1, esg2),
        # unscaled risky portfolio -- used for the chart
        "w1_r":  w1t,
        "ret_r": r_t,
        "sd_r":  sd_t,
    }

    # -- ESG-optimal: max esg_utility ----------------------------------
    # Only search the efficient (upper) half — below min-variance is never optimal
    weights_eff = weights[min_var_idx:]
    utils = [
        esg_utility(w, r1, r2, sd1, sd2, rho, esg1, esg2, gamma, lam)
        for w in weights_eff
    ]
    ei   = int(np.argmax(utils))
    w1e  = weights_eff[ei]
    r_e  = portfolio_ret(w1e, r1, r2)
    sd_e = portfolio_sd(w1e, sd1, sd2, rho)
    sr_e = (r_e - r_free) / sd_e if sd_e > 0 else 0.0

    w_star_e = (r_e - r_free) / (gamma * sd_e ** 2) if sd_e > 0 else 0.0
    w_star_e = min(max(w_star_e, 0.0), 1.0)   # capped at 1.0 — no leverage

    esg_opt = {
        "w1":    w_star_e * w1e,
        "w2":    w_star_e * (1.0 - w1e),
        "wrf":   1.0 - w_star_e,
        "ret":   r_free + w_star_e * (r_e - r_free),
        "sd":    abs(w_star_e) * sd_e,
        "sharpe": sr_e,
        "esg":   portfolio_esg(w1e, esg1, esg2),
        # unscaled risky portfolio -- used for the chart
        "w1_r":  w1e,
        "ret_r": r_e,
        "sd_r":  sd_e,
    }

    return tang, esg_opt, weights


# ======================================================================
#  FEATURE 5 -- SIN STOCK WARNING
# ======================================================================

def sin_stock_warning(a1, a2, lam):
    for a in [a1, a2]:
        if a["sector"] in SIN_SECTORS and lam >= 2:
            print(f"\n{'!' * 62}")
            print(f"  WARNING: {a['name']} operates in {a['sector']}.")
            print(f"  This conflicts with your ESG preferences (lam = {lam:.1f}).")
            print("  Consider whether this aligns with your values.")
            print('!' * 62)


# ======================================================================
#  OUTPUT BLOCKS
# ======================================================================

def print_block1(persona, pdesc, gamma, lam):
    sep()
    print("  BLOCK 1 -- INVESTOR PROFILE")
    sep()
    print(f"  Persona:           {persona}")
    print(f"  {pdesc}")
    print(f"  Risk Aversion  gamma = {gamma:.4f}")
    print(f"  ESG Preference lam   = {lam:.1f}")


def print_block2_and_3(a1, a2, tang, esg_opt):
    """FEATURE 7 -- Side-by-side comparison and Green Cost Calculator."""
    W = 28
    sep()
    print("  BLOCK 2 -- PORTFOLIO RECOMMENDATION")
    sep()

    print(f"\n  {'PURE FINANCIAL OPTIMUM':<{W+7}}  |  {'YOUR ESG PORTFOLIO'}")
    print("  " + "-" * (W + 7) + "--+--" + "-" * (W + 7))

    rows = [
        (a1["name"][:24],  f"{tang['w1']*100:.2f}%",    a1["name"][:24],  f"{esg_opt['w1']*100:.2f}%"),
        (a2["name"][:24],  f"{tang['w2']*100:.2f}%",    a2["name"][:24],  f"{esg_opt['w2']*100:.2f}%"),
        ("Risk-Free",      f"{tang['wrf']*100:.2f}%",   "Risk-Free",      f"{esg_opt['wrf']*100:.2f}%"),
        ("Return",         f"{tang['ret']*100:.2f}%",   "Return",         f"{esg_opt['ret']*100:.2f}%"),
        ("Risk (SD)",      f"{tang['sd']*100:.2f}%",    "Risk (SD)",      f"{esg_opt['sd']*100:.2f}%"),
        ("Sharpe Ratio",   f"{tang['sharpe']:.4f}",     "Sharpe Ratio",   f"{esg_opt['sharpe']:.4f}"),
        ("ESG Score",      f"{tang['esg']:.2f}",        "ESG Score",      f"{esg_opt['esg']:.2f}"),
    ]

    for rl, vl, rr, vr in rows:
        print(f"  {rl:<{W}} {vl:>7}  |  {rr:<{W}} {vr:>7}")

    # Fix 3: note when ESG preferences had no effect on the portfolio
    same_portfolio = abs(tang["w1_r"] - esg_opt["w1_r"]) < 0.005
    if same_portfolio:
        print("\n  Note: Your ESG preferences did not shift the risky portfolio --")
        print("  try assets with more different ESG scores.")

    # BLOCK 3 -- Green Cost
    green_cost = tang["sharpe"] - esg_opt["sharpe"]
    esg_gain   = esg_opt["esg"] - tang["esg"]

    sep("-")
    print("  BLOCK 3 -- GREEN COST CALCULATOR")
    sep("-")
    print(f"  Pure financial optimum:  Sharpe {tang['sharpe']:.4f}  |  ESG score {tang['esg']:.2f}")
    print(f"  Your ESG portfolio:      Sharpe {esg_opt['sharpe']:.4f}  |  ESG score {esg_opt['esg']:.2f}")
    print()
    if green_cost > 0.0001:
        print(f"  Cost of your ESG values: {green_cost:+.4f} Sharpe points")
    else:
        print("  Cost of your ESG values: 0  (ESG is financially free here)")
    print(f"  Sustainability gain:     {esg_gain:+.2f} ESG points")

    return green_cost, esg_gain


def print_block4(esg_score):
    """FEATURE 6 -- Traffic Light ESG Rating."""
    sep()
    print("  BLOCK 4 -- TRAFFIC LIGHT ESG RATING")
    sep()
    if esg_score >= 70:
        print(f"  [GREEN]  Strong ESG Portfolio    (Score: {esg_score:.2f} / 100)")
    elif esg_score >= 45:
        print(f"  [AMBER]  Moderate ESG Portfolio  (Score: {esg_score:.2f} / 100)")
    else:
        print(f"  [RED]    Weak ESG Portfolio      (Score: {esg_score:.2f} / 100)")


def print_block5(a1, a2, esg_opt, esg_score, lam):
    """FEATURE 8 -- ESG Policy Card."""
    sin_exposed = (
        (a1["sector"] in SIN_SECTORS and esg_opt["w1"] > 0.02) or
        (a2["sector"] in SIN_SECTORS and esg_opt["w2"] > 0.02)
    )
    sin_check = "FAIL" if sin_exposed else "PASS"
    status    = "SATISFIED" if esg_score >= 70 and sin_check == "PASS" else "NOT SATISFIED"
    excluded  = [a["sector"] for a in [a1, a2] if a["sector"] in SIN_SECTORS and lam >= 2]

    sep()
    print("  BLOCK 5 -- ESG POLICY CARD")
    sep()
    print("  " + "=" * 42)
    print("  ESG POLICY CARD")
    print("  " + "-" * 42)
    print("  Policy type:      ESG Integration")
    if excluded:
        print(f"  Excluded sectors: {', '.join(excluded)}")
    else:
        print("  Excluded sectors: None flagged")
    print("  Min ESG target:   70")
    print(f"  ESG achieved:     {esg_score:.2f}")
    print(f"  Sin stock check:  {sin_check}")
    print(f"  Status:           {status}")
    print("  " + "=" * 42)


def print_block6(a1, a2, rho, r_free, gamma, lam, esg_opt):
    """FEATURE 9 -- Sensitivity Analysis (lambda + 1)."""
    lam_plus = lam + 1.0
    _, esg_sens, _ = optimise(
        a1["r"], a2["r"], a1["sd"], a2["sd"], rho,
        a1["esg"], a2["esg"], r_free, gamma, lam_plus,
    )

    sep()
    print("  BLOCK 6 -- SENSITIVITY ANALYSIS")
    sep()
    print(f"\n  If your ESG preference increased by 1  (lam: {lam:.1f} => {lam_plus:.1f}):\n")
    print(f"  {a1['name']:<24}: {esg_opt['w1']*100:.2f}%  =>  {esg_sens['w1']*100:.2f}%")
    print(f"  {a2['name']:<24}: {esg_opt['w2']*100:.2f}%  =>  {esg_sens['w2']*100:.2f}%")
    print(f"  ESG score  : {esg_opt['esg']:.2f}  =>  {esg_sens['esg']:.2f}")
    print(f"  Sharpe     : {esg_opt['sharpe']:.4f}  =>  {esg_sens['sharpe']:.4f}")

    if abs(esg_sens["esg"] - esg_opt["esg"]) < 0.5:
        print("\n  Note: your ESG preference is already at maximum effect --")
        print("  all risky allocation favours the greener asset.")


def print_block7(a1, a2, esg_opt, persona, green_cost, esg_gain):
    """FEATURE 10 -- Plain English Summary."""
    cost_phrase = (
        f"costs {green_cost:.4f} Sharpe ratio points"
        if green_cost > 0.0001
        else "costs you nothing -- ESG and performance align here"
    )

    sep()
    print("  BLOCK 7 -- PLAIN ENGLISH SUMMARY")
    sep()
    print(
        f"\n  As a {persona}, you balance financial prudence with a clear\n"
        f"  preference for sustainable investing. Verdant recommends\n"
        f"  allocating {esg_opt['w1']*100:.2f}% to {a1['name']},\n"
        f"  {esg_opt['w2']*100:.2f}% to {a2['name']}, and\n"
        f"  {esg_opt['wrf']*100:.2f}% in risk-free assets -- targeting\n"
        f"  an expected return of {esg_opt['ret']*100:.2f}% at a Sharpe\n"
        f"  ratio of {esg_opt['sharpe']:.4f}. Your ESG preference\n"
        f"  {cost_phrase}, while lifting\n"
        f"  your sustainability score by {esg_gain:.2f} points versus\n"
        f"  the pure financial optimum. ESG is not just ethics -- it\n"
        f"  reflects forward-looking risk from regulation, litigation,\n"
        f"  and transition costs that pure financial models fail to price.\n"
    )


# ======================================================================
#  SECTION 7 -- PLOT
# ======================================================================

def _style_ax(ax):
    """Apply the dark theme to a matplotlib Axes."""
    ax.set_facecolor("#1a1d2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.grid(True, alpha=0.3, color="#333")


def plot_chart(a1, a2, tang, esg_opt, r_free, weights, rho):
    """
    Two-panel figure:
      Left  -- Efficient Frontier with CML and portfolio markers
      Right -- Green Cost Curve (ESG score vs Sharpe ratio)
    """
    rets     = [portfolio_ret(w, a1["r"], a2["r"]) for w in weights]
    sds      = [portfolio_sd(w, a1["sd"], a2["sd"], rho) for w in weights]
    esg_vals = [portfolio_esg(w, a1["esg"], a2["esg"]) for w in weights]
    sharpes  = [
        (portfolio_ret(w, a1["r"], a2["r"]) - r_free) / portfolio_sd(w, a1["sd"], a2["sd"], rho)
        if portfolio_sd(w, a1["sd"], a2["sd"], rho) > 0 else float("nan")
        for w in weights
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle(
        f"Verdant  |  {a1['name']} vs {a2['name']}",
        color="white", fontsize=14, fontweight="bold", y=1.01,
    )

    # ── Panel 1: Efficient Frontier ──────────────────────────────────────
    _style_ax(ax1)

    # Fix 2: upper (efficient) half only — slice from minimum-variance point
    min_var_idx = int(np.argmin(sds))
    rets_upper  = rets[min_var_idx:]
    sds_upper   = sds[min_var_idx:]

    # Frontier -- blue line (upper half only)
    ax1.plot(
        [s * 100 for s in sds_upper],
        [r * 100 for r in rets_upper],
        color="#4dabf7", linewidth=2.5, label="Efficient Frontier", zorder=2,
    )

    # Capital Market Line -- green dashed
    sd_t = tang["sd_r"]
    rt_t = tang["ret_r"]
    if sd_t > 0:
        cml_x = np.linspace(0, max(sds) * 1.4, 300)
        cml_y = r_free + (rt_t - r_free) / sd_t * cml_x
        ax1.plot(
            [x * 100 for x in cml_x],
            [y * 100 for y in cml_y],
            "--", color="#51cf66", linewidth=1.8, alpha=0.85,
            label="Capital Market Line", zorder=3,
        )

    # Tangency -- red star
    ax1.scatter(
        tang["sd_r"] * 100, tang["ret_r"] * 100,
        color="#ff6b6b", s=150, marker="*", zorder=6,
        label=f"Tangency  ({a1['name'][:12]}: {tang['w1_r']*100:.0f}%)",
    )
    ax1.annotate(
        "Tangency", xy=(tang["sd_r"] * 100, tang["ret_r"] * 100),
        xytext=(8, 6), textcoords="offset points",
        color="#ff6b6b", fontsize=9,
    )

    # ESG-optimal -- green diamond
    ax1.scatter(
        esg_opt["sd_r"] * 100, esg_opt["ret_r"] * 100,
        color="#51cf66", s=150, marker="D", zorder=6,
        label=f"ESG Optimal  ({a1['name'][:12]}: {esg_opt['w1_r']*100:.0f}%)",
    )
    ax1.annotate(
        "ESG Optimal", xy=(esg_opt["sd_r"] * 100, esg_opt["ret_r"] * 100),
        xytext=(8, -16), textcoords="offset points",
        color="#51cf66", fontsize=9,
    )

    # Fix 1: actual optimal portfolio -- point on CML scaled by w_star
    ax1.scatter(
        esg_opt["sd"] * 100, esg_opt["ret"] * 100,
        color="#ff9f1c", s=120, marker="o", zorder=7,
        label=f"Your Portfolio  (ret {esg_opt['ret']*100:.1f}%, sd {esg_opt['sd']*100:.1f}%)",
    )
    ax1.annotate(
        "Your Portfolio",
        xy=(esg_opt["sd"] * 100, esg_opt["ret"] * 100),
        xytext=(8, 6), textcoords="offset points",
        color="#ff9f1c", fontsize=9,
    )

    # Risk-free -- blue square
    ax1.scatter(
        0, r_free * 100,
        color="#4dabf7", s=80, marker="s", zorder=6,
        label=f"Risk-Free  ({r_free*100:.1f}%)",
    )
    ax1.annotate(
        "Risk-Free", xy=(0, r_free * 100),
        xytext=(8, 4), textcoords="offset points",
        color="#4dabf7", fontsize=9,
    )

    ax1.set_xlabel("Risk (Standard Deviation %)", fontsize=11)
    ax1.set_ylabel("Expected Return (%)", fontsize=11)
    ax1.set_title("Efficient Frontier", color="white", fontsize=12, fontweight="bold")
    ax1.legend(facecolor="#1a1d2e", labelcolor="white", fontsize=8, edgecolor="#444")

    # ── Panel 2: ESG-Efficient Frontier (Sharpe-ESG Trade-off) ──────────
    _style_ax(ax2)

    green_cost = tang["sharpe"] - esg_opt["sharpe"]
    esg_gain   = esg_opt["esg"] - tang["esg"]

    # Blue trade-off curve (filter NaN)
    valid = [(e, s) for e, s in zip(esg_vals, sharpes) if not np.isnan(s)]
    esg_x, sr_y = zip(*valid) if valid else ([], [])
    ax2.plot(list(esg_x), list(sr_y),
             color="#74c0fc", linewidth=2.5, label="ESG-Sharpe Trade-off", zorder=2)

    # Coordinates
    a_esg, a_sr = tang["esg"],    tang["sharpe"]
    m_esg, m_sr = esg_opt["esg"], esg_opt["sharpe"]

    # Point A — max Sharpe (tangency)
    ax2.scatter(a_esg, a_sr, color="#ff6b6b", s=160, marker="*", zorder=6,
                label=f"A  (Max Sharpe)  ESG {a_esg:.1f} | SR {a_sr:.3f}")
    ax2.annotate(f"A\nSR={a_sr:.3f}", xy=(a_esg, a_sr),
                 xytext=(-42, 6), textcoords="offset points",
                 color="#ff6b6b", fontsize=9, fontweight="bold")

    # Point M — ESG optimal
    ax2.scatter(m_esg, m_sr, color="#51cf66", s=150, marker="D", zorder=6,
                label=f"M  (ESG Optimal)  ESG {m_esg:.1f} | SR {m_sr:.3f}")
    ax2.annotate(f"M\nSR={m_sr:.3f}", xy=(m_esg, m_sr),
                 xytext=(6, -28), textcoords="offset points",
                 color="#51cf66", fontsize=9, fontweight="bold")

    # Draw lecture-style L-shape between A and M
    if abs(esg_gain) > 0.1 or abs(green_cost) > 0.0001:
        # Horizontal dashed red line: from A rightward to M's ESG score
        ax2.plot([a_esg, m_esg], [a_sr, a_sr],
                 "--", color="#ff6b6b", linewidth=1.4, alpha=0.8, zorder=4)
        # Vertical line: drop from A's Sharpe down to M's Sharpe at M's ESG
        ax2.plot([m_esg, m_esg], [a_sr, m_sr],
                 "-", color="#ffd43b", linewidth=1.4, alpha=0.9, zorder=4)

        # Annotation box between the two lines
        mid_sr = (a_sr + m_sr) / 2
        esg_range = max(esg_x) - min(esg_x)
        cost_txt = (
            f"Cost of ESG preference: {-green_cost:+.4f} SR\n"
            f"ESG gain: +{esg_gain:.1f} points"
        )
        ax2.text(m_esg + esg_range * 0.02, mid_sr, cost_txt,
                 color="#ffd43b", fontsize=8, ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#1a1d2e",
                           edgecolor="#ffd43b", alpha=0.92))

    ax2.set_xlabel("Portfolio ESG Score", fontsize=11)
    ax2.set_ylabel("Sharpe Ratio", fontsize=11)
    ax2.set_title("ESG-Efficient Frontier (Sharpe-ESG Trade-off)",
                  color="white", fontsize=11, fontweight="bold")
    ax2.legend(facecolor="#1a1d2e", labelcolor="white", fontsize=8, edgecolor="#444")

    plt.tight_layout()
    plt.savefig("portfolio_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.show()
    print("  Chart saved as portfolio_dashboard.png")


# ======================================================================
#  MAIN
# ======================================================================

def main():
    sep()
    print("  VERDANT -- ESG Portfolio Optimiser")
    sep()

    # -- Section 1: Asset inputs -------------------------------------------
    print("\n=== SECTION 1: ASSET DATA (fetched from Yahoo Finance) ===")
    a1 = fetch_asset(1)
    a2 = fetch_asset(2)

    # Auto-calculate correlation from overlapping return history
    combined = pd.concat([a1["daily_rets"], a2["daily_rets"]], axis=1).dropna()
    rho_auto = float(combined.iloc[:, 0].corr(combined.iloc[:, 1]))
    print(f"\n  Calculated correlation ({a1['ticker']} vs {a2['ticker']}): {rho_auto:.4f}")
    override_rho = input("  Use this correlation? (y/n, default y): ").strip().lower()
    if override_rho == "n":
        rho = get_float("  Enter correlation (-1 to 1): ", lo=-1.0, hi=1.0)
    else:
        rho = rho_auto

    r_free = get_float("\nRisk-Free Rate (%): ") / 100

    # -- Section 2: Investor profiler --------------------------------------
    print("\n=== SECTION 2: INVESTOR PROFILER ===")
    gamma = get_gamma()
    lam   = get_lambda()

    # -- Feature 5: Sin stock warning --------------------------------------
    sin_stock_warning(a1, a2, lam)

    # -- Optimise ----------------------------------------------------------
    tang, esg_opt, weights = optimise(
        a1["r"], a2["r"], a1["sd"], a2["sd"], rho,
        a1["esg"], a2["esg"], r_free, gamma, lam,
    )

    # -- Feature 4: Persona ------------------------------------------------
    persona, pdesc = get_persona(gamma, lam)

    # -- Section 3: All output blocks --------------------------------------
    print("\n=== SECTION 3: RESULTS ===\n")

    print_block1(persona, pdesc, gamma, lam)
    green_cost, esg_gain = print_block2_and_3(a1, a2, tang, esg_opt)
    print_block4(esg_opt["esg"])
    print_block5(a1, a2, esg_opt, esg_opt["esg"], lam)
    print_block6(a1, a2, rho, r_free, gamma, lam, esg_opt)
    print_block7(a1, a2, esg_opt, persona, green_cost, esg_gain)

    # -- Section 7: Chart --------------------------------------------------
    plot_chart(a1, a2, tang, esg_opt, r_free, weights, rho)

    sep()
    print("  Thank you for using Verdant. Invest with purpose.")
    sep()


if __name__ == "__main__":
    main()
