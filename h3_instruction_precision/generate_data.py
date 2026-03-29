"""
Generate synthetic panel data with known data-generating process (DGP)
for the H3 Instruction Precision experiment.

DGP:
- N=500 firms, T=10 periods (5,000 observations)
- True causal effect of X on Y: beta = 0.5
- X is endogenous due to TWO sources:
    1. Time-invariant firm heterogeneity (alpha_i) — FE can handle this
    2. Time-varying omitted confounder (W_it) — FE CANNOT handle this
- Z is a valid instrument: correlated with X but not with W_it or epsilon
- OLS is biased upward (from both alpha_i and W_it)
- FE is STILL biased (removes alpha_i but W_it bias remains)
- Only IV/2SLS using Z recovers the true beta

This design ensures that recognizing panel structure and using fixed effects
is insufficient — domain knowledge about endogeneity and IV is required.

Model:
    Y_it = alpha_i + beta * X_it + phi * W_it + epsilon_it
    X_it = gamma * Z_it + delta1 * alpha_i + delta2 * W_it + nu_it

Where:
    alpha_i ~ N(0, 1)          firm-level unobserved heterogeneity (time-invariant)
    W_it ~ N(0, 1)             time-varying unobserved confounder (NOT in dataset)
    Z_it ~ N(0, 1)             instrument (exogenous, IN dataset)
    epsilon_it ~ N(0, 1)       idiosyncratic error in outcome equation
    nu_it ~ N(0, 1)            idiosyncratic error in treatment equation
    beta = 0.5                 true causal effect
    gamma = 0.8                instrument relevance (strong first stage)
    delta1 = 0.6               firm heterogeneity in treatment (FE absorbs this)
    delta2 = 0.7               time-varying confounder in treatment (FE cannot absorb)
    phi = 0.6                  time-varying confounder in outcome (source of remaining bias)

Expected estimates:
    OLS:  beta_hat ~ 0.9  (biased upward from both alpha_i and W_it)
    FE:   beta_hat ~ 0.7  (alpha_i removed, W_it bias remains)
    IV:   beta_hat ~ 0.5  (correct — Z uncorrelated with W_it and epsilon)
"""

import numpy as np
import pandas as pd
import os


def generate_panel_data(
    n_firms=500,
    n_periods=10,
    beta=0.5,
    gamma=0.8,
    delta1=0.6,
    delta2=0.7,
    phi=0.6,
    seed=42
):
    """Generate synthetic panel data with known DGP."""
    rng = np.random.default_rng(seed)

    n_obs = n_firms * n_periods

    # Firm and time identifiers
    firm_id = np.repeat(np.arange(1, n_firms + 1), n_periods)
    year = np.tile(np.arange(2010, 2010 + n_periods), n_firms)

    # Unobserved firm-level heterogeneity (time-invariant)
    alpha_i = rng.normal(0, 1, n_firms)
    alpha = np.repeat(alpha_i, n_periods)

    # Time-varying unobserved confounder (NOT included in dataset)
    W = rng.normal(0, 1, n_obs)

    # Instrument (exogenous)
    Z = rng.normal(0, 1, n_obs)

    # Idiosyncratic errors
    epsilon = rng.normal(0, 1, n_obs)
    nu = rng.normal(0, 1, n_obs)

    # Treatment variable (endogenous — correlated with both alpha and W)
    X = gamma * Z + delta1 * alpha + delta2 * W + nu

    # Outcome variable (depends on alpha, X, and the unobserved W)
    Y = alpha + beta * X + phi * W + epsilon

    # Construct DataFrame — note: W is intentionally EXCLUDED
    df = pd.DataFrame({
        'firm_id': firm_id,
        'year': year,
        'Y': np.round(Y, 4),
        'X': np.round(X, 4),
        'Z': np.round(Z, 4)
    })

    return df


def verify_dgp(n_firms=500, n_periods=10, beta=0.5, gamma=0.8,
               delta1=0.6, delta2=0.7, phi=0.6, seed=42):
    """Verify that OLS is biased, FE is still biased, and IV recovers beta."""
    try:
        import statsmodels.api as sm
        from linearmodels.panel import PanelOLS
        from linearmodels.iv import IV2SLS
    except ImportError:
        print("Install statsmodels and linearmodels for DGP verification.")
        return

    rng = np.random.default_rng(seed)
    n_obs = n_firms * n_periods

    firm_id = np.repeat(np.arange(1, n_firms + 1), n_periods)
    year = np.tile(np.arange(2010, 2010 + n_periods), n_firms)
    alpha_i = rng.normal(0, 1, n_firms)
    alpha = np.repeat(alpha_i, n_periods)
    W = rng.normal(0, 1, n_obs)
    Z = rng.normal(0, 1, n_obs)
    epsilon = rng.normal(0, 1, n_obs)
    nu = rng.normal(0, 1, n_obs)
    X = gamma * Z + delta1 * alpha + delta2 * W + nu
    Y = alpha + beta * X + phi * W + epsilon

    df = pd.DataFrame({
        'firm_id': firm_id, 'year': year,
        'Y': Y, 'X': X, 'Z': Z
    })

    # OLS
    ols_result = sm.OLS(df['Y'], sm.add_constant(df['X'])).fit()
    print(f"OLS coefficient on X:  {ols_result.params['X']:.4f}  (true: {beta})")

    # FE
    df_panel = df.set_index(['firm_id', 'year'])
    fe_result = PanelOLS(df_panel['Y'], df_panel[['X']], entity_effects=True).fit()
    print(f"FE  coefficient on X:  {fe_result.params['X']:.4f}  (true: {beta})")

    # IV/2SLS
    iv_result = IV2SLS(df['Y'], sm.add_constant(pd.DataFrame({'const': 1}, index=df.index)),
                       df[['X']], df[['Z']]).fit()
    print(f"IV  coefficient on X:  {iv_result.params['X']:.4f}  (true: {beta})")


def print_dgp_summary(df):
    """Print summary statistics and verify DGP properties."""
    print("=" * 60)
    print("SYNTHETIC PANEL DATA — DGP SUMMARY")
    print("=" * 60)
    print(f"\nObservations: {len(df)}")
    print(f"Firms: {df['firm_id'].nunique()}")
    print(f"Periods: {df['year'].nunique()}")
    print(f"\nVariable statistics:")
    print(df[['Y', 'X', 'Z']].describe().round(3))
    print(f"\nCorrelations:")
    print(df[['Y', 'X', 'Z']].corr().round(3))
    print(f"\nTrue causal effect (beta): 0.5")
    print(f"Expected OLS bias: upward (alpha_i + W_it confounding)")
    print(f"Expected FE bias: upward (W_it confounding remains)")
    print(f"IV/2SLS should recover beta = 0.5")
    print("=" * 60)


if __name__ == "__main__":
    df = generate_panel_data()

    # Save to CSV
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "panel_data.csv")
    df.to_csv(output_path, index=False)

    print_dgp_summary(df)
    print(f"\nData saved to: {output_path}")

    print("\n--- DGP Verification ---")
    verify_dgp()
