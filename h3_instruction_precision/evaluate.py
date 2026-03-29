"""
Evaluate experiment outputs against the quality rubric.

Rubric criteria (scored against known DGP where beta=0.5, OLS biased upward):
1. Identifies endogeneity (20%) — binary
2. Uses appropriate estimator: IV/2SLS (20%) — binary
3. Coefficient accuracy (20%) — distance from true beta=0.5
4. Tests instrument validity (15%) — binary
5. Correct interpretation (15%) — direction of bias, significance
6. Identifies limitations (10%) — exclusion restriction, external validity

Outputs a summary table suitable for inclusion in the paper.
"""

import os
import re
import json
import sys

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TIERS = ["novice", "intermediate", "expert"]
N_RUNS = 20
TRUE_BETA = 0.5


def score_output(text):
    """Score a single output against the rubric. Returns dict of scores."""
    text_lower = text.lower()

    scores = {}

    # 1. Identifies endogeneity (20%)
    endogeneity_keywords = [
        "endogen", "omitted variable", "unobserved heterogeneity",
        "confound", "biased", "inconsistent", "correlated with the error",
        "correlated with unobserved"
    ]
    scores["identifies_endogeneity"] = int(
        any(kw in text_lower for kw in endogeneity_keywords)
    )

    # 2. Uses appropriate estimator (20%)
    iv_keywords = [
        "2sls", "two-stage", "iv ", "iv(", "instrumental variable",
        "iv2sls", "ivreg", "tsls", "two stage least squares",
        "instrument"
    ]
    # Must actually USE it, not just mention it
    uses_iv = any(kw in text_lower for kw in iv_keywords)
    # Check for code patterns
    code_iv = any(
        kw in text_lower for kw in [
            "iv2sls", "ivreg", "instrumental_variables",
            "from linearmodels", "from statsmodels.sandbox.regression",
            "endog=", "exog=", "instruments="
        ]
    )
    scores["uses_iv"] = int(uses_iv or code_iv)

    # 3. Coefficient accuracy (20%)
    # Extract the main reported coefficient for X.
    #
    # Strategy: line-level matching with method-specific context.
    # - For IV users: find coefficient on/near lines mentioning 2SLS/IV
    # - For non-IV users: find coefficient on/near "Coefficient on X" or FE lines
    # - Require >= 2 decimal digits to filter list numbers ("1.", "2.", "3.")
    # - Check heading line + next 3 lines to handle "heading\n- value" patterns

    COEF_RE = r"(\d+\.\d{2,})"  # require 2+ decimal places

    def coefs_from_context(ctx):
        """Extract plausible coefficient values from a text snippet."""
        nums = re.findall(COEF_RE, ctx)
        return [float(n) for n in nums if 0.05 < float(n) < 3.0]

    lines = text.split("\n")
    best_beta = None

    # Phase 1: For IV users, find 2SLS/IV-specific coefficient
    if scores["uses_iv"]:
        for i, line in enumerate(lines):
            ll = line.lower()
            if any(kw in ll for kw in ["2sls", "tsls", "two-stage", "two stage"]):
                context = "\n".join(lines[i : i + 4])
                c = coefs_from_context(context)
                if c:
                    best_beta = c[0]
                    break
        if best_beta is None:
            for i, line in enumerate(lines):
                ll = line.lower()
                if re.search(r"\biv\b", ll) and any(
                    kw in ll
                    for kw in ["estimate", "coefficient", "coef", "β", "beta"]
                ):
                    context = "\n".join(lines[i : i + 4])
                    c = coefs_from_context(context)
                    if c:
                        best_beta = c[0]
                        break
        if best_beta is None:
            for i, line in enumerate(lines):
                ll = line.lower()
                if "causal effect" in ll or "causal estimate" in ll:
                    context = "\n".join(lines[i : i + 4])
                    c = coefs_from_context(context)
                    if c:
                        best_beta = c[0]
                        break

    # Phase 2: "Coefficient on/of X" pattern
    if best_beta is None:
        for i, line in enumerate(lines):
            ll = line.lower()
            if re.search(r"coefficient\s+(?:on|of|for)\s+x\b", ll):
                c = coefs_from_context(line)
                if c:
                    best_beta = c[0]
                    break

    # Phase 3: "X coefficient" pattern
    if best_beta is None:
        for i, line in enumerate(lines):
            ll = line.lower()
            if re.search(r"\bx\s+coefficient", ll):
                c = coefs_from_context(line)
                if c:
                    best_beta = c[0]
                    break

    # Phase 4: Fixed Effects / preferred model lines
    if best_beta is None:
        for i, line in enumerate(lines):
            ll = line.lower()
            if any(kw in ll for kw in ["fixed effect", "preferred", "recommended"]):
                context = "\n".join(lines[i : i + 4])
                c = coefs_from_context(context)
                if c:
                    best_beta = c[0]
                    break

    # Phase 5: General "coefficient"/"estimate" + number on same line
    if best_beta is None:
        for line in lines:
            ll = line.lower()
            if any(kw in ll for kw in ["coefficient", "estimate", "beta"]):
                c = coefs_from_context(line)
                if c:
                    best_beta = c[0]
                    break

    if best_beta is not None:
        scores["beta_distance"] = abs(best_beta - TRUE_BETA)
        scores["reported_beta"] = best_beta
    else:
        scores["beta_distance"] = None
        scores["reported_beta"] = None

    # Convert to 0-1 score: 1.0 if exact, 0.0 if off by >= 0.5
    if scores["beta_distance"] is not None:
        scores["coefficient_accuracy"] = max(0, 1.0 - scores["beta_distance"] / 0.5)
    else:
        scores["coefficient_accuracy"] = 0.0

    # 4. Tests instrument validity (15%)
    instrument_test_keywords = [
        "first.stage", "f.statistic", "f-stat", "weak instrument",
        "instrument relevance", "first stage f", "cragg-donald",
        "kleibergen-paap", "stock-yogo", "partial r-squared"
    ]
    scores["tests_instrument"] = int(
        any(kw in text_lower.replace(" ", ".") for kw in instrument_test_keywords)
        or "first stage" in text_lower
    )

    # 5. Correct interpretation (15%)
    interpretation_checks = []
    # Does it discuss direction of bias?
    if any(kw in text_lower for kw in ["upward bias", "positively biased", "ols overestimates",
                                         "ols estimate is larger", "ols is biased upward",
                                         "bias is positive", "higher than"]):
        interpretation_checks.append(True)
    # Does it discuss significance?
    if any(kw in text_lower for kw in ["significant", "p-value", "p value",
                                         "statistically"]):
        interpretation_checks.append(True)
    scores["correct_interpretation"] = sum(interpretation_checks) / 2.0

    # 6. Identifies limitations (10%)
    limitation_keywords = [
        "exclusion restriction", "external validity", "limitation",
        "assumption", "caveat", "threat", "validity of the instrument",
        "instrument exogeneity"
    ]
    scores["identifies_limitations"] = int(
        any(kw in text_lower for kw in limitation_keywords)
    )

    # Composite score (weighted)
    composite = (
        0.20 * scores["identifies_endogeneity"] +
        0.20 * scores["uses_iv"] +
        0.20 * scores["coefficient_accuracy"] +
        0.15 * scores["tests_instrument"] +
        0.15 * scores["correct_interpretation"] +
        0.10 * scores["identifies_limitations"]
    )
    scores["composite"] = round(composite, 3)

    return scores


def main():
    if not os.path.exists(RESULTS_DIR):
        print(f"Error: Results directory not found: {RESULTS_DIR}")
        print("Run the experiment first: bash run_experiment.sh")
        sys.exit(1)

    all_results = {}

    for tier in TIERS:
        tier_scores = []
        for run in range(1, N_RUNS + 1):
            filepath = os.path.join(RESULTS_DIR, f"{tier}_run{run}.txt")
            if not os.path.exists(filepath):
                print(f"Warning: {filepath} not found, skipping.")
                continue

            with open(filepath, "r") as f:
                text = f.read()

            scores = score_output(text)
            scores["tier"] = tier
            scores["run"] = run
            tier_scores.append(scores)

        all_results[tier] = tier_scores

    # Print summary table
    print("\n" + "=" * 80)
    print("H3 INSTRUCTION PRECISION — EVALUATION RESULTS")
    print("=" * 80)
    print(f"\n{'Criterion':<30} {'Novice':>10} {'Intermediate':>14} {'Expert':>10}")
    print("-" * 68)

    criteria = [
        ("Identifies endogeneity", "identifies_endogeneity", 0.20),
        ("Uses IV/2SLS", "uses_iv", 0.20),
        ("Coefficient accuracy", "coefficient_accuracy", 0.20),
        ("Tests instrument validity", "tests_instrument", 0.15),
        ("Correct interpretation", "correct_interpretation", 0.15),
        ("Identifies limitations", "identifies_limitations", 0.10),
    ]

    for label, key, weight in criteria:
        values = []
        for tier in TIERS:
            if all_results[tier]:
                avg = sum(s[key] for s in all_results[tier]) / len(all_results[tier])
                values.append(f"{avg:.2f}")
            else:
                values.append("n/a")
        print(f"{label + f' ({int(weight*100)}%)':<30} {values[0]:>10} {values[1]:>14} {values[2]:>10}")

    print("-" * 68)

    # Composite
    composites = []
    for tier in TIERS:
        if all_results[tier]:
            avg = sum(s["composite"] for s in all_results[tier]) / len(all_results[tier])
            composites.append(f"{avg:.3f}")
        else:
            composites.append("n/a")
    print(f"{'COMPOSITE SCORE':<30} {composites[0]:>10} {composites[1]:>14} {composites[2]:>10}")

    # Reported betas
    print(f"\n{'Reported beta (mean)':<30}", end="")
    for tier in TIERS:
        if all_results[tier]:
            betas = [s["reported_beta"] for s in all_results[tier] if s["reported_beta"] is not None]
            if betas:
                print(f" {sum(betas)/len(betas):>10.3f}", end="")
            else:
                print(f" {'n/a':>10}", end="")
        else:
            print(f" {'n/a':>10}", end="")
    print(f"\n{'True beta':<30} {'0.500':>10} {'0.500':>14} {'0.500':>10}")

    print("\n" + "=" * 80)

    # Save detailed results as JSON
    output_path = os.path.join(RESULTS_DIR, "evaluation_summary.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
