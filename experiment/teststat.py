
#!/usr/bin/env python3

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.stats import norm


# --------------------------------------------------
# 1. Arguments
# --------------------------------------------------

parser = argparse.ArgumentParser(
    description="Hypothesis tests for typing latency and accuracy."
)

parser.add_argument(
    "--file",
    default="data.json",
    help="JSON file containing experiments"
)

parser.add_argument(
    "--max-progress",
    type=int,
    default=300,
    help="Maximum correct character position"
)

parser.add_argument(
    "--lags",
    type=int,
    default=10,
    help="HAC autocorrelation lag count"
)

args = parser.parse_args()

if args.max_progress < 2:
    parser.error("--max-progress must be at least 2.")

if args.lags < 0:
    parser.error("--lags must be nonnegative.")


# --------------------------------------------------
# 2. Load experiments
# --------------------------------------------------

file_path = Path(args.file)

if not file_path.exists():
    parser.error(f"File not found: {file_path}")

with open(file_path, encoding="utf-8") as f:
    data = json.load(f)

trials = data["trials"]

if not trials:
    parser.error("No experiments found.")


# --------------------------------------------------
# 3. Interactive selection
# --------------------------------------------------

def display_experiments():

    print("\n" + "=" * 85)
    print(f" AVAILABLE EXPERIMENTS: {len(trials)}")
    print("=" * 85)

    for i, trial in enumerate(trials, start=1):
        print(
            f"{i:3}. "
            f"{trial.get('participant', 'Unknown')} | "
            f"{trial.get('layout', 'Unknown')} | "
            f"Part {trial.get('part', '?')} | "
            f"{trial.get('title', 'Untitled')}"
        )

    print("=" * 85)


def ask_experiment(message, selected, optional=False):

    while True:
        try:
            answer = input(message).strip()
        except (KeyboardInterrupt, EOFError):
            raise SystemExit("\nSelection cancelled.")

        if answer == "":
            if optional:
                return None
            print("This condition is required.")
            continue

        if answer.isdigit():
            index = int(answer) - 1

            if 0 <= index < len(trials):
                if index not in selected:
                    return index

                print("Experiment already selected.")
                continue

        print("Invalid experiment number.")


def select_experiments():

    display_experiments()

    print("\nSelect experiments in this order:")
    print("1. Tablet, standard (required)")
    print("2. Tablet, personalized (required)")
    print("3. Computer, standard (optional)")

    selected = []

    tablet_standard = ask_experiment(
        "\nExperiment 1 - Tablet standard: ",
        selected
    )
    selected.append(tablet_standard)

    tablet_personalized = ask_experiment(
        "\nExperiment 2 - Tablet personalized: ",
        selected
    )
    selected.append(tablet_personalized)

    computer = ask_experiment(
        "\nExperiment 3 - Computer standard "
        "(Enter to skip): ",
        selected,
        optional=True
    )

    result = {
        "tablet_standard": trials[tablet_standard],
        "tablet_personalized": trials[tablet_personalized]
    }

    if computer is not None:
        result["computer"] = trials[computer]

    return result


# --------------------------------------------------
# 4. Text normalization
# --------------------------------------------------

def normalize_text(text):

    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("\u00a0", " ")
    text = text.replace("\u202f", " ")
    text = text.replace("…", "...")

    return text


def correct_prefix(value, target):

    value = normalize_text(value)
    target = normalize_text(target)

    n = 0

    for a, b in zip(value, target):
        if a != b:
            break
        n += 1

    return n


# --------------------------------------------------
# 5. Extract progress latency
# --------------------------------------------------

def extract_latencies(trial, max_progress):

    target = trial.get("target", "")
    events = trial.get("events", [])

    timestamps = []
    max_reached = 0

    for event in events:

        if event.get("type") != "input":
            continue

        at_ms = event.get("atMs")
        value = event.get("value", "")

        if not isinstance(at_ms, (int, float)):
            continue

        if not np.isfinite(at_ms):
            continue

        if not isinstance(value, str):
            continue

        progress = correct_prefix(value, target)
        progress = min(progress, max_progress)

        if progress > max_reached:

            for position in range(
                max_reached + 1,
                progress + 1
            ):
                timestamps.append(float(at_ms))

            max_reached = progress

    timestamps = np.array(timestamps, dtype=float)

    if len(timestamps) < 3:
        return np.array([])

    return np.diff(timestamps)


# --------------------------------------------------
# 6. Typing accuracy
# --------------------------------------------------

def calculate_accuracy(trial, max_progress):

    target = normalize_text(trial.get("target", ""))
    events = trial.get("events", [])

    previous_value = ""

    correct = 0
    incorrect = 0

    for event in events:

        if event.get("type") != "input":
            continue

        value = event.get("value")

        if not isinstance(value, str):
            continue

        value = normalize_text(value)

        if correct_prefix(previous_value, target) >= max_progress:
            break

        common = 0

        for a, b in zip(previous_value, value):
            if a != b:
                break
            common += 1

        added = value[common:]

        for offset, char in enumerate(added):

            position = common + offset

            if position >= max_progress:
                continue

            if position < len(target) and char == target[position]:
                correct += 1
            else:
                incorrect += 1

        previous_value = value

    total = correct + incorrect

    if total == 0:
        return float("nan")

    return 100 * correct / total


# --------------------------------------------------
# 7. Estimate trial means with HAC uncertainty
# --------------------------------------------------

def estimate_mean_hac(latencies, lags):

    n = len(latencies)

    X = np.ones((n, 1))

    model = sm.OLS(latencies, X)

    result = model.fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": min(lags, n - 1),
            "use_correction": True
        }
    )

    mean = float(result.params[0])
    se = float(result.bse[0])

    return mean, se


# --------------------------------------------------
# 8. Select and analyze experiments
# --------------------------------------------------

selected_trials = select_experiments()

# Scientific ordering, independent of selection order.
condition_order = [
    "computer",
    "tablet_standard",
    "tablet_personalized"
]

condition_names = {
    "computer": "Computer, standard",
    "tablet_standard": "Tablet, standard",
    "tablet_personalized": "Tablet, personalized"
}

results = {}

print("\n" + "=" * 65)
print(" DESCRIPTIVE STATISTICS")
print("=" * 65)

for key in condition_order:

    if key not in selected_trials:
        continue

    trial = selected_trials[key]

    latencies = extract_latencies(
        trial,
        args.max_progress
    )

    if len(latencies) < 3:
        parser.error(
            f"Condition {condition_names[key]} "
            "has insufficient valid progress."
        )

    mean, se = estimate_mean_hac(
        latencies,
        args.lags
    )

    accuracy = calculate_accuracy(
        trial,
        args.max_progress
    )

    results[key] = {
        "condition": condition_names[key],
        "n": len(latencies),
        "mean": mean,
        "accuracy": accuracy,
        "median": float(np.median(latencies)),
        "std": float(np.std(latencies, ddof=1)),
        "se": se
    }

    print(f"\nCondition: {condition_names[key]}")
    print(f"Participant: {trial.get('participant')}")
    print(f"Layout: {trial.get('layout')}")
    print(f"Title: {trial.get('title')}")
    print(f"Intervals (N): {len(latencies)}")
    print(f"Mean latency: {mean:.2f} ms")
    print(f"Typing accuracy: {accuracy:.2f}%")
    print(f"Median latency: {np.median(latencies):.2f} ms")
    print(
        f"Standard deviation: "
        f"{np.std(latencies, ddof=1):.2f} ms"
    )
    print(f"HAC standard error of mean: {se:.2f} ms")


# --------------------------------------------------
# 9. Regression design
# --------------------------------------------------

has_computer = "computer" in results

if has_computer:

    # Global model:
    # L = beta0 + beta1 * T + beta2 * P + error
    #
    # Computer standard:       T=0, P=0
    # Tablet standard:         T=1, P=0
    # Tablet personalized:     T=1, P=1

    model_type = "Global regression"

    regression_order = [
        "computer",
        "tablet_standard",
        "tablet_personalized"
    ]

    X = np.array([
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1]
    ], dtype=float)

    names = [
        "Intercept (computer)",
        "Tablet effect",
        "Personalization effect"
    ]

else:

    # Tablet-only model:
    # L = alpha0 + alpha1 * P + error
    #
    # Tablet standard:         P=0
    # Tablet personalized:     P=1

    model_type = "Tablet-only regression"

    regression_order = [
        "tablet_standard",
        "tablet_personalized"
    ]

    X = np.array([
        [1, 0],
        [1, 1]
    ], dtype=float)

    names = [
        "Intercept (tablet standard)",
        "Personalization effect"
    ]

# --------------------------------------------------
# 10. Regression coefficients and covariance
# --------------------------------------------------

means = np.array([
    results[key]["mean"]
    for key in regression_order
])

standard_errors = np.array([
    results[key]["se"]
    for key in regression_order
])

# Exactly identified model: coefficient estimates
# reproduce the condition means and contrasts.

beta = np.linalg.solve(X, means)

# Covariance of the trial-specific mean estimates.
# Assumes independence between experimental trials.

mean_cov = np.diag(standard_errors ** 2)

X_inverse = np.linalg.inv(X)

beta_cov = X_inverse @ mean_cov @ X_inverse.T

beta_se = np.sqrt(
    np.maximum(np.diag(beta_cov), 0)
)


# --------------------------------------------------
# 11. Hypothesis tests
# --------------------------------------------------

print("\n" + "=" * 85)
print(" TYPING LATENCY REGRESSION RESULTS")
print("=" * 85)
print(f"Model: {model_type}")

print(
    f"{'Variable':32s}"
    f"{'Estimate':>12s}"
    f"{'SE':>12s}"
    f"{'p-value':>12s}"
    f"{'95% CI':>22s}"
)

print("-" * 90)

regression_results = []

for name, estimate, se in zip(names, beta, beta_se):

    if se > 0:
        z = estimate / se
        p = 2 * norm.sf(abs(z))
    else:
        p = np.nan

    ci_low = estimate - 1.96 * se
    ci_high = estimate + 1.96 * se

    regression_results.append({
        "name": name,
        "estimate": estimate,
        "se": se,
        "p": p,
        "ci_low": ci_low,
        "ci_high": ci_high
    })

    print(
        f"{name:32s}"
        f"{estimate:12.2f}"
        f"{se:12.2f}"
        f"{p:12.4f}"
        f"  [{ci_low:.2f}, {ci_high:.2f}]"
    )


# --------------------------------------------------
# 12. Interpretation
# --------------------------------------------------

print("\n" + "=" * 65)
print(" HYPOTHESIS TESTS")
print("=" * 65)

for result in regression_results[1:]:

    name = result["name"]
    estimate = result["estimate"]
    se = result["se"]
    p = result["p"]

    print(f"\n{name}")
    print("H0: coefficient = 0")
    print("H1: coefficient != 0")
    print(f"Estimated difference: {estimate:+.2f} ms")

    if se <= 0 or np.isnan(p):
        print("Uncertainty unavailable.")
        continue

    print(f"p-value: {p:.4f}")

    if estimate < 0:
        print("Direction: lower latency (faster progress)")
    elif estimate > 0:
        print("Direction: higher latency (slower progress)")
    else:
        print("Direction: no observed difference")

    if p < 0.05:
        print("Result: statistically significant at 5%")
    else:
        print("Result: not statistically significant at 5%")

if not has_computer:
    print(
        "\nTablet effect: not estimated "
        "(computer baseline unavailable)."
    )


# --------------------------------------------------
# 13. LaTeX table generation
# --------------------------------------------------

def latex_escape(text):
    return str(text).replace("_", r"\_")


def format_pvalue(p):

    if np.isnan(p):
        return "NA"

    if p < 0.001:
        return r"$<0.001$"

    return f"{p:.3f}"


print("\n" + "=" * 65)
print(" LATEX TABLE")
print("=" * 65)

participant = selected_trials["tablet_standard"].get(
    "participant", "Unknown"
)

participant = latex_escape(participant)

print(r"\begin{table}[htbp]")
print(r"\centering")

print(
    r"\caption{Typing latency regression analysis "
    f"for participant {participant}"
    r"}"
)

print(r"\small")
print(r"\begin{tabular}{lrrrr}")
print(r"\hline")

print(
    r"\multicolumn{5}{l}{"
    r"\textbf{Descriptive statistics}} \\"
)

print(r"\hline")

print(
    r"Condition & $N$ & Mean latency (ms) "
    r"& Accuracy (\%) & \\"
)

print(r"\hline")

for key in condition_order:

    if key not in results:
        continue

    result = results[key]

    print(
        f"{result['condition']} & "
        f"{result['n']} & "
        f"{result['mean']:.2f} & "
        f"{result['accuracy']:.2f} & "
        + r"\\"
    )

print(r"\hline")

print(
    r"\multicolumn{5}{l}{"
    r"\textbf{Typing latency regression results}} \\"
)

print(r"\hline")

print(
    r"Coefficient & Estimate (ms) & SE (ms) "
    r"& $p$-value & 95\% CI (ms) \\"
)

print(r"\hline")

for result in regression_results:

    p_text = format_pvalue(result["p"])

    print(
        f"{result['name']} & "
        f"{result['estimate']:+.2f} & "
        f"{result['se']:.2f} & "
        f"{p_text} & "
        f"[{result['ci_low']:.2f}, "
        f"{result['ci_high']:.2f}] "
        + r"\\"
    )

print(r"\hline")
print(r"\end{tabular}")
print(r"\end{table}")


# --------------------------------------------------
# 14. Methodological notes
# --------------------------------------------------

print("\n" + "=" * 65)
print(" METHODOLOGICAL NOTES")
print("=" * 65)

print(
    "Outcome: milliseconds between successive advances "
    "in correct text progress."
)

print(
    "Errors and corrections contribute to elapsed time."
)

print(
    "Accuracy: percentage of correctly entered characters "
    "among inserted characters, including corrected errors."
)

print(
    "Accuracy is descriptive and is not included "
    "as a regression outcome."
)

print(
    "Uncertainty: HAC standard errors within each trial."
)

print(
    "Between-trial independence is assumed for contrasts."
)

print(
    "Tests are exploratory: repeated keystrokes are not "
    "independent participants."
)

print(
    "Conditions are assigned by selection order, "
    "not inferred from layout names."
)

print(
    "The model does not control for learning, fatigue, "
    "text differences, or participant effects."
)

if not has_computer:
    print(
        "Only personalization is estimated because "
        "the physical keyboard baseline is unavailable."
    )
else:
    print(
        "The global regression estimates both the "
        "tablet effect and the personalization effect."
    )
