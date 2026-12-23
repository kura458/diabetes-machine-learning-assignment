from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
OUTPUT = ROOT / "figures" / "generated"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Plot the cross-validation mean with one-standard-deviation error bars.
cv = pd.read_csv(RESULTS / "cross_validation_results.csv")
for task in ("regression", "classification"):
    subset = cv[cv["task"] == task].copy()
    if subset.empty:
        continue
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(subset["metric"], subset["mean"], yerr=subset["std"], capsize=4)
    ax.set_title(f"{task.title()} five-fold cross-validation")
    ax.set_ylabel("Mean score (error bars: standard deviation)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{task}_cross_validation.png", dpi=160)
    plt.close(fig)

# Show the top ten predictors for each fitted model.
for task in ("regression", "classification"):
    source = RESULTS / f"{task}_feature_importance.csv"
    if not source.exists():
        continue
    data = pd.read_csv(source).nlargest(10, "importance").sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(data["feature"], data["importance"])
    ax.set_title(f"Top ten {task} feature importances")
    ax.set_xlabel("Model-reported importance")
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{task}_top_features.png", dpi=160)
    plt.close(fig)

print(f"Generated plots in {OUTPUT}")
