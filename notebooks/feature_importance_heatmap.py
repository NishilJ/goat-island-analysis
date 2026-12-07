"""Permutation-importance heatmap for the unchanged saved land-cover model."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(project_root, repeats=10):
    root = Path(project_root).resolve()
    out = root / "goat_island_outputs/ml_land_cover"
    frozen = out / "chesapeake_test/frozen_model.joblib"
    current = out / "selected_model.joblib"
    model_sha = sha(frozen)
    if sha(current) != model_sha:
        raise ValueError("Current model differs from the Chesapeake frozen model; review before comparing tests.")
    bundle = joblib.load(frozen)
    model = bundle["model"]
    # Limit prediction threads in memory; no parameters or files are refitted/saved.
    model.set_params(n_jobs=2)
    columns = bundle["features"]
    labels = sorted(bundle["classes"])
    original_path = out / "training_and_holdout_samples.csv"
    external_path = out / "chesapeake_test/samples_with_predictors.csv"
    original = pd.read_csv(original_path)
    holdout = original.loc[original.split == "test"]
    external = pd.read_csv(external_path)
    external = external.loc[np.isfinite(external[columns].to_numpy(float)).all(axis=1)]
    frames = {"nlcd_holdout": holdout, "chesapeake_all": external,
              **{site: external.loc[external.site == site] for site in ["pg_south", "pg_north", "blackwater"]}}
    settings = {"model_sha256": model_sha, "nlcd_samples_sha256": sha(original_path),
                "chesapeake_samples_sha256": sha(external_path), "features": columns,
                "labels": labels, "repeats": repeats, "seed": 6379, "scoring": "macro F1 over all eight classes",
                "sklearn_version": sklearn.__version__}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    cache = out / "permutation_importance"
    cache.mkdir(exist_ok=True)
    def scorer(estimator, X, y):
        return f1_score(y, estimator.predict(X), labels=labels, average="macro", zero_division=0)
    summaries, raw_rows, baselines = [], [], {}
    for name, frame in frames.items():
        X, y = frame[columns], frame.label
        baseline = f1_score(y, model.predict(X), labels=labels, average="macro", zero_division=0)
        baselines[name] = {"samples": len(frame), "macro_f1": baseline}
        if set(y) != set(labels):
            raise ValueError(f"Missing reference classes in {name}")
        saved = cache / f"{name}.json"
        record = json.loads(saved.read_text()) if saved.exists() else {}
        if record.get("signature") != signature:
            print(f"Computing {name}: {len(frame):,} samples, {repeats} shuffles/predictor", flush=True)
            result = permutation_importance(model, X, y, scoring=scorer, n_repeats=repeats,
                                            random_state=6379, n_jobs=1)
            record = {"signature": signature, "importance": result.importances.tolist()}
            saved.write_text(json.dumps(record, indent=2), encoding="utf-8")
        values = np.asarray(record["importance"])
        if values.shape != (len(columns), repeats) or not np.isfinite(values).all():
            raise ValueError("Invalid cached permutation results")
        for feature, draws in zip(columns, values):
            summaries.append({"dataset": name, "feature": feature, "mean_f1_drop": draws.mean(),
                              "std_f1_drop": draws.std(), "baseline_macro_f1": baseline,
                              "samples": len(frame), "repeats": repeats})
            raw_rows.extend({"dataset": name, "feature": feature, "repeat": i + 1,
                             "f1_drop": float(value), "shuffled_macro_f1": float(baseline - value)}
                            for i, value in enumerate(draws))
        print(f"Finished {name}; baseline F1 {baseline:.3f}", flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "permutation_feature_importance.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(cache / "shuffle_scores.csv", index=False)
    means = summary.pivot(index="feature", columns="dataset", values="mean_f1_drop")
    # Same predictor order and color scale in every column.
    order = means.nlcd_holdout.sort_values(ascending=False).index
    matrix = means.loc[order, list(frames)] * 100
    matrix.to_csv(out / "feature_importance_heatmap_values.csv")
    plot(matrix, baselines, out)
    if sha(current) != model_sha or sha(frozen) != model_sha:
        raise RuntimeError("Saved model unexpectedly changed")
    receipt = {**settings, "signature": signature, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "baselines": baselines, "model_unchanged": True,
               "units_in_heatmap": "100 * (baseline macro F1 - shuffled macro F1); F1 points",
               "method": "Unconditional single-variable permutation; same saved full model for every column; no fitting.",
               "limitations": ["Repeated-shuffle standard deviations are not spatial confidence intervals.",
                               "Correlated predictors can substitute for one another.",
                               "Low importance in a poorly performing model does not imply a variable is intrinsically uninformative.",
                               "Chesapeake combined and individual-site columns reuse samples and are not independent tests.",
                               "No new untouched accuracy estimate is established by this diagnostic."]}
    (cache / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return out / "feature_importance_heatmap.png"


def plot(matrix, baselines, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    names = {"red": "NAIP red", "green": "NAIP green", "blue": "NAIP blue", "nir": "NAIP near-infrared",
             "naip_ndvi": "NAIP NDVI", "N_contrast": "NAIP texture: contrast", "N_ent": "NAIP texture: entropy",
             "N_idm": "NAIP texture: homogeneity", "relative_elevation": "Relative elevation", "slope": "Slope"}
    for season in ["winter", "summer"]:
        for band, title in {"evi": "EVI", "ndmi": "NDMI", "swir1": "SWIR 1", "swir2": "SWIR 2"}.items():
            names[f"{season}_{band}"] = f"{season.title()} {title}"
    titles = {"nlcd_holdout": "NLCD holdout", "chesapeake_all": "Chesapeake: all",
              "pg_south": "PG south", "pg_north": "PG north", "blackwater": "Blackwater"}
    limit = max(float(np.abs(matrix.to_numpy()).max()), .1)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(12, 10))
        image = ax.imshow(matrix, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
        ax.set_yticks(range(len(matrix)), [names.get(f, f.replace("_", " ").title()) for f in matrix.index])
        ax.set_xticks(range(len(matrix.columns)), [f"{titles[c]}\nF1 {baselines[c]['macro_f1']:.3f}\nn={baselines[c]['samples']:,}" for c in matrix.columns])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=10)
        ax.set_xticks(np.arange(-.5, len(matrix.columns), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(matrix), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):
                value = matrix.iloc[i, j]
                text = f"{value:+.1f}" if abs(value) >= .05 else "0.0"
                ax.text(j, i, text, ha="center", va="center", fontsize=10,
                        color="white" if abs(value) > limit * .55 else "#252525")
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.suptitle("Feature importance across evaluation sets", x=.04, ha="left", fontsize=19, y=.965)
        fig.text(.04, .925, "Same frozen model · mean macro F1 drop after shuffling one predictor · 10 repeats", fontsize=11, color="#555555")
        colorbar = fig.colorbar(image, ax=ax, fraction=.035, pad=.035)
        colorbar.set_label("Macro F1 drop (points; 1 point = 0.01 F1)", labelpad=10)
        fig.text(.04, .055, "Blue: shuffling lowers F1. Red: shuffling improves F1. Near white: little change.\n"
                 "Related predictors can share information. Importance describes this model on each sample set.\n"
                 "PG = Prince George's County; Chesapeake site columns are subsets of the combined column.",
                 color="#555555", fontsize=9, linespacing=1.5)
        fig.subplots_adjust(left=.29, right=.93, top=.785, bottom=.135)
        fig.savefig(out / "feature_importance_heatmap.png", dpi=200, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    print(run(Path(r"C:/Users/Nishil/Documents/GitHub/goat-island-analysis")), flush=True)
