"""SHAP attribution of the five radio KPIs across scenarios and class granularities.

The explainer describes a fitted model, so every number is conditioned on the
configuration that produced it: scenario, class count, model and seed.
"""

import argparse
import gc
import importlib.metadata
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from Scripts.data_loader import (
    CLASSES_BY_CONFIG,
    FEATURE_COLUMNS,
    get_dataset_map,
    load_and_preprocess_dataset,
)
from Scripts.models_optuna import MODEL_OPTIMIZERS, build_final_model
from Scripts.treatment_data import generate_all_resolution_datasets

DEFAULT_MODEL = "RandomForest"
DEFAULT_SCENARIOS = ("Amazon Static", "Amazon Driving", "Netflix Static", "Netflix Driving")
DEFAULT_SEEDS = (42, 100, 2024, 7, 13)
DEFAULT_MASTER_SEED = 42
DEFAULT_BOOTSTRAP = 1000
BOOTSTRAP_CHUNK = 200
DEFAULT_CLASSES = (2, 4, 6)
PERMUTATION_REPEATS = 3
STABILITY_REQUIRED_SCENARIOS = 3
STABILITY_SEED_FRACTION = 0.8
SAMPLE_SCOPES = ("all", "predicted", "true")
PER_CLASS_SCOPE = "true"
MIN_CLASS_SAMPLES = 30
KPI_FAMILIES = {
    "RSRP": "power",
    "RSSI": "power",
    "RSRQ": "quality",
    "SNR": "quality",
    "CQI": "quality",
}
FAMILIES = ("power", "quality")
OUTPUT_DIR = Path("Results") / "shap"
CACHE_DIR_NAME = "_runs"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {number}")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {number}")
    return number


def resolve_seeds(args: argparse.Namespace) -> tuple[list[int], str]:
    """Explicit seeds win over the generated sequence; the fixed list is the fallback.

    The generated sequence is written to `run_config.json`, so the run stays reproducible.
    """
    if args.seeds is not None and args.n_seeds is not None:
        raise SystemExit("--seeds and --n-seeds are mutually exclusive")
    if args.seeds is not None:
        return list(args.seeds), "explicit"
    if args.n_seeds is not None:
        rng = np.random.default_rng(args.master_seed)
        seeds = [int(value) for value in rng.integers(0, 2**31 - 1, size=args.n_seeds)]
        if len(set(seeds)) != len(seeds):
            # Duplicated seeds would silently repeat a run instead of adding a new one.
            raise SystemExit("generated seeds repeated; change --master-seed")
        return seeds, "generated"
    return list(DEFAULT_SEEDS), "default"


def spearman_value(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, NaN when either side is constant."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    value = spearmanr(x, y).correlation
    return float(value) if np.isfinite(value) else float("nan")


def rank_descending(values: np.ndarray) -> np.ndarray:
    return pd.Series(-np.asarray(values, dtype=float)).rank(method="min").astype(int).to_numpy()


def scope_mask(scope: str, label: str, predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Row mask for `all`, `predicted` (the model assigns the class) and `true` (the label is the class)."""
    if scope == "all":
        return np.ones(predicted.shape, dtype=bool)
    if scope == "predicted":
        return predicted == label
    return truth == label


def family_totals(by_feature: dict[str, float]) -> dict[str, float]:
    """Sum the contributions of the KPIs that measure the same physical quantity."""
    return {
        family: sum(by_feature[feature] for feature in FEATURE_COLUMNS if KPI_FAMILIES[feature] == family)
        for family in FAMILIES
    }


def ensure_datasets(num_classes: int) -> None:
    paths = get_dataset_map(num_classes=num_classes, use_smote=False)
    if any(not path.exists() for path in paths.values()):
        generate_all_resolution_datasets(target_classes=(num_classes,))


def write_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)


def run_cache_path(output_dir: Path, mode: str, scenario: str, num_classes: int, seed: int) -> Path:
    scenario_slug = scenario.lower().replace(" ", "_")
    return output_dir / CACHE_DIR_NAME / mode / f"classes_{num_classes}" / scenario_slug / f"seed_{seed}.json"


def run_fingerprint(args: argparse.Namespace, num_classes: int, seed: int, params: dict) -> dict:
    """Everything that changes the numbers of a run; an entry with another value is stale."""
    return {
        "model": args.model,
        "num_classes": num_classes,
        "seed": seed,
        "n_shap": args.n_shap,
        "n_bootstrap": args.n_bootstrap,
        "perturbation": args.perturbation,
        "background_size": args.background_size,
        "permutation": args.permutation,
        "use_smote": args.use_smote,
        "hyperparameters": params,
    }


def load_cached_run(path: Path, fingerprint: dict) -> dict | None:
    """Cached run, when the file exists and was produced by the same configuration."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    run = payload["run"]
    run["mean_abs"] = np.asarray(run["mean_abs"], dtype=float)
    run["dominance"] = np.asarray(run["dominance"], dtype=float)
    return run


def save_cached_run(path: Path, fingerprint: dict, run: dict) -> None:
    """Atomic write, so an interrupted run leaves no half file behind."""
    payload = {
        "fingerprint": fingerprint,
        "run": {
            **{key: value for key, value in run.items() if key not in ("mean_abs", "dominance")},
            "mean_abs": [float(value) for value in run["mean_abs"]],
            "dominance": [float(value) for value in run["dominance"]],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, default=str), encoding="utf-8")
    temporary.replace(path)


def multiclass_aggregation(values: np.ndarray) -> np.ndarray:
    """Mean of the absolute contribution over classes, per sample.

    Averaging the absolute value avoids cancelling classes that compete, and gives the
    global importance and the dominance rate.
    """
    return np.abs(values).mean(axis=2)


def bootstrap_attribution(per_sample: np.ndarray, seed: int, n_bootstrap: int) -> list[dict]:
    """Interval and lead margin over resamples of the explained rows.

    It measures how much the ranking depends on those rows, not on the seed, which is
    the job of the seed agreement.
    """
    if n_bootstrap <= 0:
        return []
    rng = np.random.default_rng(seed)
    n_rows = per_sample.shape[0]
    shares = np.empty((n_bootstrap, len(FEATURE_COLUMNS)))
    top = np.empty(n_bootstrap, dtype=int)
    chunk = min(BOOTSTRAP_CHUNK, n_bootstrap)
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        indices = rng.integers(0, n_rows, size=(size, n_rows))
        means = per_sample[indices].mean(axis=1)
        block = means / means.sum(axis=1, keepdims=True)
        shares[start:start + size] = block
        top[start:start + size] = block.argmax(axis=1)

    low, high = np.quantile(shares, [0.025, 0.975], axis=0)
    rows = []
    for position, feature in enumerate(FEATURE_COLUMNS):
        competitor = np.delete(shares, position, axis=1).max(axis=1)
        gap = shares[:, position] - competitor
        rows.append({
            "feature": feature,
            "share_mean": float(shares[:, position].mean()),
            "share_ci_low": float(low[position]),
            "share_ci_high": float(high[position]),
            "top1_rate": float((top == position).mean()),
            "gap_mean": float(gap.mean()),
            "gap_ci_low": float(np.quantile(gap, 0.025)),
            "gap_ci_high": float(np.quantile(gap, 0.975)),
        })
    return rows


def explain_run(
    scenario: str,
    num_classes: int,
    model_name: str,
    params: dict,
    seed: int,
    args: argparse.Namespace,
) -> dict:
    """Fit one model and return the attribution tables for one run."""
    X_train, X_test, y_train, y_test = load_and_preprocess_dataset(
        dataset_key=scenario,
        num_classes=num_classes,
        use_smote=args.use_smote,
        random_state=seed,
    )
    pipeline = build_final_model(model_name, params, random_state=seed).fit(X_train, y_train)
    imputer = pipeline.named_steps["imputer"]
    classifier = pipeline.named_steps["classifier"]
    estimator = getattr(classifier, "model", classifier)
    explained_classes = [str(label) for label in classifier.classes_]

    sample = X_test.sample(n=min(args.n_shap, len(X_test)), random_state=seed)
    sample_frame = pd.DataFrame(imputer.transform(sample), columns=FEATURE_COLUMNS)
    sample_labels = y_test.loc[sample.index]

    background = None
    if args.perturbation == "interventional":
        train_sample = X_train.sample(n=min(args.background_size, len(X_train)), random_state=seed)
        background = pd.DataFrame(imputer.transform(train_sample), columns=FEATURE_COLUMNS)

    explainer = shap.TreeExplainer(estimator, data=background, feature_perturbation=args.perturbation)
    values = np.asarray(explainer.shap_values(sample_frame, check_additivity=False), dtype=float)
    if values.ndim == 2:
        # Boosting models expose a single margin for the binary case; the two classes
        # are symmetric, so the second class holds the margin and the first its negation.
        if len(explained_classes) != 2:
            raise RuntimeError(f"Single-output SHAP with {len(explained_classes)} classes")
        values = np.stack([-values, values], axis=2)
    if values.shape[2] != len(explained_classes):
        raise RuntimeError(
            f"SHAP output classes ({values.shape[2]}) do not match model classes ({len(explained_classes)})"
        )

    per_sample = multiclass_aggregation(values)
    mean_abs = per_sample.mean(axis=0)
    share = mean_abs / mean_abs.sum() if mean_abs.sum() > 0 else mean_abs
    rank = rank_descending(mean_abs)
    dominance = np.bincount(per_sample.argmax(axis=1), minlength=len(FEATURE_COLUMNS)) / len(sample)

    bootstrap_rows = []
    for row in bootstrap_attribution(per_sample, seed, args.n_bootstrap):
        bootstrap_rows.append({
            "scenario": scenario,
            "num_classes": num_classes,
            "model": model_name,
            "seed": seed,
            "bootstrap_reps": args.n_bootstrap,
            **row,
        })

    # Direction and saturation are read on one declared class, the most frequent
    # prediction in the sample, so a sign keeps the same meaning across rows.
    predicted = np.asarray([str(label) for label in pipeline.predict(sample_frame)])
    truth = sample_labels.astype(str).to_numpy()
    reference_class = pd.Series(predicted).mode().iloc[0]
    reference_column = explained_classes.index(reference_class)
    signed = values[:, :, reference_column]

    importance_rows = []
    for position, feature in enumerate(FEATURE_COLUMNS):
        importance_rows.append({
            "scenario": scenario,
            "num_classes": num_classes,
            "model": model_name,
            "seed": seed,
            "feature": feature,
            "family": KPI_FAMILIES[feature],
            "mean_abs_shap": float(mean_abs[position]),
            "share": float(share[position]),
            "rank": int(rank[position]),
            "dominance_rate": float(dominance[position]),
            "direction_rho": spearman_value(sample_frame[feature].to_numpy(), signed[:, position]),
            "reference_class": reference_class,
        })

    class_rows = []
    for label in CLASSES_BY_CONFIG[num_classes]:
        column = explained_classes.index(label)
        magnitudes = np.abs(values[:, :, column])
        for scope in SAMPLE_SCOPES:
            rows_in_scope = scope_mask(scope, label, predicted, truth)
            if not rows_in_scope.any():
                continue
            restricted = magnitudes[rows_in_scope].mean(axis=0)
            class_rank = rank_descending(restricted)
            class_share = restricted / restricted.sum()
            for position, feature in enumerate(FEATURE_COLUMNS):
                class_rows.append({
                    "scenario": scenario,
                    "num_classes": num_classes,
                    "model": model_name,
                    "seed": seed,
                    "resolution_class": label,
                    "sample_scope": scope,
                    "n_samples": int(rows_in_scope.sum()),
                    "feature": feature,
                    "family": KPI_FAMILIES[feature],
                    "mean_abs_shap": float(restricted[position]),
                    "share": float(class_share[position]),
                    "rank": int(class_rank[position]),
                })

    top_position = int(np.argmax(mean_abs))
    top_feature = FEATURE_COLUMNS[top_position]
    bins = pd.qcut(sample_frame[top_feature], q=10, duplicates="drop")
    dependence = (
        pd.DataFrame({
            "bin": bins,
            "feature_value": sample_frame[top_feature].to_numpy(),
            "contribution": signed[:, top_position],
        })
        .groupby("bin", observed=True)
        .agg(bin_low=("feature_value", "min"), bin_high=("feature_value", "max"),
             mean_contribution=("contribution", "mean"), n=("feature_value", "size"))
        .reset_index(drop=True)
    )
    dependence_rows = [
        {
            "scenario": scenario,
            "num_classes": num_classes,
            "model": model_name,
            "seed": seed,
            "feature": top_feature,
            "reference_class": reference_class,
            "bin": position + 1,
            "bin_low": float(row.bin_low),
            "bin_high": float(row.bin_high),
            "mean_contribution": float(row.mean_contribution),
            "n": int(row.n),
        }
        for position, row in enumerate(dependence.itertuples())
    ]

    permutation_rows = []
    if args.permutation:
        result = permutation_importance(
            pipeline,
            sample_frame,
            sample_labels,
            scoring="f1_macro",
            n_repeats=PERMUTATION_REPEATS,
            random_state=seed,
            n_jobs=1,
        )
        permutation_rank = rank_descending(result.importances_mean)
        permutation_rows = [
            {
                "scenario": scenario,
                "num_classes": num_classes,
                "model": model_name,
                "seed": seed,
                "feature": feature,
                "family": KPI_FAMILIES[feature],
                "permutation_importance": float(result.importances_mean[position]),
                "rank": int(permutation_rank[position]),
            }
            for position, feature in enumerate(FEATURE_COLUMNS)
        ]

    top_share = float(share[top_position])
    top_dominance = float(dominance[top_position])
    del pipeline, estimator, explainer, values, per_sample, sample_frame
    gc.collect()

    return {
        "seed": seed,
        "importance": importance_rows,
        "per_class": class_rows,
        "dependence": dependence_rows,
        "permutation": permutation_rows,
        "bootstrap": bootstrap_rows,
        "top_feature": top_feature,
        "top_share": top_share,
        "top_dominance": top_dominance,
        "mean_abs": mean_abs,
        "dominance": dominance,
        "n_shap": len(sample),
    }


def stability_row(scenario: str, num_classes: int, model_name: str, runs: list[dict],
                  args: argparse.Namespace) -> dict:
    """Concordance of the ranking across seeds and against permutation importance."""
    top_features = [run["top_feature"] for run in runs]
    consensus = pd.Series(top_features).mode().iloc[0]
    seed_agreement = top_features.count(consensus) / len(top_features)
    consensus_position = FEATURE_COLUMNS.index(consensus)
    consensus_shares = np.array([
        run["mean_abs"][consensus_position] / run["mean_abs"].sum() for run in runs
    ])
    consensus_dominance = np.array([run["dominance"][consensus_position] for run in runs])

    pairs = [
        spearman_value(runs[a]["mean_abs"], runs[b]["mean_abs"])
        for a in range(len(runs))
        for b in range(a + 1, len(runs))
    ]
    pairs = [value for value in pairs if np.isfinite(value)]

    family_top = []
    family_shares = []
    permutation_rho = []
    permutation_top1 = []
    permutation_family_top = []
    for run in runs:
        family_share = family_totals(dict(zip(FEATURE_COLUMNS, run["mean_abs"])))
        total = sum(family_share.values())
        family_share = {family: value / total for family, value in family_share.items()}
        family_shares.append(family_share)
        family_top.append(max(family_share, key=family_share.get))

        if not run["permutation"]:
            continue
        by_feature = {row["feature"]: row["permutation_importance"] for row in run["permutation"]}
        vector = np.array([by_feature[feature] for feature in FEATURE_COLUMNS])
        permutation_rho.append(spearman_value(run["mean_abs"], vector))
        permutation_top1.append(max(by_feature, key=by_feature.get) == run["top_feature"])
        permutation_family_totals = family_totals(by_feature)
        permutation_family_top.append(max(permutation_family_totals, key=permutation_family_totals.get))

    top_family = pd.Series(family_top).mode().iloc[0]
    permutation_family = pd.Series(permutation_family_top).mode().iloc[0] if permutation_family_top else ""
    bootstrap_top1 = []
    bootstrap_gap_low = []
    bootstrap_gap_high = []
    bootstrap_share_low = []
    bootstrap_share_high = []
    for run in runs:
        for row in run["bootstrap"]:
            if row["feature"] != consensus:
                continue
            bootstrap_top1.append(row["top1_rate"])
            bootstrap_gap_low.append(row["gap_ci_low"])
            bootstrap_gap_high.append(row["gap_ci_high"])
            bootstrap_share_low.append(row["share_ci_low"])
            bootstrap_share_high.append(row["share_ci_high"])
    return {
        "scenario": scenario,
        "num_classes": num_classes,
        "model": model_name,
        "n_seeds": len(runs),
        "top_feature": consensus,
        "top_feature_share": float(consensus_shares.mean()),
        "top_feature_share_sd": float(consensus_shares.std(ddof=1)) if len(runs) > 1 else float("nan"),
        "top_feature_share_min": float(consensus_shares.min()),
        "top_feature_share_max": float(consensus_shares.max()),
        "top_feature_dominance": float(consensus_dominance.mean()),
        "seed_agreement": float(seed_agreement),
        "seed_spearman_mean": float(np.mean(pairs)) if pairs else float("nan"),
        "seed_spearman_min": float(np.min(pairs)) if pairs else float("nan"),
        "top_family": top_family,
        "top_family_share": float(np.mean([share[top_family] for share in family_shares])),
        "family_seed_agreement": float(pd.Series(family_top).value_counts(normalize=True).iloc[0]),
        "permutation_top_family": permutation_family,
        "permutation_family_match": float(
            np.mean([family == top for family, top in zip(family_top, permutation_family_top)])
        ) if permutation_family_top else float("nan"),
        "permutation_spearman_mean": float(np.mean(permutation_rho)) if permutation_rho else float("nan"),
        "permutation_top1_match": float(np.mean(permutation_top1)) if permutation_top1 else float("nan"),
        "bootstrap_top1_rate": float(np.mean(bootstrap_top1)) if bootstrap_top1 else float("nan"),
        "bootstrap_top1_rate_min": float(np.min(bootstrap_top1)) if bootstrap_top1 else float("nan"),
        "bootstrap_share_ci_low": float(np.min(bootstrap_share_low)) if bootstrap_share_low else float("nan"),
        "bootstrap_share_ci_high": float(np.max(bootstrap_share_high)) if bootstrap_share_high else float("nan"),
        "bootstrap_gap_ci_low": float(np.min(bootstrap_gap_low)) if bootstrap_gap_low else float("nan"),
        "bootstrap_gap_ci_high": float(np.max(bootstrap_gap_high)) if bootstrap_gap_high else float("nan"),
        "n_bootstrap": int(runs[0]["bootstrap"][0]["bootstrap_reps"]) if runs[0]["bootstrap"] else 0,
        "n_shap": runs[0]["n_shap"],
        "perturbation": args.perturbation,
    }


def stability_criterion_table(importance: pd.DataFrame, num_classes: int, complete_grid: bool) -> pd.DataFrame:
    """Stability criterion: the same KPI leads in most seeds and in 3 of the 4 scenarios."""
    subset = importance[(importance["num_classes"] == num_classes) & (importance["rank"] == 1)]
    rows = []
    for feature in FEATURE_COLUMNS:
        majority_scenarios = 0
        best_seed_agreement = 0.0
        for _, group in subset.groupby("scenario"):
            total = group["seed"].nunique()
            count = int((group["feature"] == feature).sum())
            best_seed_agreement = max(best_seed_agreement, count / total)
            if count >= int(np.ceil(STABILITY_SEED_FRACTION * total)):
                majority_scenarios += 1
        rows.append({
            "kpi": feature,
            "scenarios_with_majority": majority_scenarios,
            "best_seed_agreement": best_seed_agreement,
        })
    table = pd.DataFrame(rows).sort_values(
        ["scenarios_with_majority", "best_seed_agreement"], ascending=False
    )
    table["meets_criterion"] = complete_grid & (table["scenarios_with_majority"] >= STABILITY_REQUIRED_SCENARIOS)
    return table.reset_index(drop=True)


def class_verdict_table(per_class: pd.DataFrame, num_classes: int) -> pd.DataFrame:
    """Top KPI per class and scenario, with the agreement across seeds.

    The reading declared in `PER_CLASS_SCOPE` sits next to the one conditioned on the
    prediction, so a mismatch shows how much the answer depends on that choice.
    """
    columns = [
        "scenario", "resolution_class", "n_samples", "top_kpi", "top_share", "top_gap_pp",
        "seed_agreement", "predicted_top_kpi", "scope_match", "meets_criterion",
    ]
    for_class = per_class[per_class["num_classes"] == num_classes]
    subset = for_class[for_class["sample_scope"] == PER_CLASS_SCOPE]
    if subset.empty:
        return pd.DataFrame(columns=columns)
    predicted = for_class[(for_class["sample_scope"] == "predicted") & (for_class["rank"] == 1)]
    predicted_top = predicted.groupby(["scenario", "resolution_class"])["feature"].agg(
        lambda values: values.mode().iloc[0]
    ).to_dict()

    rows = []
    for (scenario, label), group in subset.groupby(["scenario", "resolution_class"]):
        top_rows = group[group["rank"] == 1]
        consensus = top_rows["feature"].mode().iloc[0]
        agreement = float((top_rows["feature"] == consensus).sum() / group["seed"].nunique())
        consensus_rows = group[group["feature"] == consensus]
        by_seed = group.pivot_table(index="seed", columns="feature", values="share")
        others = by_seed.drop(columns=consensus, errors="ignore")
        # Margin of the reported KPI over its best competitor, not of whichever KPI led each
        # seed: a negative value means the ranking of the class loses in some seeds.
        gap = float((by_seed[consensus] - others.max(axis=1)).mean() * 100) if not others.empty else float("nan")
        predicted_choice = predicted_top.get((scenario, label))
        rows.append({
            "scenario": scenario,
            "resolution_class": label,
            "n_samples": int(round(consensus_rows["n_samples"].mean())),
            "top_kpi": consensus,
            "top_share": float(consensus_rows["share"].mean()),
            "top_gap_pp": gap,
            "seed_agreement": agreement,
            "predicted_top_kpi": predicted_choice or "",
            "scope_match": float("nan") if predicted_choice is None else predicted_choice == consensus,
            "meets_criterion": bool(
                agreement >= STABILITY_SEED_FRACTION
                and consensus_rows["n_samples"].min() >= MIN_CLASS_SAMPLES
            ),
        })

    table = pd.DataFrame(rows, columns=columns)
    table["resolution_class"] = pd.Categorical(table["resolution_class"], CLASSES_BY_CONFIG[num_classes], ordered=True)
    return table.sort_values(["scenario", "resolution_class"]).reset_index(drop=True)


def comparison_table(importance: pd.DataFrame, permutation: pd.DataFrame) -> pd.DataFrame:
    """SHAP and permutation side by side, per KPI and per family, in one table."""
    keys = ["scenario", "num_classes"]
    shap_mean = importance.groupby(keys + ["feature"], as_index=False)["mean_abs_shap"].mean()
    if permutation.empty:
        permutation_mean = pd.DataFrame(columns=keys + ["feature", "permutation_importance"])
    else:
        permutation_mean = permutation.groupby(keys + ["feature"], as_index=False)["permutation_importance"].mean()
    wide = shap_mean.merge(permutation_mean, on=keys + ["feature"], how="left")

    rows = []
    for (scenario, num_classes), group in wide.groupby(keys):
        shap_by_feature = dict(zip(group["feature"], group["mean_abs_shap"]))
        permutation_by_feature = dict(zip(group["feature"], group["permutation_importance"]))
        shap_total = sum(shap_by_feature.values())
        shap_family = family_totals(shap_by_feature)
        permutation_family = family_totals(permutation_by_feature)

        for level, items in (("feature", shap_by_feature), ("family", shap_family)):
            for kpi, shap_value in items.items():
                permutation_value = (
                    permutation_by_feature[kpi] if level == "feature" else permutation_family[kpi]
                )
                member_count = 1 if level == "feature" else sum(1 for f in FEATURE_COLUMNS if KPI_FAMILIES[f] == kpi)
                rows.append({
                    "scenario": scenario,
                    "num_classes": num_classes,
                    "level": level,
                    "kpi": kpi,
                    "n_kpis": member_count,
                    "shap_share": shap_value / shap_total if shap_total > 0 else 0.0,
                    "permutation_importance": permutation_value,
                })

    table = pd.DataFrame(rows)
    table["shap_rank"] = (
        table.groupby(keys + ["level"])["shap_share"].rank(ascending=False, method="min").astype(int)
    )
    if permutation.empty:
        table["permutation_rank"] = pd.array([pd.NA] * len(table), dtype="Int64")
    else:
        table["permutation_rank"] = (
            table.groupby(keys + ["level"])["permutation_importance"]
            .rank(ascending=False, method="min", na_option="bottom")
            .astype("Int64")
        )
    return table.sort_values(keys + ["level", "shap_rank"]).reset_index(drop=True)


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, (float, np.floating)):
            return "" if not np.isfinite(value) else f"{value:.3f}"
        return str(value)

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join(":---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, separator, *body])


def plot_share(importance: pd.DataFrame, num_classes: int, output_dir: Path, mode: str) -> None:
    """Grouped bars of the mean share per KPI and scenario, one class count per figure."""
    subset = importance[importance["num_classes"] == num_classes]
    averaged = subset.groupby(["scenario", "feature"], as_index=False)["share"].mean()
    figure = plt.figure(figsize=(9, 4.5))
    sns.barplot(data=averaged, x="feature", y="share", hue="scenario", palette="viridis")
    plt.title(f"Mean absolute SHAP share per KPI - {num_classes} classes ({mode})", fontsize=12)
    plt.xlabel("KPI")
    plt.ylabel("Share of the total mean |SHAP|")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, title="Scenario")
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"shap_share_classes_{num_classes}.png", dpi=300)
    plt.savefig(output_dir / f"shap_share_classes_{num_classes}.pdf", dpi=300)
    plt.close()


def comparison_pivots(stability: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top KPI per scenario and class count, plus the mobility comparison per provider."""
    across_classes = stability.pivot_table(
        index="scenario", columns="num_classes", values="top_feature", aggfunc="first"
    ).reset_index()
    class_columns = [column for column in across_classes.columns if column != "scenario"]
    if len(class_columns) > 1:
        across_classes["same_across_classes"] = across_classes[class_columns].nunique(axis=1) == 1

    mobility = stability.copy()
    mobility["provider"] = mobility["scenario"].str.split().str[0]
    mobility["mobility"] = mobility["scenario"].str.split().str[1]
    mobility_table = mobility.pivot_table(
        index=["provider", "num_classes"], columns="mobility", values="top_feature", aggfunc="first"
    ).reset_index()
    if {"Driving", "Static"}.issubset(mobility_table.columns):
        mobility_table = mobility_table.dropna(subset=["Driving", "Static"]).reset_index(drop=True)
        mobility_table["same_between_mobility"] = mobility_table["Driving"] == mobility_table["Static"]
    else:
        mobility_table = mobility_table.iloc[0:0]
    return across_classes, mobility_table


def write_summary(
    path: Path,
    importance: pd.DataFrame,
    stability: pd.DataFrame,
    per_class: pd.DataFrame,
    across_classes: pd.DataFrame,
    mobility: pd.DataFrame,
    classes: list[int],
    seed_note: str,
    mode: str,
    args: argparse.Namespace,
) -> None:
    if args.perturbation == "interventional":
        background_note = f"{args.background_size} training rows"
    else:
        background_note = "tree paths"
    complete_grid = stability["scenario"].nunique() >= 4
    lines = [
        "# SHAP attribution summary",
        "",
        "Generated by `Scripts/shap_analysis.py`. The explainer describes the fitted model,",
        "not the evaluation results: no performance metric enters the calculation.",
        "",
        "## Declared configuration",
        "",
        f"- Model: `{args.model}`; class counts: {classes}; scenarios: {stability['scenario'].nunique()}.",
        f"- Seeds: {seed_note}; attribution sample: up to {args.n_shap} rows of the held-out split per run.",
        "- One seed drives the train/test split, the model initialization, the attribution sample, the",
        "  bootstrap and the permutation, so the interval across seeds covers all of them together.",
        f"- Background: `{args.perturbation}` ({background_note}).",
        "- Multiclass aggregation: mean of the absolute contribution over classes, per sample,",
        "  then mean over samples.",
        f"- Per-class reading: contribution toward each class, restricted to the sessions of that class",
        f"  (`sample_scope = \"{PER_CLASS_SCOPE}\"`). The whole-sample and the prediction-conditioned",
        "  readings are in `shap_per_class.csv` and in the sensitivity line of each class table.",
        "- Direction and dependence: signed contribution toward the most frequent predicted class",
        "  of the sample, declared per run in `reference_class`.",
        "- Families: `power` (RSRP, RSSI) and `quality` (RSRQ, SNR, CQI).",
        f"- Balance mode: {mode}.",
        "",
        "## Ranking per scenario",
        "",
    ]

    for num_classes in classes:
        class_stability = stability[stability["num_classes"] == num_classes]
        table = class_stability[
            ["scenario", "top_feature", "top_feature_share", "top_feature_dominance",
             "seed_agreement", "seed_spearman_min", "permutation_spearman_mean", "permutation_top1_match"]
        ]
        lines += [f"### {num_classes} classes", "", markdown_table(table), ""]

        family_table = class_stability[
            ["scenario", "top_family", "top_family_share", "family_seed_agreement",
             "permutation_top_family", "permutation_family_match"]
        ]
        lines += [
            "Family check, as a second aggregate over the dependent KPIs. The share is the total",
            "over the family, which holds two KPIs in `power` and three in `quality`.",
            "",
            markdown_table(family_table),
            "",
        ]

        verdict = stability_criterion_table(importance, num_classes, complete_grid)
        lines += [
            (
                f"Stability criterion: top KPI in at least {STABILITY_SEED_FRACTION:.0%} of the seeds "
                "and 3 of the 4 scenarios."
            ),
            "",
            markdown_table(verdict[["kpi", "scenarios_with_majority", "best_seed_agreement", "meets_criterion"]]),
            "",
        ]
        if not complete_grid:
            lines += [
                "Partial run: the criterion is declared for the four scenarios, so it cannot be met here.",
                "",
            ]
        met = verdict[verdict["meets_criterion"]]
        if met.empty:
            lines += [
                "Verdict: no single KPI meets the stability criterion in this class count. The",
                "contribution becomes the measured instability itself.",
                "",
            ]
        else:
            lines += [
                f"Verdict: the criterion is met by {', '.join(met['kpi'])}. Report the ranking with the seed",
                "agreement and the permutation check in the same table.",
                "",
            ]

    class_tables = {num_classes: class_verdict_table(per_class, num_classes) for num_classes in classes}
    if any(not table.empty for table in class_tables.values()):
        lines += [
            "## Ranking per class",
            "",
            "Contribution toward each class, restricted to the sessions of that class",
            f"(`sample_scope = \"{PER_CLASS_SCOPE}\"`). `seed_agreement` is the fraction of seeds in which the",
            "same KPI leads inside the class, and `top_gap_pp` is the margin of that KPI over its best",
            "competitor in percentage points, averaged over seeds: a negative margin means the class ranking",
            "loses in some seeds. `predicted_top_kpi` repeats the reading conditioned on the prediction,",
            "so a mismatch with `scope_match = False` exposes how much the answer depends on that choice;",
            "a class the model never predicts leaves both blank.",
            f"`meets_criterion` also requires at least {MIN_CLASS_SAMPLES} sessions of the class in every seed,",
            "so a rare class is not ranked on a handful of rows.",
            "",
        ]
        for num_classes in classes:
            table = class_tables[num_classes]
            if num_classes == 2:
                lines += [
                    f"### {num_classes} classes",
                    "",
                    "The two class columns are symmetric by construction, so the per-class values repeat",
                    "the global ranking and the table is omitted.",
                    "",
                ]
            elif not table.empty:
                lines += [f"### {num_classes} classes", "", markdown_table(table), ""]

    if len(classes) > 1:
        lines += [
            "## Across class counts",
            "",
            markdown_table(across_classes),
            "",
            "Only the order is comparable between class counts; the magnitude is not, because",
            "the model output changes with the number of classes.",
            "",
        ]
    if not mobility.empty:
        lines += [
            "## Across mobility (same provider, same class count)",
            "",
            markdown_table(mobility),
            "",
        ]
    if args.n_bootstrap > 0:
        lines += [
            "## Bootstrap of the explained rows",
            "",
            f"{args.n_bootstrap} resamples with replacement of the attribution sample, per run.",
            "`bootstrap_top1_rate` is the share of resamples in which the KPI leads;",
            "`bootstrap_gap_ci_low` is the 2.5th percentile of its margin over the best competitor.",
            "The interval is conditional on the fitted model and on the explained rows.",
            "",
        ]
        for num_classes in classes:
            class_stability = stability[stability["num_classes"] == num_classes]
            table = class_stability[[
                "scenario", "top_feature", "bootstrap_top1_rate", "bootstrap_top1_rate_min",
                "bootstrap_share_ci_low", "bootstrap_share_ci_high",
                "bootstrap_gap_ci_low", "bootstrap_gap_ci_high",
            ]]
            lines += [f"### {num_classes} classes", "", markdown_table(table), ""]
    lines += [
        "## Reading limits",
        "",
        "- A ranking is descriptive. It does not measure the gain of improving a KPI in the network.",
        "- The five KPIs are physically dependent; with dependence there is no unique per-variable",
        "  weight, and the reference rule changes the split between them.",
        "- A near-uniform share is a symptom of a model with little signal, not a result about KPIs.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_run_config(path: Path, args: argparse.Namespace, params_by_config: dict) -> None:
    packages = ("shap", "scikit-learn", "lightgbm", "xgboost", "catboost", "pandas", "numpy")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    config = {
        "python": sys.version.split()[0],
        "packages": versions,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "hyperparameters": params_by_config,
    }
    path.write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHAP TreeExplainer attribution of the radio KPIs")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_OPTIMIZERS),
                        help="Tree model to explain (default: %(default)s).")
    parser.add_argument("--classes", type=int, nargs="+", choices=[2, 4, 6], default=list(DEFAULT_CLASSES),
                        help="Class counts to run (default: %(default)s).")
    parser.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS), choices=list(DEFAULT_SCENARIOS),
                        help="Scenarios to run (default: all four).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seeds; the default is the fixed five-seed list.")
    parser.add_argument("--n-seeds", type=positive_int, default=None,
                        help="Number of seeds generated from --master-seed.")
    parser.add_argument("--master-seed", type=int, default=DEFAULT_MASTER_SEED,
                        help="Master seed for --n-seeds (default: %(default)s).")
    parser.add_argument("--n-shap", type=positive_int, default=1000,
                        help="Attribution sample size per run (default: %(default)s).")
    parser.add_argument("--n-bootstrap", type=non_negative_int, default=DEFAULT_BOOTSTRAP,
                        help="Resamples of the explained rows; 0 disables the bootstrap check.")
    parser.add_argument("--n-trials", type=non_negative_int, default=0,
                        help="Optuna trials per scenario and class count; 0 keeps library defaults.")
    parser.add_argument("--smote", dest="use_smote", action="store_true",
                        help="Train on SMOTE-balanced data; the attribution sample stays real.")
    parser.add_argument("--perturbation", choices=["tree_path_dependent", "interventional"],
                        default="tree_path_dependent",
                        help="SHAP feature perturbation rule (default: %(default)s).")
    parser.add_argument("--background-size", type=positive_int, default=100,
                        help="Training rows used as background in interventional mode (default: %(default)s).")
    parser.add_argument("--no-permutation", dest="permutation", action="store_false",
                        help="Skip the permutation-importance cross-check.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Directory for the tables and the summary (default: %(default)s).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.seeds, args.seed_source = resolve_seeds(args)
    if args.seed_source == "generated":
        seed_note = f"{len(args.seeds)} generated from master seed {args.master_seed}"
    elif args.seed_source == "explicit":
        seed_note = "explicit list " + ", ".join(str(seed) for seed in args.seeds)
    else:
        seed_note = "default list " + ", ".join(str(seed) for seed in args.seeds)
    mode = "With_SMOTE" if args.use_smote else "Without_SMOTE"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for num_classes in args.classes:
        ensure_datasets(num_classes)

    params_cache_path = output_dir / CACHE_DIR_NAME / f"params_{mode}.json"
    tuning = {"model": args.model, "n_trials": args.n_trials}
    stored_params = (
        json.loads(params_cache_path.read_text(encoding="utf-8")) if params_cache_path.exists() else {}
    )
    tuned_params = stored_params.get("params", {}) if stored_params.get("tuning") == tuning else {}

    importance_rows: list[dict] = []
    per_class_rows: list[dict] = []
    dependence_rows: list[dict] = []
    permutation_rows: list[dict] = []
    bootstrap_rows: list[dict] = []
    stability_rows: list[dict] = []
    params_by_config: dict[str, dict] = {}

    for num_classes in args.classes:
        for scenario in args.scenarios:
            config_key = f"{scenario}|{num_classes}"
            params: dict = tuned_params.get(config_key, {})
            if args.n_trials > 0 and config_key not in tuned_params:
                X_train, _, y_train, _ = load_and_preprocess_dataset(
                    dataset_key=scenario, num_classes=num_classes, use_smote=args.use_smote,
                    random_state=args.seeds[0],
                )
                params = MODEL_OPTIMIZERS[args.model](X_train, y_train, n_trials=args.n_trials)
                print(f"[OPTUNA] {scenario} | {num_classes} classes | {args.model}: {params}")
                del X_train, y_train
                gc.collect()
                tuned_params[config_key] = params
                params_cache_path.parent.mkdir(parents=True, exist_ok=True)
                params_cache_path.write_text(
                    json.dumps({"tuning": tuning, "params": tuned_params}, indent=2, default=str),
                    encoding="utf-8",
                )
            params_by_config[config_key] = params

            runs = []
            reused = 0
            for seed in args.seeds:
                fingerprint = run_fingerprint(args, num_classes, seed, params)
                cache_path = run_cache_path(output_dir, mode, scenario, num_classes, seed)
                run = load_cached_run(cache_path, fingerprint)
                if run is None:
                    run = explain_run(scenario, num_classes, args.model, params, seed, args)
                    save_cached_run(cache_path, fingerprint, run)
                else:
                    reused += 1
                runs.append(run)
                importance_rows.extend(run["importance"])
                per_class_rows.extend(run["per_class"])
                dependence_rows.extend(run["dependence"])
                permutation_rows.extend(run["permutation"])
                bootstrap_rows.extend(run["bootstrap"])
                print(
                    f"[SHAP] {scenario} | {num_classes} classes | seed {seed}: "
                    f"top={run['top_feature']} share={run['top_share']:.3f} "
                    f"dominance={run['top_dominance']:.3f}"
                )
            if reused:
                print(f"[CACHE] {scenario} | {num_classes} classes: {reused} of {len(args.seeds)} runs reused")

            stability_rows.append(stability_row(scenario, num_classes, args.model, runs, args))

    importance = pd.DataFrame(importance_rows)
    per_class = pd.DataFrame(per_class_rows)
    dependence = pd.DataFrame(dependence_rows)
    permutation = pd.DataFrame(permutation_rows, columns=[
        "scenario", "num_classes", "model", "seed", "feature", "family",
        "permutation_importance", "rank",
    ])
    bootstrap = pd.DataFrame(bootstrap_rows)
    if bootstrap.empty:
        bootstrap = pd.DataFrame(columns=[
            "scenario", "num_classes", "model", "seed", "bootstrap_reps", "feature",
            "share_mean", "share_ci_low", "share_ci_high", "top1_rate",
            "gap_mean", "gap_ci_low", "gap_ci_high",
        ])
    stability = pd.DataFrame(stability_rows)
    comparison = comparison_table(importance, permutation)

    across_classes, mobility = comparison_pivots(stability)
    class_tables = {
        "shap_importance": importance,
        "shap_per_class": per_class,
        "shap_dependence": dependence,
        "shap_permutation": permutation,
        "shap_bootstrap": bootstrap,
        "shap_stability": stability,
        "shap_feature_comparison": comparison,
    }
    tables = {
        **class_tables,
        "shap_across_class_counts": across_classes,
        "shap_across_mobility": mobility,
    }
    write_tables(output_dir, tables)
    write_tables(output_dir / mode, tables)

    for num_classes in args.classes:
        class_dir = output_dir / f"classes_{num_classes}" / mode
        write_tables(
            class_dir,
            {name: table[table["num_classes"] == num_classes] for name, table in class_tables.items()},
        )
        plot_share(importance, num_classes, class_dir / "figures", mode)

    for directory in (output_dir, output_dir / mode):
        write_run_config(directory / "run_config.json", args, params_by_config)
        write_summary(directory / "summary.md", importance, stability, per_class, across_classes, mobility,
                      args.classes, seed_note, mode, args)

    print(f"\n[OK] Attribution tables and summary written to: {output_dir}")
    print(stability[["scenario", "num_classes", "top_feature", "seed_agreement", "permutation_top1_match"]])


if __name__ == "__main__":
    main()
