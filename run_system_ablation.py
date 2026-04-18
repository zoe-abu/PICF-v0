#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stream ablation runner adapted to this repo's current config-driven pipeline.

What it does:
1) Loads current task/config via ConfigDrivenAnalysisEngine
2) Extracts features once
3) Builds stream masks (Oculomotor, Morphological, Affective)
4) Runs scenarios: baseline / only-stream / without-stream
5) Trains models with the same internal binary trainer for metric consistency
6) Outputs paper-focused summaries by default; full auxiliary artifacts are optional
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except Exception:
    HAS_PLOT = False

from config_driven_analysis import ConfigDrivenAnalysisEngine


STREAM_SPECS = {
    "Oculomotor": {
        "prefixes": ["01__"],
        "keywords": ["gaze", "pupil", "blink", "saccade", "fixation", "eye"],
    },
    "Morphological": {
        "prefixes": ["02__"],
        "keywords": ["landmark", "mouth", "lip", "jaw", "pose", "distance", "angle", "shape"],
    },
    "Affective": {
        "prefixes": ["03__"],
        "keywords": ["au", "emotion", "affect", "smile", "valence", "arousal"],
    },
}

HEATMAP_FONT_SIZE = 14

SCENARIO_DISPLAY_MAP = {
    "baseline_all_features": "Full",
    "without_oculomotor": "-Ocu",
    "without_morphological": "-Mor",
    "without_affective": "-Aff",
    "only_oculomotor": "Ocu",
    "only_morphological": "Mor",
    "only_affective": "Aff",
}


def scenario_display_name(name: str) -> str:
    return SCENARIO_DISPLAY_MAP.get(str(name), str(name))


def scenario_display_names(names: List[str]) -> List[str]:
    return [scenario_display_name(n) for n in names]


def make_cv(task_config: Dict, patient_ids: np.ndarray):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    training = task_config.get("training", {})
    cv_folds = int(training.get("cv_folds", 5))

    unique_ids = np.unique(patient_ids[~pd.isna(patient_ids)])
    use_group_cv = len(unique_ids) >= cv_folds and not pd.isna(patient_ids).any()

    if use_group_cv:
        return GroupKFold(n_splits=cv_folds), True

    if training.get("stratify", False):
        return StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=training.get("random_state", 42),
        ), False

    return KFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=training.get("random_state", 42),
    ), False


def pick_task(task_configs: List[Dict], task_name: str) -> Dict:
    for t in task_configs:
        if t.get("name") == task_name:
            return t
    names = [t.get("name") for t in task_configs]
    raise ValueError(f"Task '{task_name}' not found in loaded tasks: {names}")


def infer_stream(feature_name: str) -> str:
    f = str(feature_name)
    fl = f.lower()

    # Prefix first, then keyword fallback.
    for s, spec in STREAM_SPECS.items():
        for p in spec["prefixes"]:
            if f.startswith(p):
                return s

    for s, spec in STREAM_SPECS.items():
        if any(k in fl for k in spec["keywords"]):
            return s

    return "Other"


def build_stream_masks(feature_names: List[str]) -> Dict[str, np.ndarray]:
    groups = {k: [] for k in STREAM_SPECS.keys()}
    groups["Other"] = []

    for i, f in enumerate(feature_names):
        g = infer_stream(f)
        groups[g].append(i)

    return {k: np.asarray(v, dtype=int) for k, v in groups.items()}


def scenarios_from_masks(masks: Dict[str, np.ndarray], n_features: int) -> Dict[str, np.ndarray]:
    all_idx = np.arange(n_features)
    s_names = list(STREAM_SPECS.keys())

    sc = {
        "baseline_all_features": all_idx,
    }

    for s in s_names:
        sc[f"only_{s.lower()}"] = masks[s]

    for s in s_names:
        sc[f"without_{s.lower()}"] = np.setdiff1d(all_idx, masks[s], assume_unique=False)

    return sc


def build_model_group_map(task_config: Dict) -> Dict[str, str]:
    viz_cfg = task_config.get("visualization", {}) if isinstance(task_config, dict) else {}
    viz_groups = viz_cfg.get("model_groups", {}) if isinstance(viz_cfg, dict) else {}

    # Prefer explicit visualization groups (new grouping scheme).
    if isinstance(viz_groups, dict) and len(viz_groups) > 0:
        mapping = {}
        for group_name, model_list in viz_groups.items():
            if not isinstance(model_list, list):
                continue
            for model_name in model_list:
                if isinstance(model_name, str) and model_name:
                    mapping[model_name] = group_name
        if len(mapping) > 0:
            return mapping

    models_cfg = task_config.get("models", {})
    mapping = {}
    if isinstance(models_cfg, dict):
        for group_name, model_list in models_cfg.items():
            if not isinstance(model_list, list):
                continue
            for m in model_list:
                if not isinstance(m, dict):
                    continue
                model_name = m.get("name", m.get("type", "model"))
                mapping[model_name] = group_name
    elif isinstance(models_cfg, list):
        for m in models_cfg:
            if not isinstance(m, dict):
                continue
            model_name = m.get("name", m.get("type", "model"))
            mapping[model_name] = "Ungrouped"
    return mapping


def evaluate_scenarios(
    engine: ConfigDrivenAnalysisEngine,
    task_config: Dict,
    X: np.ndarray,
    y: np.ndarray,
    patient_ids: np.ndarray,
    feature_names: List[str],
    scenarios: Dict[str, np.ndarray],
    max_models: int,
    model_regex: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model_configs, _ = engine._parse_models_config(task_config.get("models"))
    model_group_map = build_model_group_map(task_config)

    if model_regex:
        pat = re.compile(model_regex)
        model_configs = [m for m in model_configs if pat.search(m.get("name", m.get("type", "")))]

    if max_models > 0:
        model_configs = model_configs[:max_models]

    cv_splitter, use_group_cv = make_cv(task_config, patient_ids)

    rows = []

    for scenario, idx in scenarios.items():
        if idx.size == 0:
            continue

        Xs = X[:, idx]
        fns = [feature_names[i] for i in idx]

        for mc in model_configs:
            model_name = mc.get("name", mc.get("type", "model"))
            row = {
                "scenario": scenario,
                "model": model_name,
                "model_group": model_group_map.get(model_name, "Ungrouped"),
                "n_features": int(idx.size),
            }
            try:
                model = engine._create_model(mc)
                res = engine._train_binary_model(
                    model,
                    Xs,
                    y,
                    patient_ids,
                    cv_splitter,
                    use_group_cv,
                    fns,
                )
                row.update(
                    {
                        "cv_accuracy_mean": float(res.get("cv_accuracy_mean", np.nan)),
                        "cv_precision_mean": float(res.get("cv_precision_mean", np.nan)),
                        "cv_recall_mean": float(res.get("cv_recall_mean", np.nan)),
                        "cv_specificity_mean": float(res.get("cv_specificity_mean", np.nan)),
                        "cv_f1_mean": float(res.get("cv_f1_mean", np.nan)),
                        "cv_roc_auc_mean": float(res.get("cv_roc_auc_mean", np.nan)),
                        "success": True,
                    }
                )
            except Exception as e:
                row.update(
                    {
                        "cv_accuracy_mean": np.nan,
                        "cv_precision_mean": np.nan,
                        "cv_recall_mean": np.nan,
                        "cv_specificity_mean": np.nan,
                        "cv_f1_mean": np.nan,
                        "cv_roc_auc_mean": np.nan,
                        "success": False,
                        "error": str(e),
                    }
                )
            rows.append(row)

    model_df = pd.DataFrame(rows)

    summary = (
        model_df.groupby("scenario", as_index=False)
        .agg(
            n_models=("model", "count"),
            n_success=("success", "sum"),
            n_features=("n_features", "first"),
            mean_accuracy=("cv_accuracy_mean", "mean"),
            mean_precision=("cv_precision_mean", "mean"),
            mean_recall=("cv_recall_mean", "mean"),
            mean_specificity=("cv_specificity_mean", "mean"),
            mean_f1=("cv_f1_mean", "mean"),
            mean_auc=("cv_roc_auc_mean", "mean"),
        )
        .sort_values("mean_auc", ascending=False)
        .reset_index(drop=True)
    )

    baseline = summary.loc[summary["scenario"] == "baseline_all_features"]
    if len(baseline) > 0:
        b = baseline.iloc[0]
        summary["delta_auc_vs_baseline"] = summary["mean_auc"] - b["mean_auc"]
        summary["delta_f1_vs_baseline"] = summary["mean_f1"] - b["mean_f1"]
        summary["delta_spec_vs_baseline"] = summary["mean_specificity"] - b["mean_specificity"]
    else:
        summary["delta_auc_vs_baseline"] = np.nan
        summary["delta_f1_vs_baseline"] = np.nan
        summary["delta_spec_vs_baseline"] = np.nan

    return model_df, summary


def summarize_by_group(model_df: pd.DataFrame) -> pd.DataFrame:
    if len(model_df) == 0:
        return pd.DataFrame()

    g = (
        model_df.groupby(["scenario", "model_group"], as_index=False)
        .agg(
            n_models=("model", "count"),
            n_success=("success", "sum"),
            mean_accuracy=("cv_accuracy_mean", "mean"),
            mean_precision=("cv_precision_mean", "mean"),
            mean_recall=("cv_recall_mean", "mean"),
            mean_specificity=("cv_specificity_mean", "mean"),
            mean_f1=("cv_f1_mean", "mean"),
            mean_auc=("cv_roc_auc_mean", "mean"),
        )
        .reset_index(drop=True)
    )
    return g


def save_plot(summary_df: pd.DataFrame, out_png: Path):
    if not HAS_PLOT or len(summary_df) == 0:
        return

    plot_df = summary_df.copy().sort_values("mean_auc", ascending=True)
    plot_df["scenario_display"] = plot_df["scenario"].map(scenario_display_name)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].barh(plot_df["scenario_display"], plot_df["mean_auc"], color="#4C72B0")
    axes[0].set_title("Mean AUC by Scenario")
    axes[0].set_xlim(0.0, 1.0)

    axes[1].barh(plot_df["scenario_display"], plot_df["mean_f1"], color="#55A868")
    axes[1].set_title("Mean F1 by Scenario")
    axes[1].set_xlim(0.0, 1.0)

    axes[2].barh(plot_df["scenario_display"], plot_df["mean_specificity"], color="#C44E52")
    axes[2].set_title("Mean Specificity by Scenario")
    axes[2].set_xlim(0.0, 1.0)

    for ax in axes:
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_model_metric_heatmaps(model_df: pd.DataFrame, out_dir: Path):
    if not HAS_PLOT or len(model_df) == 0:
        return

    metric_cols = [
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_specificity_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
    ]

    for scenario in sorted(model_df["scenario"].unique().tolist()):
        sub = model_df[model_df["scenario"] == scenario].copy()
        if len(sub) == 0:
            continue
        sub = sub.sort_values("cv_roc_auc_mean", ascending=False)
        mat = sub.set_index("model")[metric_cols]

        fig_h = max(5, 0.35 * len(mat))
        fig, ax = plt.subplots(figsize=(10, fig_h))
        im = ax.imshow(mat.values, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_yticklabels(mat.index, fontsize=HEATMAP_FONT_SIZE)
        ax.set_xticks(np.arange(len(metric_cols)))
        ax.set_xticklabels([m.replace("cv_", "").replace("_mean", "") for m in metric_cols], rotation=45, ha="right", fontsize=HEATMAP_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=HEATMAP_FONT_SIZE)
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.ax.tick_params(labelsize=HEATMAP_FONT_SIZE)
        fig.tight_layout()
        fig.savefig(out_dir / f"model_metrics_heatmap_{scenario}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def save_group_metric_heatmaps(group_df: pd.DataFrame, out_dir: Path):
    if not HAS_PLOT or len(group_df) == 0:
        return

    metric_cols = [
        "mean_accuracy",
        "mean_precision",
        "mean_recall",
        "mean_specificity",
        "mean_f1",
        "mean_auc",
    ]

    for scenario in sorted(group_df["scenario"].unique().tolist()):
        sub = group_df[group_df["scenario"] == scenario].copy()
        if len(sub) == 0:
            continue
        sub = sub.sort_values("mean_auc", ascending=False)
        mat = sub.set_index("model_group")[metric_cols]

        fig_h = max(4.5, 0.5 * len(mat))
        fig, ax = plt.subplots(figsize=(9, fig_h))
        im = ax.imshow(mat.values, aspect="auto", vmin=0.0, vmax=1.0, cmap="magma")
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_yticklabels(mat.index, fontsize=HEATMAP_FONT_SIZE)
        ax.set_xticks(np.arange(len(metric_cols)))
        ax.set_xticklabels([m.replace("mean_", "") for m in metric_cols], rotation=45, ha="right", fontsize=HEATMAP_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=HEATMAP_FONT_SIZE)
        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(labelsize=HEATMAP_FONT_SIZE)
        fig.tight_layout()
        fig.savefig(out_dir / f"group_metrics_heatmap_{scenario}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def _scenario_order(df: pd.DataFrame) -> List[str]:
    preferred = [
        "baseline_all_features",
        "without_oculomotor",
        "without_morphological",
        "without_affective",
        "only_oculomotor",
        "only_morphological",
        "only_affective",
    ]
    have = df["scenario"].dropna().unique().tolist()
    return [s for s in preferred if s in have] + [s for s in have if s not in preferred]


def save_per_model_delta_heatmaps(model_df: pd.DataFrame, out_dir: Path):
    if not HAS_PLOT or len(model_df) == 0:
        return

    metrics = [
        "cv_accuracy_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_specificity_mean",
    ]
    metric_labels = ["Δ Accuracy", "Δ F1", "Δ AUC", "Δ Precision", "Δ Recall", "Δ Specificity"]

    out_model_dir = out_dir / "delta_heatmaps_per_model"
    out_model_dir.mkdir(parents=True, exist_ok=True)

    for model_name in sorted(model_df["model"].dropna().unique().tolist()):
        sub = model_df[model_df["model"] == model_name].copy()
        if len(sub) == 0:
            continue
        order = _scenario_order(sub)
        sub = sub.set_index("scenario").reindex(order).reset_index()
        display_order = scenario_display_names(order)

        base = sub[sub["scenario"] == "baseline_all_features"]
        if len(base) == 0:
            continue
        b = base.iloc[0]

        mat = []
        for _, r in sub.iterrows():
            row_vals = []
            for m in metrics:
                row_vals.append(float(r[m]) - float(b[m]))
            mat.append(row_vals)
        mat = np.asarray(mat, dtype=float)

        vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 0.1
        vmax = max(vmax, 1e-6)

        fig_h = max(4.8, 0.6 * len(order) + 1.0)
        fig, ax = plt.subplots(figsize=(10.5, fig_h))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(display_order, fontsize=HEATMAP_FONT_SIZE)
        ax.set_xticks(np.arange(len(metric_labels)))
        ax.set_xticklabels(metric_labels, rotation=0, fontsize=HEATMAP_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=HEATMAP_FONT_SIZE)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                txt_color = "white" if abs(v) > (0.5 * vmax) else "black"
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=HEATMAP_FONT_SIZE, color=txt_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(labelsize=HEATMAP_FONT_SIZE)
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9_\-]", "_", model_name)
        fig.savefig(out_model_dir / f"delta_heatmap_{safe_name}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def save_per_group_delta_heatmaps(group_df: pd.DataFrame, out_dir: Path):
    if not HAS_PLOT or len(group_df) == 0:
        return

    metrics = [
        "mean_accuracy",
        "mean_f1",
        "mean_auc",
        "mean_precision",
        "mean_recall",
        "mean_specificity",
    ]
    metric_labels = ["Δ Accuracy", "Δ F1", "Δ AUC", "Δ Precision", "Δ Recall", "Δ Specificity"]

    out_group_dir = out_dir / "delta_heatmaps_per_group"
    out_group_dir.mkdir(parents=True, exist_ok=True)

    for group_name in sorted(group_df["model_group"].dropna().unique().tolist()):
        sub = group_df[group_df["model_group"] == group_name].copy()
        if len(sub) == 0:
            continue
        order = _scenario_order(sub)
        sub = sub.set_index("scenario").reindex(order).reset_index()
        display_order = scenario_display_names(order)

        base = sub[sub["scenario"] == "baseline_all_features"]
        if len(base) == 0:
            continue
        b = base.iloc[0]

        mat = []
        for _, r in sub.iterrows():
            row_vals = []
            for m in metrics:
                row_vals.append(float(r[m]) - float(b[m]))
            mat.append(row_vals)
        mat = np.asarray(mat, dtype=float)

        vmax = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 0.1
        vmax = max(vmax, 1e-6)

        fig_h = max(4.8, 0.6 * len(order) + 1.0)
        fig, ax = plt.subplots(figsize=(10.5, fig_h))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(display_order, fontsize=HEATMAP_FONT_SIZE)
        ax.set_xticks(np.arange(len(metric_labels)))
        ax.set_xticklabels(metric_labels, rotation=0, fontsize=HEATMAP_FONT_SIZE)
        ax.tick_params(axis="both", labelsize=HEATMAP_FONT_SIZE)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                txt_color = "white" if abs(v) > (0.5 * vmax) else "black"
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=HEATMAP_FONT_SIZE, color=txt_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(labelsize=HEATMAP_FONT_SIZE)
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9_\-]", "_", group_name)
        fig.savefig(out_group_dir / f"delta_heatmap_group_{safe_name}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run stream ablation for current repo configs")
    parser.add_argument("--project-dir", type=str, default=".")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--task-name", type=str, default="task2_binary_young")
    parser.add_argument("--healthy-data", type=str, default="", help="Optional override path for healthy CSV folder")
    parser.add_argument("--ill-data", type=str, default="", help="Optional override path for ill CSV folder")
    parser.add_argument("--max-models", type=int, default=0, help="Use first N models only, 0 means all")
    parser.add_argument("--model-regex", type=str, default="", help="Filter model name by regex")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument(
        "--full-outputs",
        action="store_true",
        help="Enable paper figure exports (group delta heatmaps + model-level CSV).",
    )
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    config_dir = (project_dir / args.config_dir).resolve()

    def _to_project_relative(p: Path) -> str:
        """Prefer project-relative paths in exported metadata."""
        try:
            return str(p.resolve().relative_to(project_dir.resolve()))
        except Exception:
            return str(p)

    engine = ConfigDrivenAnalysisEngine(str(config_dir))

    # Optional data path override for custom filtered datasets.
    if args.healthy_data:
        hp = str((project_dir / args.healthy_data).resolve()) if not Path(args.healthy_data).is_absolute() else args.healthy_data
        engine.main_config["data_paths"]["healthy_data"] = hp
        engine.data_manager.data_paths["healthy_data"] = hp
    if args.ill_data:
        ip = str((project_dir / args.ill_data).resolve()) if not Path(args.ill_data).is_absolute() else args.ill_data
        engine.main_config["data_paths"]["ill_data"] = ip
        engine.data_manager.data_paths["ill_data"] = ip

    task_cfg = pick_task(engine.task_configs, args.task_name)

    max_models = args.max_models
    if args.full_outputs and max_models > 0:
        print("[Info] --full-outputs is enabled; ignoring --max-models to export complete paper figures.")
        max_models = 0

    task_data = engine.data_manager.prepare_task_data(task_cfg)

    X, sample_keys, feature_names, aligned_labels_info = engine.feature_extractor.extract_features_for_task(task_data)
    if len(X) == 0:
        raise RuntimeError("No features extracted.")

    # Keep behavior aligned with main pipeline label construction.
    X, y, sample_keys, aligned_labels_info, patient_ids = engine._build_label_vector(
        task_cfg.get("task_type", "binary_classification"),
        X,
        sample_keys,
        aligned_labels_info,
        task_cfg,
    )

    masks = build_stream_masks(feature_names)
    scenarios = scenarios_from_masks(masks, X.shape[1])

    model_df, summary_df = evaluate_scenarios(
        engine=engine,
        task_config=task_cfg,
        X=X,
        y=y,
        patient_ids=patient_ids,
        feature_names=feature_names,
        scenarios=scenarios,
        max_models=max_models,
        model_regex=args.model_regex,
    )
    group_df = summarize_by_group(model_df)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = project_dir / "results" / "feature_utility" / f"stream_ablation_{args.task_name}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "stream_ablation_summary.csv"
    group_csv = out_dir / "stream_ablation_group_mean_metrics.csv"
    model_csv = out_dir / "stream_ablation_model_metrics.csv"
    plot_png = out_dir / "stream_ablation_summary.png"
    meta_json = out_dir / "stream_ablation_meta.json"

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    group_df.to_csv(group_csv, index=False, encoding="utf-8-sig")

    output_model_csv = None
    output_plot_png = None
    if args.full_outputs:
        model_df.to_csv(model_csv, index=False, encoding="utf-8-sig")
        output_model_csv = _to_project_relative(model_csv)
        if HAS_PLOT:
            save_per_group_delta_heatmaps(group_df, out_dir)
            output_plot_png = None

    meta = {
        "task_name": args.task_name,
        "config_dir": _to_project_relative(config_dir),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "stream_feature_counts": {k: int(v.size) for k, v in masks.items()},
        "scenarios": list(scenarios.keys()),
        "model_count": int(model_df["model"].nunique()) if len(model_df) else 0,
        "full_outputs": bool(args.full_outputs),
        "output_model_csv": output_model_csv,
        "output_summary_csv": _to_project_relative(summary_csv),
        "output_group_csv": _to_project_relative(group_csv),
        "output_plot_png": output_plot_png,
    }
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(summary_df.to_string(index=False))
    if output_model_csv:
        print(f"model_csv={model_csv}")
    print(f"summary_csv={summary_csv}")
    print(f"group_csv={group_csv}")
    print(f"meta_json={meta_json}")


if __name__ == "__main__":
    main()
