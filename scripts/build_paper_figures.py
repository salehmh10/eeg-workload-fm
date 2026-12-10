"""Build paper figures/tables from saved results; never import or fit project models.

Run from any directory: python build_paper_figures.py
Dependencies: numpy, pandas, matplotlib. Source files are read-only.
The manifest records exact source and output SHA-256 digests.
"""
from __future__ import annotations

import ast
import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

REPOSITORY = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, default=REPOSITORY / 'saved_results',
                    help='Saved metric directory; never reads raw data or checkpoints')
parser.add_argument('--output', type=Path, default=REPOSITORY / 'reproduced',
                    help='New figure/table output directory; archived paper/ stays unchanged')
args = parser.parse_args()
ROOT = args.source_root.resolve()
MANUSCRIPT = args.output.resolve()
if MANUSCRIPT == REPOSITORY / 'paper' or MANUSCRIPT == ROOT:
    parser.error('Choose a fresh output directory, not paper/ or the saved source directory')
MANUSCRIPT.mkdir(parents=True, exist_ok=True)
FIGURES = MANUSCRIPT / "figures"
TABLES = MANUSCRIPT / "tables"
FIGURES.mkdir(exist_ok=True)
TABLES.mkdir(exist_ok=True)

SOURCES = {
    "loso_fixed": "reports/augmentation_sweep_1to5_v1/fixed_ratio_summary.tsv",
    "loso_selected": "reports/augmentation_sweep_1to5_v1/selected_summary.tsv",
    "loso_selected_people": "reports/augmentation_sweep_1to5_v1/selected_per_subject.tsv",
    "loso_paired": "reports/augmentation_sweep_1to5_v1/paired_selected_comparisons.tsv",
    "transformer_diagnostics": "reports/feature_transformer_v1_transformer/diagnostics.tsv",
    "transformer_report": "reports/feature_transformer_v1_transformer/final_results.json",
    "resmlp_diagnostics": "reports/stages_8_10/diagnostics_summary.json",
    "class_recall": "reports/feature_transformer_v1_transformer/per_class_recall.tsv",
    "within_selected_people": "reports/within_medium_fm_10x_v1/selected_ratios.tsv",
    "within_summary": "reports/within_medium_fm_10x_v1/summary.tsv",
    "within_paired": "reports/within_medium_fm_10x_v1/paired_comparisons.json",
    "baseline_modalities": "reports/stages_6_7/stage6_summary.tsv",
}
SOURCES = {key: value.removeprefix('reports/') for key, value in SOURCES.items()}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(key: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / SOURCES[key], sep="\t")


def document(key: str):
    return json.loads((ROOT / SOURCES[key]).read_text(encoding="utf-8-sig"))


outputs: list[Path] = []


def save_table(frame: pd.DataFrame, name: str):
    path = TABLES / f"{name}.tsv"
    frame.to_csv(path, sep="\t", index=False, float_format="%.12g", lineterminator="\n")
    outputs.append(path)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": .6,
    "lines.linewidth": 1.3,
    "xtick.major.width": .6,
    "ytick.major.width": .6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D8D8D8", linewidth=.45, zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig, stem):
    for suffix in ["pdf", "png"]:
        path = FIGURES / f"{stem}.{suffix}"
        kwargs = {"dpi": 300}
        if suffix == "pdf":
            kwargs["metadata"] = {"Creator": "Matplotlib; saved-result figure script",
                                  "CreationDate": None, "ModDate": None}
        fig.savefig(path, **kwargs)
        outputs.append(path)
    plt.close(fig)


# Main two-panel figure. The r=0 point for all augmentation arms is the real baseline.
fixed = table("loso_fixed")
assert len(fixed) == 42
assert fixed.test_subjects.eq(12).all()
save_table(fixed, "loso_fixed_ratios_source")
arm_specs = {
    "transformer": ("Transformer-FM", "#0072B2", "-", "o"),
    "duplicate": ("Duplication", "#595959", "--", "s"),
    "gaussian_class_subject": ("Gaussian (C,S)", "#D55E00", "-.", "^"),
    "gaussian_class_subject_eye": ("Gaussian (C,S,E)", "#009E73", ":", "D"),
}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
plot_rows = []
for ax, model, title in zip(axes, ["svm_rbf", "random_forest"], ["(a) SVM", "(b) Random forest"]):
    part = fixed[fixed.model.eq(model)]
    base = part[part.arm.eq("real")].iloc[0].balanced_accuracy_mean * 100
    for arm, (label, color, style, marker) in arm_specs.items():
        rows = part[part.arm.eq(arm)].sort_values("ratio")
        assert rows.ratio.tolist() == [1, 2, 3, 4, 5]
        ys = np.r_[base, rows.balanced_accuracy_mean.to_numpy() * 100]
        ax.plot(range(6), ys, label=label, color=color, linestyle=style, marker=marker,
                markersize=3.4, markerfacecolor="white", markeredgewidth=.85,
                linewidth=1.5 if arm == "transformer" else 1.1, zorder=3)
        plot_rows.extend({"model": model, "arm": arm, "synthetic_to_real_ratio": r,
                          "mean_ba_percent": float(v), "n_people": 12,
                          "seed_aggregation": "mean_within_person_then_equal_person_mean"}
                         for r, v in zip(range(6), ys))
    ax.axhline(base, label="Real only", color="black", linestyle=(0, (5, 3)), linewidth=.8, zorder=2)
    ax.set(title=title, xlabel="Synthetic / real training ratio, r",
           xticks=range(6), xlim=(-.12, 5.12), ylim=(42.5, 53.2), yticks=[44, 46, 48, 50, 52])
    clean_axes(ax)
axes[0].set_ylabel("Balanced accuracy (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, 1.005),
           ncol=5, frameon=False, handlelength=2.4, columnspacing=1.0, handletextpad=.45)
fig.subplots_adjust(left=.075, right=.99, bottom=.185, top=.77, wspace=.13)
save_figure(fig, "loso_ratio_curves")
save_table(pd.DataFrame(plot_rows), "loso_ratio_curves")


# C2ST histogram: 72 evaluations, not 72 independent people.
diagnostics = table("transformer_diagnostics")
auc_rows = []
for row in diagnostics.itertuples(index=False):
    aucs = ast.literal_eval(row.c2st_auc_folds)
    assert len(aucs) == 2
    for slot, auc in enumerate(aucs, 1):
        auc_rows.append({"outer_fold": row.fold_id, "generator_seed": int(row.seed),
                         "validation_person_slot": slot, "c2st_auc": float(auc)})
auc_frame = pd.DataFrame(auc_rows)
assert len(auc_frame) == 72 and auc_frame.c2st_auc.between(0, 1).all()
save_table(auc_frame, "transformer_c2st_evaluations")
edges = np.linspace(0, 1, 11)
counts, _ = np.histogram(auc_frame.c2st_auc, bins=edges)
save_table(pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "evaluations": counts,
                         "rightmost_bin_includes_one": [False] * 9 + [True]}), "transformer_c2st_histogram")
fig, ax = plt.subplots(figsize=(3.35, 1.75))
ax.hist(auc_frame.c2st_auc, bins=edges, color="#82B5CF", edgecolor="#1E4A66", linewidth=.6, zorder=3)
ax.axvline(.5, color="black", linestyle="--", linewidth=.9, zorder=4)
ax.set(xlabel="Subject-held-out C2ST AUC", ylabel="Evaluations",
       xlim=(-.025, 1.025), xticks=[0, .25, .5, .75, 1])
ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
clean_axes(ax)
fig.subplots_adjust(left=.15, right=.95, bottom=.29, top=.96)
save_figure(fig, "transformer_c2st_histogram")


# Supplemental real-only baseline recalls: equal-person averages, no new predictions.
recall = table("class_recall")
recall = recall[recall.arm.eq("real")].copy()
recall["recall_percent"] = recall.recall * 100
assert len(recall) == 6
save_table(recall, "baseline_class_recall")
fig, ax = plt.subplots(figsize=(3.35, 1.95))
positions = np.arange(3)
for shift, model, label, color, hatch in [(-.18, "svm_rbf", "SVM", "#82B5CF", ""),
                                          (.18, "random_forest", "Random forest", "#F0BD91", "//")]:
    values = recall[recall.model.eq(model)].sort_values("class_id").recall_percent.to_numpy()
    ax.bar(positions + shift, values, width=.33, label=label, color=color, hatch=hatch,
           edgecolor="#3E3E3E", linewidth=.55, zorder=3)
ax.set(xticks=positions, xticklabels=["Tutorial", "Low", "High"],
       ylabel="Recall (%)", ylim=(0, 75), yticks=[0, 20, 40, 60])
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=7, handlelength=1.5, columnspacing=1.1)
clean_axes(ax)
fig.subplots_adjust(left=.15, right=.98, bottom=.18, top=.96)
save_figure(fig, "baseline_class_recall")


# Unified diagnostics preserve the distinction between historical audit populations.
tr = document("transformer_report")["diagnostics"]
rm = document("resmlp_diagnostics")
diagnostic_specs = [
    ("joint_mmd2", "mmd2_joint", "mmd2_joint", "dimensionless", "Biased RBF MMD squared; inner validation."),
    ("joint_mmd2_shuffled_eye", "mmd2_joint_shuffled_eye", "mmd2_joint_shuffled_eye", "dimensionless", "Eyes shuffled within person and class; same generation noise."),
    ("seen_person_flow_loss", "seen_subject_flow_loss", "seen_flow_loss", "MSE", "Raw losses have different objective dimensions; do not rank architectures."),
    ("seen_person_shuffled_eye_flow_loss", "seen_subject_shuffled_flow_loss", "seen_shuffled_flow_loss", "MSE", "Inference perturbation, not a retrained no-eye ablation."),
    ("c2st_mean_auc", "c2st_auc_subject_held_out", "c2st_auc_subject_held_out", "AUC", "Mean can mask opposite score directions across people."),
    ("c2st_min_auc", "c2st_fold_auc_min", "c2st_auc_min", "AUC", "Repeated inner-validation participants."),
    ("c2st_max_auc", "c2st_fold_auc_max", "c2st_auc_max", "AUC", "Repeated inner-validation participants."),
    ("c2st_mean_absolute_distance_from_half", "c2st_fold_mean_absolute_distance_from_half", "c2st_mean_abs_distance_from_half", "AUC", "Descriptive, not a pooled calibrated hypothesis test."),
    ("c2st_fraction_below_half", "c2st_fold_auc_below_half_fraction", "c2st_auc_fraction_below_half", "fraction", "Do not average AUC directions into a realism claim."),
    ("generated_to_training_nn_median", "training_anchor_nn_median", "training_anchor_nn_median", "standardized_Euclidean_distance", "153 EEG coordinates."),
    ("real_training_loo_nn_median", "training_leave_one_out_nn_median", "training_leave_one_out_nn_median", "standardized_Euclidean_distance", "153 EEG coordinates."),
    ("near_copy_fraction", "training_anchor_near_copy_fraction", "training_anchor_near_copy_fraction", "fraction", "Distance <1e-6; zero does not prove absence of memorization."),
    ("ratio_cells_over_1pct_relative_error", "synthetic_ratio_identity_violation_fraction", "generated_ratio_fraction_over_1pct", "fraction_of_ratio_cells", "Different audit collections; not fraction of generated rows."),
]
unified = []
for name, rk, tk, unit, note in diagnostic_specs:
    unified.append({"metric": name, "resmlp": rm[rk], "transformer": tr[tk], "unit": unit,
                    "resmlp_locator": SOURCES["resmlp_diagnostics"] + "#" + rk,
                    "transformer_locator": SOURCES["transformer_report"] + "#diagnostics/" + tk,
                    "interpretation_limit": note})
save_table(pd.DataFrame(unified), "generator_diagnostics")


# Selected LOSO results and pointwise paired CIs; p values are not invented.
selected = table("loso_selected")
selected["mean_ba_percent"] = 100 * selected.balanced_accuracy_mean
selected["mean_accuracy_percent"] = 100 * selected.accuracy_mean
selected["mean_macro_f1_percent"] = 100 * selected.macro_f1_mean
save_table(selected, "loso_selected_metrics")
paired = table("loso_paired")
for src, dst in [("delta_ba", "delta_ba_pp"), ("ci95_low", "ci95_low_pp"), ("ci95_high", "ci95_high_pp")]:
    paired[dst] = paired[src] * 100
paired["p_value_status"] = "not_computed_in_original_main_sweep"
save_table(paired, "loso_selected_paired_ci")
choices = table("loso_selected_people")
choices = choices[choices.arm.eq("transformer")].copy()
save_table(choices, "loso_fm_selected_by_subject")
save_table(choices.groupby(["model", "selected_ratio"]).size().rename("folds").reset_index(),
           "loso_selected_ratio_counts")


# Complementary within-person result. Only saved mean tables and existing CIs are read.
within = table("within_selected_people")
within = within[within.arm.eq("fm")].copy()
means = within.groupby(["protocol", "classifier"], as_index=False)[["accuracy", "balanced_accuracy", "macro_f1"]].mean()
real = table("within_summary")
real = real[real.arm.eq("real")]
assert not real.duplicated(["protocol", "classifier"]).any()
real = real[["protocol", "classifier", "balanced_accuracy"]].rename(columns={"balanced_accuracy": "real_ba"})
within_stats = document("within_paired")
within_rows = []
for row in within_stats["selected_ratio"]:
    match = means[(means.protocol == row["protocol"]) & (means.classifier == row["classifier"])].iloc[0]
    baseline = real[(real.protocol == row["protocol"]) & (real.classifier == row["classifier"])].iloc[0].real_ba
    assert abs((match.balanced_accuracy - baseline) * 100 - row["difference_pp"]) < 1e-8
    within_rows.append({"protocol": row["protocol"], "classifier": row["classifier"],
        "real_ba_percent": baseline * 100, "fm_selected_ba_percent": match.balanced_accuracy * 100,
        "difference_pp": row["difference_pp"], "ci95_low_pp": row["ci95_pp"][0],
        "ci95_high_pp": row["ci95_pp"][1], "wilcoxon_p": row["wilcoxon_p"], "holm_p": row["holm_p"],
        "holm_family": "six_selected_FM_vs_real_comparisons", "n_people": row["subjects"],
        "improved_people": row["improved_subjects"]})
save_table(pd.DataFrame(within_rows), "within_person_selected")
modalities = table("baseline_modalities")
modalities["mean_ba_percent"] = modalities.balanced_accuracy_mean * 100
save_table(modalities, "loso_baseline_modalities")


captions = """# Figure captions and source notes

**loso_ratio_curves.pdf / .png** (7.0 × 2.5 in; PNG300dpi). Balanced accuracy under LOSO evaluation as a function of the synthetic-to-real training ratio. Transformer-FM is compared with count-matched duplication and Gaussian controls conditioned on class and subject(C,S), with or without eye features(E). The horizontal dashed line denotes real-only training. Three augmentation seeds are averaged within each held-out person and then across12 people with equal weights. Curves are descriptive fixed-ratio test results; ratio selection uses inner validation, and paired uncertainty for the selected procedure is reported separately. A ratio of5 adds5N synthetic rows toN real rows.

**transformer_c2st_histogram.pdf / .png** (3.35 × 1.75 in; PNG300dpi). Distribution of subject-held-out real-versus-synthetic discriminator AUCs for the Transformer. The dashed line marks0.5. The72 evaluations arise from12 outer folds, three generator seeds, and two inner-validation people per fold; participants recur across evaluations, so these are not72 independent people. Strongly subchance and superchance values demonstrate that a mean near0.5 can conceal subject-dependent score direction. These diagnostics were not newly run for the1–5x sweep.

**baseline_class_recall.pdf / .png** (3.35 × 1.95 in; PNG300dpi; supplementary). Real-only fused EEG–eye baseline recall, averaged with equal participant weights across12 LOSO test people. Tutorial denotes the practice phase, not rest. The figure reports mean recalls without uncertainty intervals; it does not imply a tested difference between classifiers or classes.

All figures were assembled from saved result tables, with no generator training, new samples, or classifier evaluation. PDF files contain vector elements with embedded fonts. TSV values retain more precision than the plotted labels. Main-sweep intervals are pointwise participant bootstrap intervals without refitting; no main-sweep p-values were present. Within-person Holm values belong to the separate six-comparison family. See artifact_manifest.json for source paths and SHA-256 digests.
"""
caption_path = FIGURES / "captions.md"
caption_path.write_text(captions, encoding="utf-8")
outputs.append(caption_path)

manifest = {
    "purpose": "Publication figures and tables from archived results only",
    "new_model_training": False, "new_model_evaluation": False,
    "script": {"path": 'scripts/build_paper_figures.py', "sha256": digest(Path(__file__))},
    "runtime": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                "pandas": pd.__version__, "numpy": np.__version__},
    "sources": [{"key": key, "path": relative, "sha256": digest(ROOT / relative),
                  "bytes": (ROOT / relative).stat().st_size} for key, relative in SOURCES.items()],
    "outputs": [{"path": path.relative_to(MANUSCRIPT).as_posix(), "sha256": digest(path), "bytes": path.stat().st_size} for path in outputs],
    "checks": {"fixed_ratio_rows": len(fixed), "c2st_evaluations": len(auc_frame),
               "c2st_histogram_counts": int(counts.sum()), "within_selected_rows": len(within_rows),
               "selected_loso_subject_rows": len(choices)},
    "statistics": {"main_sweep": "Archived means and pointwise bootstrap CIs; no p values.",
                   "within_person": within_stats["statistics"]},
}
(MANUSCRIPT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps({"figures": [str(p) for p in outputs if p.suffix in {".pdf", ".png"}],
                  "checks": manifest["checks"]}, indent=2))
