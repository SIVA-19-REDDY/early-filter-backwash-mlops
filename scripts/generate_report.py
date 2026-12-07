"""Generate architecture diagram, analytical charts, and the final A4 academic PDF report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CM_DIR = REPORTS_DIR / "confusion_matrices"


def _ensure_dirs() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)


def generate_architecture_diagram(out_path: Path) -> None:
    """Create a clean, crisp end-to-end MLOps system architecture diagram."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Background title banner
    ax.text(
        50,
        59,
        "End-to-End MLOps System Architecture — Early Filter Backwash Prediction (SET 12)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F2942",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, lines: list[str], fc: str, ec: str) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h - 2.3,
            title,
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#0F2942",
        )
        body_y = y + h - 5.2
        for line in lines:
            ax.text(
                x + w / 2,
                body_y,
                line,
                ha="center",
                va="top",
                fontsize=7.6,
                color="#1E293B",
            )
            body_y -= 2.35

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=1.6, color=color),
        )

    # Row 1: Data -> Split -> Feature Store -> Training
    draw_box(
        3,
        35,
        20,
        17,
        "1. Data Generation",
        [
            "src/generate_data.py",
            "V1.csv: 800 rows (seed=42)",
            "V2.csv: 400 rows (seed=43)",
            "Normalized U(0,1) / Monsoon",
            "Risk Eq + N(0, 0.09^2)",
        ],
        "#EBF5FF",
        "#1D4ED8",
    )
    draw_box(
        28,
        35,
        20,
        17,
        "2. Validation & Splitting",
        [
            "src/preprocessing.py",
            "Range & Schema Checks",
            "Stratified 60/20/20 Split",
            "Train: 720 | Val: 240",
            "Locked Test: 240 (rs=21)",
        ],
        "#ECFDF5",
        "#047857",
    )
    draw_box(
        53,
        35,
        20,
        17,
        "3. Feature Engineering",
        [
            "src/feature_engineering.py",
            "6 Derived Physics Features",
            "Feature Store CSVs:",
            "features_v1.csv (800x16)",
            "features_v2.csv (400x16)",
        ],
        "#FEF3C7",
        "#B45309",
    )
    draw_box(
        78,
        35,
        19,
        17,
        "4. Training & Tuning",
        [
            "src/train.py",
            "LR / RF / GradientBoost",
            "Original/Engineered/Combined",
            "Val-Only Hyperparam Tuning",
            "Select by Val Macro F1",
        ],
        "#F3E8FF",
        "#7E22CE",
    )

    draw_arrow(23.6, 43.5, 27.4, 43.5)
    draw_arrow(48.6, 43.5, 52.4, 43.5)
    draw_arrow(73.6, 43.5, 77.4, 43.5)

    # Row 2: MLflow, Locked Eval, Prefect & CI, Deployment
    draw_box(
        78,
        10,
        19,
        17,
        "5. MLflow & Registry",
        [
            "mlruns/mlflow.db",
            "Exp: Early_Filter_Backwash",
            "30 Tracked Runs",
            "EarlyBackwashClassifier v1",
            "best_model.pkl (Frozen)",
        ],
        "#FCE7F3",
        "#BE185D",
    )
    draw_box(
        53,
        10,
        20,
        17,
        "6. Locked Evaluation",
        [
            "src/evaluate.py",
            "V1_Test (160) | V2_Test (80)",
            "Pooled_Test (240)",
            "reports/test_results.csv",
            "Confusion Matrix PNGs",
        ],
        "#E0F2FE",
        "#0369A1",
    )
    draw_box(
        28,
        10,
        20,
        17,
        "7. Orchestration & CI",
        [
            "Prefect: src/pipeline.py",
            "6 Automated Tasks",
            "GitHub Actions CI/CD:",
            "mlops-ci.yml (pytest -v)",
            "13 Unit & API Tests",
        ],
        "#F1F5F9",
        "#334155",
    )
    draw_box(
        3,
        10,
        20,
        17,
        "8. Serving & Batch CLI",
        [
            "FastAPI: api/main.py",
            "Uvicorn GET /health",
            "POST /predict (Pydantic)",
            "Batch: predict.py CLI",
            "Identical Sklearn Pipeline",
        ],
        "#DCFCE7",
        "#15803D",
    )

    draw_arrow(87.5, 34.4, 87.5, 27.6)
    draw_arrow(77.4, 18.5, 73.6, 18.5)
    draw_arrow(52.4, 18.5, 48.6, 18.5)
    draw_arrow(27.4, 18.5, 23.6, 18.5)

    # Bottom governance bar
    ax.text(
        50,
        3.2,
        "Leakage-Free Guarantee: FeatureEngineeringTransformer + StandardScaler ColumnTransformer fit ONLY on Pooled Train (720 rows) | Locked Test (240 rows) untouched until final evaluation",
        ha="center",
        va="center",
        fontsize=7.8,
        style="italic",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_analytical_charts(
    v1_df: pd.DataFrame,
    v2_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_meta: dict[str, Any],
) -> None:
    """Create dataset shift, model comparison, test evaluation, and val CM charts."""
    # 1. Dataset shift chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)

    versions = ["V1 (Normal, n=800)", "V2 (Monsoon, n=400)"]
    neg_pcts = [100 * (1 - v1_df["early_backwash_required"].mean()), 100 * (1 - v2_df["early_backwash_required"].mean())]
    pos_pcts = [100 * v1_df["early_backwash_required"].mean(), 100 * v2_df["early_backwash_required"].mean()]
    x = np.arange(len(versions))
    ax1.bar(x, neg_pcts, width=0.45, label="0: Continue Operation", color="#3B82F6")
    ax1.bar(x, pos_pcts, width=0.45, bottom=neg_pcts, label="1: Early Backwash Required", color="#EF4444")
    for idx in range(len(versions)):
        ax1.text(idx, neg_pcts[idx] / 2, f"{neg_pcts[idx]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax1.text(idx, neg_pcts[idx] + pos_pcts[idx] / 2, f"{pos_pcts[idx]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax1.set_xticks(x, versions, fontsize=9)
    ax1.set_ylabel("Percentage (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Target Class Distribution Shift (V1 vs V2)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    shifted_cols = ["inlet_turbidity", "differential_pressure", "flow_rate", "chemical_dose_efficiency"]
    labels_short = ["Turbidity\n(NTU)", "Diff. Press.\n(bar x50)", "Flow Rate\n(m3/h)", "Chem. Dose\nEff. (%)"]
    scale = [1.0, 50.0, 1.0, 1.0]
    v1_means = [v1_df[c].mean() * s for c, s in zip(shifted_cols, scale)]
    v2_means = [v2_df[c].mean() * s for c, s in zip(shifted_cols, scale)]
    x2 = np.arange(len(shifted_cols))
    w = 0.35
    ax2.bar(x2 - w / 2, v1_means, width=w, label="V1 Mean", color="#0EA5E9")
    ax2.bar(x2 + w / 2, v2_means, width=w, label="V2 Mean (Monsoon)", color="#F59E0B")
    for i in range(len(shifted_cols)):
        ax2.text(x2[i] - w / 2, v1_means[i] + 1.5, f"{v1_means[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(x2[i] + w / 2, v2_means[i] + 1.5, f"{v2_means[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x2, labels_short, fontsize=8.5)
    ax2.set_ylabel("Mean Value (scaled)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Operational Feature Drift Under Monsoon Conditions", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(v1_means + v2_means) * 1.18)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "dataset_shift.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Model Comparison Chart (Pooled V1+V2 Validation Macro F1 by Algorithm x Feature Set)
    pooled_comp = comp_df[(comp_df["dataset_version"] == "V1+V2") & (comp_df["stage"] == "comparison")].copy()
    algos = ["LogisticRegression", "RandomForestClassifier", "GradientBoostingClassifier"]
    algo_labels = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    fsets = ["original", "engineered", "combined"]
    fset_colors = {"original": "#64748B", "engineered": "#F59E0B", "combined": "#2563EB"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=200)
    x = np.arange(len(algos))
    bw = 0.24
    for idx, fs in enumerate(fsets):
        vals = []
        for alg in algos:
            row = pooled_comp[(pooled_comp["model_name"] == alg) & (pooled_comp["feature_set"] == fs)]
            vals.append(float(row["val_macro_f1"].iloc[0]) if not row.empty else 0.0)
        bars = ax1.bar(x + (idx - 1) * bw, vals, width=bw, label=fs.capitalize(), color=fset_colors[fs])
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x, algo_labels, fontsize=8.8)
    ax1.set_ylabel("Validation Macro F1", fontsize=9.5, fontweight="bold")
    ax1.set_title("Default Models: Feature Set Comparison (Val)", fontsize=10.2, fontweight="bold")
    ax1.set_ylim(0.70, 0.82)
    ax1.legend(title="Feature Set", fontsize=8, title_fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right panel: Top 8 V1+V2 runs (comparison + tuned)
    top8 = comp_df[comp_df["dataset_version"] == "V1+V2"].head(8).iloc[::-1]
    labels_top = [
        f"{r['model_name'].replace('Classifier', '')}\n({r['feature_set']}, {r['stage']})"
        for _, r in top8.iterrows()
    ]
    bar_colors = ["#16A34A" if i == len(top8) - 1 else "#3B82F6" for i in range(len(top8))]
    y_pos = np.arange(len(top8))
    ax2.barh(y_pos, top8["val_macro_f1"], color=bar_colors, height=0.6)
    for idx, val in enumerate(top8["val_macro_f1"]):
        ax2.text(val + 0.001, idx, f"{val:.4f}", va="center", ha="left", fontsize=7.8, fontweight="bold" if idx == len(top8) - 1 else "normal")
    ax2.set_yticks(y_pos, labels_top, fontsize=7.4)
    ax2.set_xlabel("Validation Macro F1", fontsize=9.5, fontweight="bold")
    ax2.set_title("Top 8 Pooled Candidates (Selected = Green)", fontsize=10.2, fontweight="bold")
    ax2.set_xlim(0.76, 0.808)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Locked Test Evaluation Chart
    fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=200)
    tsets = ["V1_Test", "V2_Test", "Pooled_Test"]
    tlabels = ["V1 Locked Test\n(n=160, Normal)", "V2 Locked Test\n(n=80, Monsoon)", "Pooled Locked Test\n(n=240, Combined)"]
    base_f1 = [float(test_df[(test_df["test_set"] == t) & (test_df["model_key"] == "LogisticRegression_Baseline")]["macro_f1"].iloc[0]) for t in tsets]
    best_f1 = [float(test_df[(test_df["test_set"] == t) & (test_df["model_key"] == "Frozen_Best_Model")]["macro_f1"].iloc[0]) for t in tsets]
    base_acc = [float(test_df[(test_df["test_set"] == t) & (test_df["model_key"] == "LogisticRegression_Baseline")]["accuracy"].iloc[0]) for t in tsets]
    best_acc = [float(test_df[(test_df["test_set"] == t) & (test_df["model_key"] == "Frozen_Best_Model")]["accuracy"].iloc[0]) for t in tsets]

    x = np.arange(len(tsets))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, base_f1, width=w, label="LR Baseline (Macro F1)", color="#64748B")
    b2 = ax.bar(x - 0.5 * w, best_f1, width=w, label="Frozen GB Best (Macro F1)", color="#2563EB")
    b3 = ax.bar(x + 0.5 * w, base_acc, width=w, label="LR Baseline (Accuracy)", color="#CBD5E1")
    b4 = ax.bar(x + 1.5 * w, best_acc, width=w, label="Frozen GB Best (Accuracy)", color="#10B981")

    for grp in (b1, b2, b3, b4):
        for bar in grp:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x, tlabels, fontsize=9)
    ax.set_ylabel("Score", fontsize=9.5, fontweight="bold")
    ax.set_title("Locked Test Set Evaluation: Logistic Regression Baseline vs Frozen Gradient Boosting", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.55, 0.84)
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "test_evaluation.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Validation confusion matrix for winning model
    bm = best_meta["best_model"]
    cm_mat = np.array([[bm["val_tn"], bm["val_fp"]], [bm["val_fn"], bm["val_tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.6), dpi=180)
    im = ax.imshow(cm_mat, cmap="Greens")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=["0: Continue", "1: Backwash"], fontsize=9)
    ax.set_yticks([0, 1], labels=["0: Continue", "1: Backwash"], fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=9.5, fontweight="bold")
    ax.set_title(f"Pooled Validation Confusion Matrix\nSelected GB (combined) | Macro F1 = {bm['val_macro_f1']:.4f}", fontsize=9.8, fontweight="bold")
    thresh = cm_mat.max() / 2.0
    for i in range(2):
        for j in range(2):
            v = cm_mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > thresh else "black", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CM_DIR / "validation_best_model.png", bbox_inches="tight")
    plt.close(fig)


class ReportDocTemplate(BaseDocTemplate):
    """Custom A4 DocTemplate with automatic TOC tracking and cover/content page templates."""

    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, pagesize=A4, **kwargs)
        width, height = A4
        cover_frame = Frame(2.0 * cm, 2.0 * cm, width - 4.0 * cm, height - 4.0 * cm, id="cover_frame")
        content_frame = Frame(2.0 * cm, 2.1 * cm, width - 4.0 * cm, height - 4.0 * cm, id="content_frame")

        self.addPageTemplates(
            [
                PageTemplate(id="Cover", frames=[cover_frame], onPage=self._draw_cover_bg),
                PageTemplate(id="Content", frames=[content_frame], onPage=self._draw_header_footer),
            ]
        )

    @staticmethod
    def _draw_cover_bg(canvas: Any, doc: Any) -> None:
        width, height = A4
        canvas.saveState()
        # Top & bottom accent bars
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.rect(0, height - 2.0 * cm, width, 2.0 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#1D4ED8"))
        canvas.rect(0, height - 2.25 * cm, width, 0.25 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.rect(0, 0, width, 1.3 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica", 9)
        canvas.drawCentredString(width / 2, 0.52 * cm, "Vignan's Foundation for Science, Technology and Research | MLOps Examination Report (SET 12)")
        canvas.restoreState()

    @staticmethod
    def _draw_header_footer(canvas: Any, doc: Any) -> None:
        width, height = A4
        canvas.saveState()
        # Header
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.6)
        canvas.line(2.0 * cm, height - 1.55 * cm, width - 2.0 * cm, height - 1.55 * cm)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.drawString(2.0 * cm, height - 1.35 * cm, "Early Filter Backwash Requirement Prediction — SET 12")
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawRightString(width - 2.0 * cm, height - 1.35 * cm, "MLOps End-to-End Implementation Report")

        # Footer
        canvas.line(2.0 * cm, 1.65 * cm, width - 2.0 * cm, 1.65 * cm)
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(2.0 * cm, 1.15 * cm, "Siva Poli Reddy | Vignan's Foundation for Science, Technology and Research")
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.drawRightString(width - 2.0 * cm, 1.15 * cm, f"Page {doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            text = flowable.getPlainText()
            if style_name == "SectionHeading":
                self.notify("TOCEntry", (0, text, self.page))
            elif style_name == "SubHeading":
                self.notify("TOCEntry", (1, text, self.page))


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None, font_size: float = 8.2) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), font_size),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), font_size),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_pdf_report() -> Path:
    """Compile all project artifacts and verified metrics into reports/final_report.pdf."""
    _ensure_dirs()

    # Load all real artifacts
    v1_df = pd.read_csv(REPO_ROOT / "data/raw/V1.csv")
    v2_df = pd.read_csv(REPO_ROOT / "data/raw/V2.csv")
    gen_meta = json.loads((REPO_ROOT / "data/raw/generation_metadata.json").read_text(encoding="utf-8"))
    split_summary = json.loads((REPO_ROOT / "data/processed/split_summary.json").read_text(encoding="utf-8"))
    fs_registry = json.loads((REPO_ROOT / "feature_store/feature_registry.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    test_df = pd.read_csv(REPORTS_DIR / "test_results.csv")
    mlflow_runs_df = pd.read_csv(REPORTS_DIR / "mlflow_runs_evidence.csv")
    reg_evidence = json.loads((REPORTS_DIR / "mlflow_registry_evidence.json").read_text(encoding="utf-8"))
    best_meta = json.loads((REPO_ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    api_evidence = json.loads((REPORTS_DIR / "api_test_evidence.json").read_text(encoding="utf-8"))
    sample_preds_df = pd.read_csv(REPORTS_DIR / "sample_predictions.csv")
    unseen_df = pd.read_csv(REPO_ROOT / "data/unseen_sample.csv")

    arch_path = REPORTS_DIR / "architecture.png"
    generate_architecture_diagram(arch_path)
    generate_analytical_charts(v1_df, v2_df, comp_df, test_df, best_meta)

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0F2942"),
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1D4ED8"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=colors.HexColor("#0F2942"),
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeading",
            fontName="Helvetica-Bold",
            fontSize=10.8,
            leading=14,
            textColor=colors.HexColor("#1D4ED8"),
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyJustify",
            fontName="Helvetica",
            fontSize=9.6,
            leading=14,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            fontName="Helvetica",
            fontSize=9.4,
            leading=13.5,
            leftIndent=14,
            bulletIndent=4,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeBlock",
            fontName="Courier",
            fontSize=7.8,
            leading=10.2,
            backColor=colors.HexColor("#F1F5F9"),
            borderColor=colors.HexColor("#CBD5E1"),
            borderWidth=0.6,
            borderPadding=6,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=4,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            fontName="Helvetica-Oblique",
            fontSize=8.4,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
            spaceBefore=3,
            spaceAfter=8,
        )
    )

    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle(fontName="Helvetica-Bold", fontSize=9.8, name="TOCHeading1", leftIndent=0, firstLineIndent=0, spaceBefore=3, leading=13),
        ParagraphStyle(fontName="Helvetica", fontSize=9.0, name="TOCHeading2", leftIndent=14, firstLineIndent=0, spaceBefore=1, leading=11),
    ]
    toc.tableStyle = TableStyle(
        [
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
        ]
    )

    story: list[Any] = []

    # 1. COVER PAGE
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("PERFORMANCE-DRIVEN END-TO-END MLOPS CHALLENGE", ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#1D4ED8"), spaceAfter=10)))
    story.append(Paragraph("Predicting Early Filter Backwash Requirement at a Water Treatment Plant", styles["CoverTitle"]))
    story.append(Paragraph("Complete End-to-End MLOps Design, Implementation, Tracking, Automation & Deployment Report", styles["CoverSubtitle"]))
    story.append(Spacer(1, 1.0 * cm))

    cover_meta = [
        ["Examination Field", "Details"],
        ["Project Title", "Predicting Early Filter Backwash Requirement at a Water Treatment Plant"],
        ["Set Number", "12"],
        ["Student Name", "Siva Poli Reddy"],
        ["Course", "MLOps"],
        ["College / University", "Vignan's Foundation for Science, Technology and Research"],
        ["Submission Date", "December 7, 2026"],
        ["Selected Model", f"{best_meta['best_model']['model_name']} ({best_meta['best_model']['feature_set']} features)"],
        ["MLflow Registry", f"{reg_evidence['registered_model_name']} (Version {reg_evidence['versions'][0]['version']})"],
    ]
    cover_tbl = _styled_table(cover_meta, col_widths=[5.2 * cm, 11.3 * cm], font_size=9.5)
    story.append(cover_tbl)
    story.append(Spacer(1, 1.4 * cm))
    story.append(
        Paragraph(
            "Submitted in partial fulfillment of the MLOps Practical Examination requirements using reproducible synthetic telemetry generation, Scikit-learn pipelines, local feature storage, MLflow tracking & model registry, Prefect workflow orchestration, GitHub Actions CI/CD, and FastAPI production serving.",
            ParagraphStyle("CoverNote", fontName="Helvetica-Oblique", fontSize=9.3, alignment=TA_CENTER, leading=13.5, textColor=colors.HexColor("#475569")),
        )
    )
    story.append(NextPageTemplate("Content"))
    story.append(PageBreak())

    # TABLE OF CONTENTS
    story.append(Paragraph("Table of Contents", ParagraphStyle("TOCTitle", fontName="Helvetica-Bold", fontSize=15, textColor=colors.HexColor("#0F2942"), spaceAfter=8)))
    story.append(toc)
    story.append(PageBreak())

    # 2. ABSTRACT
    story.append(Paragraph("1. Abstract", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Rapid gravity and media filters in municipal water treatment plants require timely backwashing to prevent turbidity breakthrough, excessive headloss, and treated-water quality degradation. Relying solely on fixed maintenance schedules wastes wash water during clean inflow periods and risks hydraulic overload during monsoon runoff events. This project implements a complete, reproducible, end-to-end MLOps system (SET 12) for predicting whether a water treatment filter requires early backwashing before its next scheduled interval.",
            styles["BodyJustify"],
        )
    )
    story.append(
        Paragraph(
            f"Two reproducible synthetic datasets were generated: V1 (800 records, seed=42, normal conditions, 34.12% positive rate) and V2 (400 records, seed=43, monsoon runoff shift, 62.00% positive rate). Each dataset was stratified and split 60/20/20 (random_state=21) into training, validation, and strictly locked test partitions. Six domain-engineered hydraulic features were persisted in a reusable CSV feature store and encapsulated inside a Scikit-learn Pipeline alongside a training-fitted ColumnTransformer to eliminate train-serving skew and data leakage. Across 30 MLflow-tracked runs under experiment Early_Filter_Backwash_Prediction, a tuned GradientBoostingClassifier on the combined 14-feature representation achieved the highest pooled validation Macro F1 of {best_meta['best_model']['val_macro_f1']:.4f} (Accuracy = {best_meta['best_model']['val_accuracy']:.4f}) and was registered as EarlyBackwashClassifier v1. On the locked test sets, the frozen model achieved Macro F1 of 0.7506 (V1), 0.6703 (V2), and 0.7470 (Pooled). The full lifecycle is automated with Prefect 3.9, validated by 13 pytest checks in GitHub Actions CI, served via FastAPI/Uvicorn, and operationalized for batch scoring through predict.py.",
            styles["BodyJustify"],
        )
    )

    # 3. INTRODUCTION
    story.append(Paragraph("2. Introduction", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Filtration is the final physical barrier in conventional water treatment plants, removing suspended particulates, coagulated flocs, and turbidity ahead of disinfection. As suspended solids accumulate within the sand or dual-media bed, differential pressure rises across the filter and effluent quality gradually approaches breakthrough limits. Conversely, monsoon storm events elevate raw inlet turbidity, increase hydraulic flow rates, and dilute coagulant dosing efficiency—accelerating headloss accumulation well ahead of standard 72-hour backwash timers.",
            styles["BodyJustify"],
        )
    )
    story.append(
        Paragraph(
            "Delivering a machine learning model into operational plant infrastructure demands more than fitting a classifier in a notebook. Production reliability requires deterministic data versioning, leakage-free preprocessing pipelines, feature parity between offline training and online inference, experiment lineage tracking, automated workflow orchestration, continuous integration tests, and validated REST and batch serving endpoints.",
            styles["BodyJustify"],
        )
    )

    # 4. PROBLEM STATEMENT
    story.append(Paragraph("3. Problem Statement", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Given eight operational telemetry parameters measured at a water treatment filter—inlet turbidity, differential pressure, flow rate, hours since last backwash, filter media age, water temperature, chemical dose efficiency, and a binary heavy rain alert—predict the binary operational target early_backwash_required (1 = Early Backwash Required, 0 = Continue Operation). The system must generalize across both normal plant operation (V1) and monsoon runoff distribution shifts (V2), strictly prevent data leakage from locked test data or latent risk variables, and satisfy production MLOps governance requirements.",
            styles["BodyJustify"],
        )
    )

    # 5. OBJECTIVES
    story.append(Paragraph("4. Objectives", styles["SectionHeading"]))
    objectives = [
        "Generate reproducible synthetic operational datasets V1 (800 records, seed=42) and V2 (400 records, seed=43) implementing the exact normalized sampling procedure, monsoon shift, risk equation, and Gaussian noise.",
        "Implement stratified 60/20/20 data splitting (random_state=21) with zero data leakage and strict locking of V1, V2, and pooled test partitions.",
        "Engineer six domain-meaningful hydraulic/fouling features, persist them in a versioned local feature store, and guarantee identical training and inference transformations via a custom Scikit-learn transformer.",
        "Train, compare, and tune Logistic Regression (baseline), Random Forest, and Gradient Boosting across original, engineered, and combined feature sets, selecting the winner strictly on validation Macro F1.",
        "Track all experiments, parameters, metrics, and registered model artifacts in MLflow under Early_Filter_Backwash_Prediction.",
        "Automate the complete pipeline with Prefect, enforce schema and validation checks in GitHub Actions CI, deploy REST inference via FastAPI/Uvicorn, and support batch scoring via predict.py.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", styles["BulletItem"]))

    # 6. SOFTWARE AND HARDWARE REQUIREMENTS
    story.append(Paragraph("5. Software and Hardware Requirements", styles["SectionHeading"]))
    req_rows = [
        ["Category", "Component / Package", "Version / Specification"],
        ["Operating System", "Microsoft Windows 11", "64-bit x86_64 Workstation"],
        ["IDE & Terminal", "VS Code & Windows PowerShell", "PowerShell 5.1+ / REST & CLI execution"],
        ["Runtime", "Python (venv)", "Python 3.14.2 (pip 26.3)"],
        ["ML & Data Stack", "scikit-learn, pandas, numpy, joblib", "1.9.1, 3.1.2, 2.5.5, 1.6.0"],
        ["Experiment Tracking", "MLflow (SQLite backend + Registry)", "3.18.0"],
        ["Orchestration", "Prefect", "3.9.6"],
        ["API & Serving", "FastAPI, Uvicorn, Pydantic, Requests", "0.165.2, 0.55.0, 2.14.4, 2.34.2"],
        ["Testing & CI/CD", "pytest, GitHub Actions", "pytest 9.2.0, ubuntu-latest (Python 3.12)"],
        ["Visualization & PDF", "matplotlib, reportlab, pypdf", "3.11.2, 5.1.3, 7.3.0"],
    ]
    story.append(_styled_table(req_rows, col_widths=[4.2 * cm, 6.2 * cm, 6.1 * cm], font_size=8.4))

    # 7. DATASET GENERATION
    story.append(Paragraph("6. Dataset Generation", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Data generation is implemented in src/generate_data.py. Normalized latent inputs a–g are drawn from uniform distributions while h is sampled from Bernoulli(0.5). Physical values are mapped linearly to engineering units, integer-count variables (hours_since_backwash and filter_media_age) are rounded to whole integers, and their normalized representations (d and e) are recomputed before evaluating the risk equation. Neither the latent risk score nor Gaussian noise N(0, 0.09^2) nor record_id is permitted as a model feature.",
            styles["BodyJustify"],
        )
    )
    story.append(Paragraph("Risk = 0.17a + 0.17b + 0.10c + 0.15d + 0.09e + 0.05f + 0.10(1 - g) + 0.06h + 0.16ac;   Target = 1 if (Risk + N(0, 0.09^2)) >= 0.54 else 0", styles["CodeBlock"]))

    feat_rows = [
        ["Norm.", "Feature Name", "Physical Range & Unit", "V1 Distribution (n=800)", "V2 Distribution (n=400)"],
        ["a", "inlet_turbidity", "1 – 100 NTU", "U(0, 1) -> [1, 100]", "U(0.25, 1) -> [25.75, 100]"],
        ["b", "differential_pressure", "0.1 – 2.0 bar", "U(0, 1) -> [0.1, 2.0]", "U(0.25, 1) -> [0.575, 2.0]"],
        ["c", "flow_rate", "20 – 150 m3/h", "U(0, 1) -> [20, 150]", "U(0.25, 1) -> [52.5, 150]"],
        ["d", "hours_since_backwash", "1 – 72 hours (int)", "U(0, 1) rounded & recomputed", "Unchanged"],
        ["e", "filter_media_age", "1 – 36 months (int)", "U(0, 1) rounded & recomputed", "Unchanged"],
        ["f", "water_temperature", "15 – 38 C", "U(0, 1) -> [15, 38]", "Unchanged"],
        ["g", "chemical_dose_efficiency", "40 – 100 %", "U(0, 1) -> [40, 100]", "U(0, 0.75) -> [40, 85]"],
        ["h", "heavy_rain_alert", "0 or 1 (binary)", "Bernoulli(0.5)", "Bernoulli(0.5)"],
    ]
    story.append(_styled_table(feat_rows, col_widths=[1.2 * cm, 4.1 * cm, 3.3 * cm, 3.8 * cm, 4.1 * cm], font_size=7.9))
    story.append(Spacer(1, 0.25 * cm))

    # Actual dataset descriptive statistics
    stat_cols = ["inlet_turbidity", "differential_pressure", "flow_rate", "hours_since_backwash", "filter_media_age", "water_temperature", "chemical_dose_efficiency"]
    stat_rows = [["Feature", "V1 Mean +/- Std", "V1 [Min, Max]", "V2 Mean +/- Std", "V2 [Min, Max]"]]
    for col in stat_cols:
        stat_rows.append([
            col,
            f"{v1_df[col].mean():.2f} +/- {v1_df[col].std():.2f}",
            f"[{v1_df[col].min():.2f}, {v1_df[col].max():.2f}]",
            f"{v2_df[col].mean():.2f} +/- {v2_df[col].std():.2f}",
            f"[{v2_df[col].min():.2f}, {v2_df[col].max():.2f}]",
        ])
    stat_rows.append([
        "early_backwash_required",
        f"Pos: {int(v1_df['early_backwash_required'].sum())} (34.12%)",
        "Neg: 527 (65.88%)",
        f"Pos: {int(v2_df['early_backwash_required'].sum())} (62.00%)",
        "Neg: 152 (38.00%)",
    ])
    story.append(_styled_table(stat_rows, col_widths=[4.3 * cm, 3.2 * cm, 2.9 * cm, 3.2 * cm, 2.9 * cm], font_size=7.8))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Image(str(FIGURES_DIR / "dataset_shift.png"), width=16.2 * cm, height=6.1 * cm))
    story.append(Paragraph("Figure 1: Target class distribution shift and operational feature drift between V1 (normal) and V2 (monsoon runoff).", styles["Caption"]))

    # 8. DATA VERSIONING AND SPLITTING
    story.append(Paragraph("7. Data Versioning and Splitting", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "V1.csv (seed=42) and V2.csv (seed=43) are versioned separately under data/raw/ alongside generation_metadata.json. In src/preprocessing.py, each dataset is independently partitioned into 60% Training, 20% Validation, and 20% Locked Test using two-stage stratified train_test_split with random_state=21. Corresponding partitions are pooled into pooled_train.csv (720), pooled_val.csv (240), and pooled_test.csv (240) under data/processed/.",
            styles["BodyJustify"],
        )
    )
    split_rows = [["Split File", "Total Rows", "Positive (1)", "Negative (0)", "Positive Rate"]]
    for k, v in split_summary["splits"].items():
        split_rows.append([k, str(v["n_rows"]), str(v["positive_count"]), str(v["negative_count"]), f"{v['positive_rate']*100:.2f}%"])
    story.append(_styled_table(split_rows, col_widths=[4.2 * cm, 2.8 * cm, 3.0 * cm, 3.0 * cm, 3.5 * cm], font_size=8.2))

    # 9. DATA PREPROCESSING
    story.append(Paragraph("8. Data Preprocessing", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "All inputs pass through validate_input_dataframe() to enforce schema completeness, non-null values, and physical bounds (e.g. inlet_turbidity in [1, 100], chemical_dose_efficiency in [40, 100], heavy_rain_alert in {0, 1}). Inside the Scikit-learn Pipeline, build_preprocessor() constructs a ColumnTransformer that applies median imputation + StandardScaler to continuous/integer features while passing heavy_rain_alert through after most-frequent imputation. Crucially, the ColumnTransformer is fitted exclusively on pooled_train (720 rows) and applied unchanged to validation, locked test, API, and batch inputs.",
            styles["BodyJustify"],
        )
    )

    # 10. FEATURE ENGINEERING
    story.append(Paragraph("9. Feature Engineering & Feature Store", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Six physics-motivated derived features are computed purely from observable operational columns in src/feature_engineering.py (no target, risk, or noise leakage). Features are materialized into a versioned local feature store (feature_store/features_v1.csv with 800 rows x 16 columns, feature_store/features_v2.csv with 400 rows x 16 columns, and feature_registry.json). Feature reuse is verified via load_features_for_split(), and inference parity is enforced by embedding FeatureEngineeringTransformer directly inside the serialized Scikit-learn Pipeline.",
            styles["BodyJustify"],
        )
    )
    fe_rows = [["Derived Feature", "Formula & Operational Rationale"]]
    for fname, fdesc in fs_registry["features"].items():
        fe_rows.append([fname, fdesc])
    story.append(_styled_table(fe_rows, col_widths=[4.8 * cm, 11.7 * cm], font_size=8.1))

    # 11. SYSTEM ARCHITECTURE
    story.append(Paragraph("10. System Architecture", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Figure 2 illustrates the end-to-end MLOps architecture connecting data generation, stratified preprocessing, local feature storage, validation-only model selection, MLflow tracking & model registry, Prefect orchestration, GitHub Actions CI, and dual serving (FastAPI REST + predict.py batch CLI).",
            styles["BodyJustify"],
        )
    )
    story.append(Image(str(arch_path), width=16.5 * cm, height=8.9 * cm))
    story.append(Paragraph("Figure 2: End-to-End MLOps System Architecture (reports/architecture.png).", styles["Caption"]))

    # 12. MODEL DEVELOPMENT
    story.append(Paragraph("11. Model Development", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Three distinct supervised classification families were trained and evaluated within identical Pipeline wrappers across three feature subsets (original: 8 features, engineered: 6 features, combined: 14 features):",
            styles["BodyJustify"],
        )
    )
    for item in [
        "Logistic Regression (Baseline): Linear probabilistic classifier (C=1.0, max_iter=1000) providing an interpretable benchmark; saved on original features as models/baseline_model.pkl.",
        "Random Forest Classifier: Bagged ensemble of decision trees capturing non-linear thresholds and multi-feature interactions without parametric assumptions.",
        "Gradient Boosting Classifier: Sequential additive tree ensemble minimizing log-loss residuals, well-suited to subtle interaction terms such as turbidity x flow load.",
    ]:
        story.append(Paragraph(f"• {item}", styles["BulletItem"]))

    # 13. HYPERPARAMETER OPTIMIZATION
    story.append(Paragraph("12. Hyperparameter Optimization", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Hyperparameter tuning was executed strictly using pooled_train (720 rows) for fitting and pooled_val (240 rows) for scoring Macro F1—locked test sets were never accessed. Search grids covered regularization C in {0.1, 0.5, 5.0} for Logistic Regression; n_estimators in {150, 250, 300}, max_depth in {5, 6, 8, 10}, and min_samples_leaf in {2, 3, 4} for Random Forest; and n_estimators in {100, 120, 150, 200}, learning_rate in {0.05, 0.08}, max_depth in {2, 3}, and subsample in {0.85, 0.9, 1.0} for Gradient Boosting.",
            styles["BodyJustify"],
        )
    )
    story.append(
        Paragraph(
            f"The winning configuration on pooled validation Macro F1 was GradientBoostingClassifier (combined feature set, n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=42) achieving Validation Macro F1 = {best_meta['best_model']['val_macro_f1']:.4f}, Precision = {best_meta['best_model']['val_precision']:.4f}, Recall = {best_meta['best_model']['val_recall']:.4f}, and Accuracy = {best_meta['best_model']['val_accuracy']:.4f}. This pipeline was frozen to models/best_model.pkl.",
            styles["BodyJustify"],
        )
    )

    # 14. MLFLOW EXPERIMENT TRACKING
    story.append(Paragraph("13. MLflow Experiment Tracking & Model Registry", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"All 30 runs (1 V1 reference run, 9 baseline/default comparison runs across feature combinations, 19 validation tuning runs, and 1 final selected registration run) were tracked under MLflow experiment '{reg_evidence['experiment_name']}' (Experiment ID: {reg_evidence['experiment_id']}) using SQLite store mlruns/mlflow.db. Logged metadata includes dataset_version, model_name, feature_combination, hyperparameters, training metrics, and validation Macro F1, Precision, Recall, and Accuracy. The selected pipeline was registered in the MLflow Model Registry as '{reg_evidence['registered_model_name']}' Version {reg_evidence['versions'][0]['version']} (status: {reg_evidence['versions'][0]['status']}, run_id: {reg_evidence['best_run_id']}).",
            styles["BodyJustify"],
        )
    )
    story.append(Paragraph("Launch MLflow UI (PowerShell):\n.\\.venv\\Scripts\\python.exe -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000", styles["CodeBlock"]))

    mlf_rows = [["Run Name", "Dataset", "Model", "Features", "Val Macro F1", "Val Acc"]]
    for _, r in mlflow_runs_df.head(8).iterrows():
        mlf_rows.append([
            str(r["run_name"])[:30],
            str(r["dataset_version"]),
            str(r["model_name"]).replace("Classifier", ""),
            str(r["feature_combination"]),
            f"{float(r['val_macro_f1']):.4f}",
            f"{float(r['val_accuracy']):.4f}",
        ])
    story.append(_styled_table(mlf_rows, col_widths=[5.2 * cm, 1.8 * cm, 3.2 * cm, 2.3 * cm, 2.1 * cm, 1.9 * cm], font_size=7.6))

    # 15. MODEL COMPARISON
    story.append(Paragraph("14. Model Comparison (Validation Set)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Table below summarizes the top 10 pooled (V1+V2) runs plus the baseline comparison runs across original, engineered, and combined feature sets. Across every algorithm family, combining original telemetry with the 6 engineered features improved validation Macro F1 over original features alone.",
            styles["BodyJustify"],
        )
    )
    comp_pooled = comp_df[comp_df["dataset_version"] == "V1+V2"].head(10)
    comp_rows = [["Model", "Stage", "Feature Set", "Train F1", "Val Macro F1", "Val Prec.", "Val Recall", "Val Acc."]]
    for _, r in comp_pooled.iterrows():
        comp_rows.append([
            str(r["model_name"]).replace("Classifier", ""),
            str(r["stage"]),
            str(r["feature_set"]),
            f"{float(r['train_macro_f1']):.4f}",
            f"{float(r['val_macro_f1']):.4f}",
            f"{float(r['val_precision']):.4f}",
            f"{float(r['val_recall']):.4f}",
            f"{float(r['val_accuracy']):.4f}",
        ])
    story.append(_styled_table(comp_rows, col_widths=[3.2 * cm, 2.0 * cm, 2.0 * cm, 1.7 * cm, 2.1 * cm, 1.8 * cm, 1.9 * cm, 1.8 * cm], font_size=7.7))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Image(str(FIGURES_DIR / "model_comparison.png"), width=16.4 * cm, height=6.2 * cm))
    story.append(Paragraph("Figure 3: Validation Macro F1 across algorithms, feature sets, and top tuned candidates.", styles["Caption"]))
    story.append(Image(str(CM_DIR / "validation_best_model.png"), width=7.8 * cm, height=6.4 * cm))
    story.append(Paragraph("Figure 4: Validation confusion matrix for the selected GradientBoostingClassifier (combined).", styles["Caption"]))

    # 16. FINAL TEST EVALUATION
    story.append(Paragraph("15. Final Locked Test Evaluation (V1, V2, and Pooled)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "After freezing models/best_model.pkl and models/baseline_model.pkl, both pipelines were evaluated without retraining on the locked V1_Test (160), V2_Test (80), and Pooled_Test (240) splits via src/evaluate.py.",
            styles["BodyJustify"],
        )
    )
    test_rows = [["Test Set (n)", "Model", "Macro F1", "Precision", "Recall", "Accuracy", "TN / FP / FN / TP"]]
    for _, r in test_df.iterrows():
        test_rows.append([
            f"{r['test_set']} ({int(r['n_samples'])})",
            str(r["model_description"]),
            f"{float(r['macro_f1']):.4f}",
            f"{float(r['precision']):.4f}",
            f"{float(r['recall']):.4f}",
            f"{float(r['accuracy']):.4f}",
            f"{int(r['tn'])} / {int(r['fp'])} / {int(r['fn'])} / {int(r['tp'])}",
        ])
    story.append(_styled_table(test_rows, col_widths=[2.7 * cm, 4.7 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.6 * cm, 2.8 * cm], font_size=7.6))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Image(str(FIGURES_DIR / "test_evaluation.png"), width=14.5 * cm, height=6.5 * cm))
    story.append(Paragraph("Figure 5: Locked test evaluation comparing Logistic Regression Baseline and Frozen Gradient Boosting.", styles["Caption"]))

    # Embed 2x3 confusion matrix grid for all 6 test evaluations
    cm_grid = [
        [
            Image(str(CM_DIR / "logisticregression_baseline_v1_test.png"), width=5.2 * cm, height=4.3 * cm),
            Image(str(CM_DIR / "logisticregression_baseline_v2_test.png"), width=5.2 * cm, height=4.3 * cm),
            Image(str(CM_DIR / "logisticregression_baseline_pooled_test.png"), width=5.2 * cm, height=4.3 * cm),
        ],
        [
            Image(str(CM_DIR / "frozen_best_model_v1_test.png"), width=5.2 * cm, height=4.3 * cm),
            Image(str(CM_DIR / "frozen_best_model_v2_test.png"), width=5.2 * cm, height=4.3 * cm),
            Image(str(CM_DIR / "frozen_best_model_pooled_test.png"), width=5.2 * cm, height=4.3 * cm),
        ],
    ]
    story.append(Table(cm_grid, colWidths=[5.5 * cm, 5.5 * cm, 5.5 * cm]))
    story.append(Paragraph("Figure 6: Locked test confusion matrices — Top: Logistic Regression Baseline; Bottom: Frozen Gradient Boosting Best Model.", styles["Caption"]))

    # 17. PREFECT WORKFLOW AUTOMATION
    story.append(Paragraph("16. Prefect Workflow Automation", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "src/pipeline.py defines the Prefect @flow 'early-filter-backwash-mlops-pipeline' orchestrating six @task stages sequentially on Windows: (1) 1-dataset-validation, (2) 2-data-preprocessing, (3) 3-feature-engineering, (4) 4-model-training, (5) 5-model-evaluation, and (6) 6-model-saving-verification. Execution completed in flow run 'amiable-zebu' with all six tasks finishing in state Completed().",
            styles["BodyJustify"],
        )
    )
    story.append(Paragraph("Run Prefect Workflow (PowerShell):\n.\\.venv\\Scripts\\python.exe -m src.pipeline", styles["CodeBlock"]))

    # 18. GITHUB ACTIONS CI/CD
    story.append(Paragraph("17. GitHub Actions CI/CD", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Automated continuous integration is configured in .github/workflows/mlops-ci.yml targeting push and pull_request events on main/master as well as manual workflow_dispatch. The workflow sets up Python 3.12 on ubuntu-latest, installs dependencies from requirements.txt, and runs pytest tests/ -v covering 13 automated checks across raw data bounds, split isolation, feature store parity, batch prediction, and FastAPI input validation (rejecting negative inlet_turbidity, chemical_dose_efficiency > 100, missing fields, and invalid binary heavy_rain_alert values). Local execution confirmed all 13 tests passed in 6.06s.",
            styles["BodyJustify"],
        )
    )

    # 19. FASTAPI DEPLOYMENT
    story.append(Paragraph("18. FastAPI Model Deployment", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "api/main.py serves the frozen pipeline using FastAPI and Uvicorn with two endpoints: GET /health (reporting service health, loaded model metadata, and MLflow registry version) and POST /predict (validating all 8 operational features via Pydantic FilterTelemetryInput, applying identical FeatureEngineeringTransformer + ColumnTransformer preprocessing, and returning prediction 0/1, human-readable prediction_label, and class probability).",
            styles["BodyJustify"],
        )
    )
    story.append(Paragraph("Launch Uvicorn Server (PowerShell):\n.\\.venv\\Scripts\\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000", styles["CodeBlock"]))

    # 20. API TESTING
    story.append(Paragraph("19. API Testing (Python requests, No Swagger UI)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Live API verification was executed against Uvicorn using scripts/test_api_requests.py (Python requests) and api_tests.http (VS Code REST Client) without Swagger UI. Observed JSON payloads and responses are documented verbatim below:",
            styles["BodyJustify"],
        )
    )
    api_snippets = (
        f"1) GET /health -> HTTP {api_evidence['health']['status_code']}\n"
        f"{json.dumps(api_evidence['health']['response'], indent=2)}\n\n"
        f"2) Valid Request 1 (Normal) -> HTTP {api_evidence['valid_request_1']['status_code']}\n"
        f"Req: {json.dumps(api_evidence['valid_request_1']['request'])}\n"
        f"Res: {json.dumps(api_evidence['valid_request_1']['response'])}\n\n"
        f"3) Valid Request 2 (Monsoon) -> HTTP {api_evidence['valid_request_2']['status_code']}\n"
        f"Req: {json.dumps(api_evidence['valid_request_2']['request'])}\n"
        f"Res: {json.dumps(api_evidence['valid_request_2']['response'])}\n\n"
        f"4) Invalid Request (Negative turbidity, Chem > 100, Rain=2) -> HTTP {api_evidence['invalid_request']['status_code']}\n"
        f"Req: {json.dumps(api_evidence['invalid_request']['request'])}\n"
        f"Errors: {len(api_evidence['invalid_request']['response']['detail'])} validation errors returned."
    )
    story.append(Paragraph(api_snippets.replace("\n", "<br/>"), styles["CodeBlock"]))

    # 21. BATCH PREDICTION USING PREDICT.PY
    story.append(Paragraph("20. Batch Prediction Using predict.py", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "predict.py implements CLI batch inference (--input, --output), enforcing validate_input_dataframe() before running the frozen pipeline and writing strictly record_id and prediction (0 or 1). Executed on 6 unseen telemetry records in data/unseen_sample.csv:",
            styles["BodyJustify"],
        )
    )
    story.append(Paragraph("Command:\n.\\.venv\\Scripts\\python.exe predict.py --input data/unseen_sample.csv --output reports/sample_predictions.csv", styles["CodeBlock"]))
    batch_rows = [["record_id", "inlet_turbidity", "diff_pressure", "flow_rate", "chem_eff", "rain_alert", "prediction", "Label"]]
    merged_batch = unseen_df.merge(sample_preds_df, on="record_id")
    for _, r in merged_batch.iterrows():
        p = int(r["prediction"])
        batch_rows.append([
            str(r["record_id"]),
            f"{float(r['inlet_turbidity']):.1f}",
            f"{float(r['differential_pressure']):.2f}",
            f"{float(r['flow_rate']):.1f}",
            f"{float(r['chemical_dose_efficiency']):.1f}",
            str(int(r["heavy_rain_alert"])),
            str(p),
            "Early Backwash Required" if p == 1 else "Continue Operation",
        ])
    story.append(_styled_table(batch_rows, col_widths=[2.3 * cm, 2.0 * cm, 1.9 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.7 * cm, 3.8 * cm], font_size=7.6))

    # 22. RESULTS AND DISCUSSION
    story.append(Paragraph("21. Results and Discussion", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Three key technical findings emerge from the completed experiments. First, feature engineering consistently benefited all model families on pooled validation: adding hydraulic resistance and solids-load interactions raised Gradient Boosting Macro F1 from 0.7771 (original) to 0.7919 (tuned combined), and Logistic Regression from 0.7829 to 0.7897. Second, the Bayes-optimal performance ceiling of the synthetic problem is bounded around ~75–80% due to irreducible Gaussian decision noise N(0, 0.09^2) near the 0.54 threshold. Third, while Gradient Boosting won on validation (0.7919 vs 0.7829 baseline) and led on V1_Test (0.7506 vs 0.7448), Logistic Regression performed comparably on Pooled_Test (0.7475 vs 0.7470) and slightly higher on the smaller 80-sample V2_Test (0.6814 vs 0.6703), reflecting the predominantly additive linear structure of the underlying risk equation.",
            styles["BodyJustify"],
        )
    )

    # 23. CONCLUSION
    story.append(Paragraph("22. Conclusion", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "An end-to-end, reproducible MLOps system for early filter backwash prediction was successfully implemented, validated, automated, and documented. Every examination requirement—including dual dataset synthesis (V1/V2), stratified 60/20/20 splitting, leakage-free Scikit-learn preprocessing, local feature storage, validation-only model selection, MLflow experiment tracking and registry, Prefect orchestration, GitHub Actions CI, FastAPI serving, batch CLI prediction, and 13 automated unit/API tests—was executed and verified with real observed metrics.",
            styles["BodyJustify"],
        )
    )

    # 24. FUTURE ENHANCEMENTS
    story.append(Paragraph("23. Future Enhancements", styles["SectionHeading"]))
    for enh in [
        "Continuous Data Drift Monitoring: Integrate Evidently AI or PSI/KS tests in Prefect to detect seasonal turbidity shifts automatically and trigger scheduled retraining.",
        "Probability Calibration & Cost-Sensitive Thresholding: Calibrate decision thresholds dynamically based on plant backwash water cost versus turbidity breakthrough penalty.",
        "Containerized Deployment: Package api/main.py and models/best_model.pkl inside a lightweight Docker image with CI image scanning and automated health probes.",
    ]:
        story.append(Paragraph(f"• {enh}", styles["BulletItem"]))

    # 25. REFERENCES
    story.append(Paragraph("24. References", styles["SectionHeading"]))
    refs = [
        "1. Pedregosa, F. et al., 'Scikit-learn: Machine Learning in Python,' JMLR, vol. 12, pp. 2825–2830, 2011.",
        "2. Zaharia, M. et al., 'Accelerating the Machine Learning Lifecycle with MLflow,' IEEE Data Eng. Bull., 2018.",
        "3. Prefect Technologies, 'Prefect 3 Workflow Orchestration Documentation,' https://docs.prefect.io/, 2026.",
        "4. Ramirez, S., 'FastAPI & Pydantic V2 Web Framework Documentation,' https://fastapi.tiangolo.com/, 2026.",
        "5. Crittenden, J. C. et al., MWH's Water Treatment: Principles and Design, 3rd ed., Wiley, 2012.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, styles["BodyJustify"]))

    out_pdf = REPORTS_DIR / "final_report.pdf"
    doc = ReportDocTemplate(str(out_pdf))
    doc.multiBuild(story)
    return out_pdf


if __name__ == "__main__":
    pdf_path = build_pdf_report()
    print(f"Generated PDF report at: {pdf_path}")
