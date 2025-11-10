from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from collections import Counter
import argparse

import numpy as np
import torch

logger = logging.getLogger(__name__)

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

VULN_MAP = {
    0: "safe",
    1: "sql_injection",
    2: "xss",
    3: "lfi_lfd",
    4: "command_injection",
    5: "rfi",
    6: "code_injection"
}

class ReportBuilder:
    
    def __init__(self, runs_dir: str, models: Optional[List[str]] = None,
                 include_plots: bool = False, include_confusion: bool = True,
                 compare_baseline: bool = True):
        self.runs_dir = Path(runs_dir)
        self.model_names = models or ["encoder", "gnn", "fusion"]
        self.include_plots = include_plots and HAS_MATPLOTLIB
        self.include_confusion = include_confusion
        self.compare_baseline = compare_baseline
        
        self.models_data = {}
        self.baselines = {}
        
        self._load_models()
    
    def _load_models(self):
        logger.info(f"Loading models from {self.runs_dir}...")
        
        for model_name in self.model_names:
            metrics_path = self.runs_dir / model_name / "metrics.json"
            
            if not metrics_path.exists():
                logger.warning(f"Metrics not found for {model_name}: {metrics_path}")
                continue
            
            try:
                with open(metrics_path, 'r') as f:
                    data = json.load(f)
                
                self.models_data[model_name] = data
                logger.info(f"Loaded {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
        
        if "fusion" not in self.models_data:
            raise ValueError("Fusion model metrics are required but not found")
        
        if self.compare_baseline:
            self._compute_baselines()
    
    def _compute_baselines(self):
        fusion_metrics = self.models_data["fusion"]["test_metrics"]
        
        if "by_class" in fusion_metrics:
            class_support = {
                cls: metrics.get("support", 0)
                for cls, metrics in fusion_metrics["by_class"].items()
            }
            
            total = sum(class_support.values())
            num_classes = len(class_support)
            
            self.baselines["random"] = {
                "accuracy": 1.0 / num_classes,
                "f1_macro": 1.0 / num_classes,
                "f1_weighted": 1.0 / num_classes
            }
            
            majority_class = max(class_support.items(), key=lambda x: x[1])
            majority_freq = majority_class[1] / total
            
            self.baselines["majority_class"] = {
                "accuracy": majority_freq,
                "f1_macro": 0.0,
                "f1_weighted": 0.0
            }
            
            logger.info("Computed baseline models")
    
    def _compute_ece(self, probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        if isinstance(probs, list):
            probs = np.array(probs)
        if isinstance(labels, list):
            labels = np.array(labels)
        
        confidences = np.max(probs, axis=1)
        predictions = np.argmax(probs, axis=1)
        accuracies = (predictions == labels).astype(float)
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = np.mean(in_bin)
            
            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(accuracies[in_bin])
                avg_confidence_in_bin = np.mean(confidences[in_bin])
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return float(ece)
    
    def _generate_confusion_matrix_plot(self, cm: List[List[int]], 
                                       model_name: str, output_dir: Path):
        if not HAS_MATPLOTLIB:
            return None
        
        cm_array = np.array(cm)
        num_classes = cm_array.shape[0]
        
        class_names = [VULN_MAP.get(i, f"Class_{i}") for i in range(num_classes)]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm_array, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        ax.set(xticks=np.arange(num_classes),
               yticks=np.arange(num_classes),
               xticklabels=class_names,
               yticklabels=class_names,
               title=f'Confusion Matrix - {model_name.capitalize()}',
               ylabel='True label',
               xlabel='Predicted label')
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        thresh = cm_array.max() / 2.
        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(j, i, format(cm_array[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if cm_array[i, j] > thresh else "black")
        
        fig.tight_layout()
        
        plot_path = output_dir / f"confusion_{model_name}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved confusion matrix plot: {plot_path}")
        return plot_path
    
    def _generate_learning_curve_plot(self, history: Dict, model_name: str, 
                                     output_dir: Path):
        if not HAS_MATPLOTLIB or not history:
            return None
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        if "train_loss" in history and "val_loss" in history:
            epochs = range(1, len(history["train_loss"]) + 1)
            ax1.plot(epochs, history["train_loss"], 'b-', label='Train Loss')
            ax1.plot(epochs, history["val_loss"], 'r-', label='Val Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title(f'{model_name.capitalize()} - Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        if "train_f1" in history and "val_f1" in history:
            epochs = range(1, len(history["train_f1"]) + 1)
            ax2.plot(epochs, history["train_f1"], 'b-', label='Train F1')
            ax2.plot(epochs, history["val_f1"], 'r-', label='Val F1')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('F1 Score')
            ax2.set_title(f'{model_name.capitalize()} - F1 Score')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        plot_path = output_dir / f"learning_curve_{model_name}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved learning curve plot: {plot_path}")
        return plot_path
    
    def _format_confusion_matrix_ascii(self, cm: List[List[int]]) -> str:
        cm_array = np.array(cm)
        num_classes = cm_array.shape[0]
        
        class_names = [VULN_MAP.get(i, f"C{i}")[:8] for i in range(num_classes)]
        
        lines = []
        header = "         " + "  ".join(f"{name:>8s}" for name in class_names)
        lines.append(header)
        
        for i in range(num_classes):
            row_name = class_names[i]
            row_values = "  ".join(f"{cm_array[i, j]:>8d}" for j in range(num_classes))
            lines.append(f"{row_name:>8s} [{row_values}]")
        
        return "\n".join(lines)
    
    def _generate_recommendations(self) -> List[str]:
        recommendations = []
        
        fusion_metrics = self.models_data["fusion"]["test_metrics"]
        fusion_f1 = fusion_metrics.get("f1_macro", 0)
        
        if "encoder" in self.models_data:
            encoder_f1 = self.models_data["encoder"]["test_metrics"].get("f1_macro", 0)
            if fusion_f1 < encoder_f1:
                recommendations.append(
                    " Fusion underperforms encoder. Check fusion weights or retrain MLP."
                )
        
        if "gnn" in self.models_data:
            gnn_f1 = self.models_data["gnn"]["test_metrics"].get("f1_macro", 0)
            if fusion_f1 < gnn_f1:
                recommendations.append(
                    " Fusion underperforms GNN. Verify graph features and fusion strategy."
                )
        
        if "by_class" in fusion_metrics:
            class_supports = {
                cls: metrics.get("support", 0)
                for cls, metrics in fusion_metrics["by_class"].items()
            }
            
            total = sum(class_supports.values())
            max_support = max(class_supports.values())
            min_support = min(class_supports.values())
            
            if max_support > 0 and (max_support - min_support) > 0.4 * total:
                recommendations.append(
                    " High class imbalance detected. Consider weighted loss or resampling."
                )
        
        if fusion_f1 < 0.7:
            recommendations.append(
                " Low F1 score (<0.7). Review data quality, model architecture, or hyperparameters."
            )
        
        fusion_accuracy = fusion_metrics.get("accuracy", 0)
        if abs(fusion_accuracy - fusion_f1) > 0.15:
            recommendations.append(
                " Large gap between accuracy and F1. Dataset may be imbalanced."
            )
        
        if not recommendations:
            recommendations.append(" Model performance looks good. Consider further optimization.")
        
        return recommendations
    
    def generate_json(self, output_path: str):
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            "models": {},
            "baselines": self.baselines,
            "comparison": {},
            "recommendations": self._generate_recommendations()
        }
        
        for model_name, data in self.models_data.items():
            report["models"][model_name] = {
                "test_metrics": data.get("test_metrics", {}),
                "model_info": data.get("model_info", {}),
                "best_epoch": data.get("best_epoch"),
                "best_val_f1": data.get("best_val_f1")
            }
        
        metrics_to_compare = ["accuracy", "f1_macro", "f1_weighted", "precision", "recall"]
        
        for metric in metrics_to_compare:
            values = {}
            for model_name, data in self.models_data.items():
                value = data.get("test_metrics", {}).get(metric)
                if value is not None:
                    values[model_name] = value
            
            if values:
                best_model = max(values.items(), key=lambda x: x[1])
                report["comparison"][metric] = {
                    "values": values,
                    "best": best_model[0],
                    "best_value": best_model[1]
                }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"JSON report saved: {output_path}")
    
    def generate_markdown(self, output_path: str, plots_dir: Optional[str] = None):
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        if plots_dir:
            plots_path = Path(plots_dir)
            plots_path.mkdir(parents=True, exist_ok=True)
        else:
            plots_path = output_file.parent / "plots"
            plots_path.mkdir(parents=True, exist_ok=True)
        
        lines = []
        
        lines.append("# IronCode2 Model Evaluation Report\n")
        lines.append(f"**Generated:** {self._get_timestamp()}\n")
        
        lines.append("## Executive Summary\n")
        
        fusion_metrics = self.models_data["fusion"]["test_metrics"]
        
        lines.append("### Key Metrics (Fusion Model)\n")
        lines.append(f"- **Accuracy:** {fusion_metrics.get('accuracy', 0):.4f}")
        lines.append(f"- **F1 Score (macro):** {fusion_metrics.get('f1_macro', 0):.4f}")
        lines.append(f"- **F1 Score (weighted):** {fusion_metrics.get('f1_weighted', 0):.4f}")
        lines.append(f"- **Precision:** {fusion_metrics.get('precision_macro', 0):.4f}")
        lines.append(f"- **Recall:** {fusion_metrics.get('recall_macro', 0):.4f}")
        lines.append("")
        
        lines.append("## Model Comparison\n")
        lines.append(self._format_comparison_table())
        lines.append("")
        
        lines.append("## Per-Class Performance\n")
        
        for model_name, data in self.models_data.items():
            test_metrics = data.get("test_metrics", {})
            by_class = test_metrics.get("by_class")
            
            if by_class:
                lines.append(f"### {model_name.capitalize()}\n")
                lines.append("| Class | Precision | Recall | F1-Score | Support |")
                lines.append("|-------|-----------|--------|----------|---------|")
                
                for class_name, metrics in sorted(by_class.items()):
                    precision = metrics.get("precision", 0)
                    recall = metrics.get("recall", 0)
                    f1 = metrics.get("f1", 0)
                    support = metrics.get("support", 0)
                    
                    lines.append(
                        f"| {class_name.replace('_', ' ').title():20s} | "
                        f"{precision:.3f} | {recall:.3f} | {f1:.3f} | {support:6d} |"
                    )
                
                lines.append("")
        
        if self.include_confusion:
            lines.append("## Confusion Matrices\n")
            
            for model_name, data in self.models_data.items():
                cm = data.get("test_metrics", {}).get("confusion_matrix")
                
                if cm:
                    lines.append(f"### {model_name.capitalize()}\n")
                    lines.append("```")
                    lines.append(self._format_confusion_matrix_ascii(cm))
                    lines.append("```\n")
                    
                    if self.include_plots:
                        plot_path = self._generate_confusion_matrix_plot(
                            cm, model_name, plots_path
                        )
                        if plot_path:
                            rel_path = plot_path.relative_to(output_file.parent)
                            lines.append(f"![Confusion Matrix]({rel_path})\n")
        
        if self.include_plots:
            lines.append("## Learning Curves\n")
            
            for model_name, data in self.models_data.items():
                history = data.get("history")
                
                if history:
                    plot_path = self._generate_learning_curve_plot(
                        history, model_name, plots_path
                    )
                    if plot_path:
                        rel_path = plot_path.relative_to(output_file.parent)
                        lines.append(f"### {model_name.capitalize()}\n")
                        lines.append(f"![Learning Curve]({rel_path})\n")
        
        lines.append("## Calibration Metrics\n")
        lines.append("| Model | ECE (Expected Calibration Error) |")
        lines.append("|-------|-----------------------------------|")
        
        for model_name, data in self.models_data.items():
            ece = data.get("test_metrics", {}).get("ece", "–")
            if ece != "–":
                lines.append(f"| {model_name.capitalize():10s} | {ece:.4f} |")
            else:
                lines.append(f"| {model_name.capitalize():10s} | {ece} |")
        
        lines.append("")
        
        lines.append("## Model Details\n")
        lines.append("| Model | Parameters | Inference Time (ms) | GPU Memory (MB) |")
        lines.append("|-------|------------|---------------------|-----------------|")
        
        for model_name, data in self.models_data.items():
            model_info = data.get("model_info", {})
            params = model_info.get("params_count", 0)
            inference_time = model_info.get("inference_time_ms", 0)
            gpu_mem = model_info.get("gpu_mem_peak_mb", 0)
            
            params_m = params / 1e6 if params > 0 else 0
            
            lines.append(
                f"| {model_name.capitalize():10s} | "
                f"{params_m:.1f}M | {inference_time:.2f} | {gpu_mem:.1f} |"
            )
        
        lines.append("")
        
        lines.append("## Recommendations\n")
        
        recommendations = self._generate_recommendations()
        for rec in recommendations:
            lines.append(f"- {rec}")
        
        lines.append("")
        
        with open(output_file, 'w') as f:
            f.write('\n'.join(lines))
        
        logger.info(f"Markdown report saved: {output_path}")
    
    def _format_comparison_table(self) -> str:
        lines = []
        
        all_models = list(self.models_data.keys())
        if self.baselines:
            all_models.extend(self.baselines.keys())
        
        lines.append("| Model | Accuracy | F1 (macro) | F1 (weighted) | Precision | Recall |")
        lines.append("|-------|----------|------------|---------------|-----------|--------|")
        
        metrics_by_model = {}
        
        for model_name in self.models_data.keys():
            test_metrics = self.models_data[model_name].get("test_metrics", {})
            metrics_by_model[model_name] = {
                "accuracy": test_metrics.get("accuracy", 0),
                "f1_macro": test_metrics.get("f1_macro", 0),
                "f1_weighted": test_metrics.get("f1_weighted", 0),
                "precision": test_metrics.get("precision_macro", 0),
                "recall": test_metrics.get("recall_macro", 0)
            }
        
        for baseline_name, baseline_metrics in self.baselines.items():
            metrics_by_model[baseline_name] = {
                "accuracy": baseline_metrics.get("accuracy", 0),
                "f1_macro": baseline_metrics.get("f1_macro", 0),
                "f1_weighted": baseline_metrics.get("f1_weighted", 0),
                "precision": baseline_metrics.get("f1_macro", 0),
                "recall": baseline_metrics.get("f1_macro", 0)
            }
        
        metric_names = ["accuracy", "f1_macro", "f1_weighted", "precision", "recall"]
        best_values = {}
        
        for metric in metric_names:
            values = [metrics_by_model[m].get(metric, 0) for m in metrics_by_model.keys()]
            best_values[metric] = max(values) if values else 0
        
        for model_name in all_models:
            metrics = metrics_by_model.get(model_name, {})
            
            row = f"| {model_name.capitalize():10s} |"
            
            for metric in metric_names:
                value = metrics.get(metric, 0)
                is_best = abs(value - best_values[metric]) < 1e-6
                marker = " **" if is_best else ""
                row += f" {value:.4f}{marker} |"
            
            lines.append(row)
        
        return '\n'.join(lines)
    
    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    def print_summary(self):
        if not HAS_RICH:
            print("\nModel Evaluation Summary")
            print("=" * 60)
            
            for model_name, data in self.models_data.items():
                test_metrics = data.get("test_metrics", {})
                print(f"\n{model_name.upper()}:")
                print(f"  Accuracy: {test_metrics.get('accuracy', 0):.4f}")
                print(f"  F1 (macro): {test_metrics.get('f1_macro', 0):.4f}")
            
            return
        
        console = Console()
        
        table = Table(title="Model Evaluation Summary", box=box.ROUNDED)
        
        table.add_column("Model", style="cyan", no_wrap=True)
        table.add_column("Accuracy", justify="right")
        table.add_column("F1 (macro)", justify="right")
        table.add_column("F1 (weighted)", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        
        for model_name, data in self.models_data.items():
            test_metrics = data.get("test_metrics", {})
            
            table.add_row(
                model_name.capitalize(),
                f"{test_metrics.get('accuracy', 0):.4f}",
                f"{test_metrics.get('f1_macro', 0):.4f}",
                f"{test_metrics.get('f1_weighted', 0):.4f}",
                f"{test_metrics.get('precision_macro', 0):.4f}",
                f"{test_metrics.get('recall_macro', 0):.4f}"
            )
        
        console.print(table)

def main():
    parser = argparse.ArgumentParser(description="IronCode2 Report Builder")
    parser.add_argument("--runs-dir", required=True, help="Directory containing model runs")
    parser.add_argument("--models", default="fusion,encoder,gnn", help="Comma-separated model names")
    parser.add_argument("--output", required=True, help="Output file path")
    parser.add_argument("--format", default="md,json", help="Output formats (md,json)")
    parser.add_argument("--include-plots", action="store_true", help="Generate plots")
    parser.add_argument("--include-confusion-matrix", action="store_true", default=True)
    parser.add_argument("--compare-baseline", action="store_true", default=True)
    parser.add_argument("--plots-dir", help="Directory for plots")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("\nIronCode2 - Report Builder")
    print("=" * 60)
    
    model_list = [m.strip() for m in args.models.split(",")]
    
    builder = ReportBuilder(
        runs_dir=args.runs_dir,
        models=model_list,
        include_plots=args.include_plots,
        include_confusion=args.include_confusion_matrix,
        compare_baseline=args.compare_baseline
    )
    
    builder.print_summary()
    
    formats = [f.strip() for f in args.format.split(",")]
    
    output_path = Path(args.output)
    
    if "json" in formats:
        json_path = output_path.with_suffix(".json")
        builder.generate_json(str(json_path))
    
    if "md" in formats:
        md_path = output_path.with_suffix(".md")
        builder.generate_markdown(str(md_path), args.plots_dir)
    
    print(f"\nReport generation complete!")
    print(f"Output saved to: {output_path.parent}")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())