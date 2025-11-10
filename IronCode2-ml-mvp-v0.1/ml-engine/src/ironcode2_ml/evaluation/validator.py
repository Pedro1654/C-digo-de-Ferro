from __future__ import annotations
import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from collections import Counter
import argparse



import torch
import torch.nn.functional as F
import numpy as np
import yaml

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score
)

logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ironcode2_ml.inference.pipeline import load_pipeline
from ironcode2_ml.inference.batch_processor import BatchProcessor, BatchProcessorConfig

LABEL_MAP = {
    "safe": 0,
    "sql_injection": 1,
    "xss": 2,
    "lfi_lfd": 3,
    "command_injection": 4,
    "rfi": 5,
    "code_injection": 6
}

VULN_MAP = {v: k for k, v in LABEL_MAP.items()}

class Validator:
    
    def __init__(self, runs_dir: str, pipeline_cfg: Optional[str] = None,
                 models: Optional[List[str]] = None, device: str = "auto",
                 batch_size: int = 16, strict: bool = False):
        self.runs_dir = Path(runs_dir)
        self.pipeline_cfg = pipeline_cfg
        self.model_names = models or ["fusion", "encoder", "gnn"]
        self.device = device
        self.batch_size = batch_size
        self.strict = strict
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.checkpoints = {}
        self.pipelines = {}
        self.old_metrics = {}
        
        self._discover_checkpoints()
    
    def _discover_checkpoints(self):
        logger.info(f"Discovering checkpoints in {self.runs_dir}...")
        
        for model_name in self.model_names:
            model_dir = self.runs_dir / model_name
            
            if not model_dir.exists():
                logger.warning(f"Model directory not found: {model_dir}")
                continue
            
            checkpoint_path = model_dir / "best.pt"
            
            if not checkpoint_path.exists():
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                if self.strict:
                    raise FileNotFoundError(f"Checkpoint required: {checkpoint_path}")
                continue
            
            self.checkpoints[model_name] = checkpoint_path
            logger.info(f"Found {model_name}: {checkpoint_path}")
            
            metrics_path = model_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, 'r') as f:
                    self.old_metrics[model_name] = json.load(f)
    
    def set_checkpoint(self, model_name: str, checkpoint_path: str):
        self.checkpoints[model_name] = Path(checkpoint_path)
        logger.info(f"Set {model_name} checkpoint: {checkpoint_path}")
    
    def _load_pipeline(self, model_name: str):
        if model_name in self.pipelines:
            return self.pipelines[model_name]
        
        if not self.pipeline_cfg:
            logger.error("Pipeline config required but not provided")
            return None
        
        with open(self.pipeline_cfg, 'r') as f:
            cfg = yaml.safe_load(f)
        
        try:
            pipeline = load_pipeline(cfg, device=self.device)
            
            checkpoint_path = self.checkpoints.get(model_name)
            if checkpoint_path:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                if model_name == "encoder" and hasattr(pipeline, 'encoder'):
                    if "model_state_dict" in checkpoint:
                        pipeline.encoder.load_state_dict(checkpoint["model_state_dict"])
                    else:
                        pipeline.encoder.load_state_dict(checkpoint)
                    logger.info(f"Loaded encoder checkpoint")
                
                elif model_name == "gnn" and hasattr(pipeline, 'gnn'):
                    if "model_state_dict" in checkpoint:
                        pipeline.gnn.load_state_dict(checkpoint["model_state_dict"])
                    else:
                        pipeline.gnn.load_state_dict(checkpoint)
                    logger.info(f"Loaded GNN checkpoint")
                
                elif model_name == "fusion" and hasattr(pipeline, 'fusion'):
                    if "model_state_dict" in checkpoint:
                        if hasattr(pipeline.fusion, 'mlp') and pipeline.fusion.mlp:
                            pipeline.fusion.mlp.load_state_dict(checkpoint["model_state_dict"])
                        else:
                            pipeline.fusion.load_state_dict(checkpoint["model_state_dict"])
                    logger.info(f"Loaded fusion checkpoint")
            
            self.pipelines[model_name] = pipeline
            return pipeline
            
        except Exception as e:
            logger.error(f"Failed to load pipeline for {model_name}: {e}")
            if self.strict:
                raise
            return None
    
    def _detect_dataset_format(self, data_path: Path) -> str:
        if (data_path / "encoder_probs.pt").exists():
            return "fusion_format"
        
        manifest_path = data_path / "manifest.json"
        if manifest_path.exists():
            return "manifest"
        
        if any(data_path.glob("*.php")):
            return "raw_files"
        
        subdirs = [d for d in data_path.iterdir() if d.is_dir()]
        if subdirs:
            return "directory_structure"
        
        return "unknown"
    
    def _load_fusion_format(self, data_path: Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_probs = torch.load(data_path / "encoder_probs.pt")
        gnn_probs = torch.load(data_path / "gnn_probs.pt")
        labels = torch.load(data_path / "labels.pt")
        
        return enc_probs, gnn_probs, labels
    
    def _load_manifest(self, data_path: Path) -> List[Dict[str, Any]]:
        manifest_path = data_path / "manifest.json"
        
        with open(manifest_path, 'r') as f:
            data = json.load(f)
        
        return data
    
    def _load_directory_structure(self, data_path: Path) -> List[Dict[str, Any]]:
        samples = []
        
        for class_dir in data_path.iterdir():
            if not class_dir.is_dir():
                continue
            
            class_name = class_dir.name
            label = LABEL_MAP.get(class_name, -1)
            
            if label == -1:
                for subclass_dir in class_dir.iterdir():
                    if not subclass_dir.is_dir():
                        continue
                    
                    subclass_name = subclass_dir.name
                    sublabel = LABEL_MAP.get(subclass_name, -1)
                    
                    if sublabel == -1:
                        continue
                    
                    for file_path in subclass_dir.glob("*.php"):
                        samples.append({
                            "file": str(file_path),
                            "label": sublabel,
                            "type": subclass_name
                        })
            else:
                for file_path in class_dir.glob("*.php"):
                    samples.append({
                        "file": str(file_path),
                        "label": label,
                        "type": class_name
                    })
        
        return samples
    
    def _compute_ece(self, probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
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
    
    def _compute_threshold_metrics(self, probs: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
        threshold_metrics = {}
        
        for threshold in thresholds:
            confidences = np.max(probs, axis=1)
            predictions = np.argmax(probs, axis=1)
            
            mask = confidences >= threshold
            
            if mask.sum() == 0:
                threshold_metrics[f"threshold_{threshold}"] = {
                    "samples_above": 0,
                    "accuracy": 0.0,
                    "f1_macro": 0.0
                }
                continue
            
            filtered_preds = predictions[mask]
            filtered_labels = labels[mask]
            
            accuracy = accuracy_score(filtered_labels, filtered_preds)
            _, _, f1, _ = precision_recall_fscore_support(
                filtered_labels, filtered_preds, average='macro', zero_division=0
            )
            
            threshold_metrics[f"threshold_{threshold}"] = {
                "samples_above": int(mask.sum()),
                "accuracy": float(accuracy),
                "f1_macro": float(f1)
            }
        
        return threshold_metrics
    
    def _compute_metrics(self, probs: np.ndarray, labels: np.ndarray,
                        save_failures: bool = False, dataset_name: str = "") -> Dict[str, Any]:
        predictions = np.argmax(probs, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            labels, predictions, average='macro', zero_division=0
        )
        
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            labels, predictions, average='weighted', zero_division=0
        )
        
        cm = confusion_matrix(labels, predictions)
        
        precisions, recalls, f1s, supports = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        by_class = {}
        for i, (p, r, f, s) in enumerate(zip(precisions, recalls, f1s, supports)):
            class_name = VULN_MAP.get(i, f"class_{i}")
            by_class[class_name] = {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s)
            }
        
        ece = self._compute_ece(probs, labels)
        
        try:
            num_classes = probs.shape[1]
            if num_classes == 2:
                auc_roc = roc_auc_score(labels, probs[:, 1])
            else:
                auc_roc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
        except Exception as e:
            logger.warning(f"AUC-ROC calculation failed: {e}")
            auc_roc = 0.0
        
        threshold_metrics = self._compute_threshold_metrics(probs, labels)
        
        metrics = {
            "accuracy": float(accuracy),
            "precision_macro": float(precision_macro),
            "precision_weighted": float(precision_weighted),
            "recall_macro": float(recall_macro),
            "recall_weighted": float(recall_weighted),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "confusion_matrix": cm.tolist(),
            "by_class": by_class,
            "ece": float(ece),
            "auc_roc": float(auc_roc),
            "threshold_metrics": threshold_metrics
        }
        
        if save_failures:
            failures = []
            wrong_indices = np.where(predictions != labels)[0]
            
            for idx in wrong_indices[:100]:
                failures.append({
                    "index": int(idx),
                    "true_label": int(labels[idx]),
                    "true_class": VULN_MAP.get(int(labels[idx]), "unknown"),
                    "pred_label": int(predictions[idx]),
                    "pred_class": VULN_MAP.get(int(predictions[idx]), "unknown"),
                    "confidence": float(np.max(probs[idx]))
                })
            
            metrics["failures"] = failures
        
        return metrics
    
    def validate(self, test_data: str | Dict[str, str],
                mode: str = "fusion_only", save_failures: bool = False,
                compare_previous: bool = True) -> Dict[str, Any]:
        
        if isinstance(test_data, str):
            test_datasets = {"test": test_data}
        else:
            test_datasets = test_data
        
        results = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "mode": mode,
            "test_datasets": {},
            "overall": None,
            "comparison": {},
            "improved": {}
        }
        
        all_metrics_by_dataset = {}
        
        for dataset_name, dataset_path in test_datasets.items():
            logger.info(f"Validating on {dataset_name}: {dataset_path}")
            
            data_path = Path(dataset_path)
            
            if not data_path.exists():
                logger.error(f"Dataset not found: {dataset_path}")
                continue
            
            dataset_format = self._detect_dataset_format(data_path)
            logger.info(f"Detected format: {dataset_format}")
            
            if dataset_format == "fusion_format":
                enc_probs, gnn_probs, labels = self._load_fusion_format(data_path)
                
                metrics_by_model = {}
                
                if mode in ["fusion_only", "full", "comparison"]:
                    fusion_probs = 0.6 * enc_probs + 0.4 * gnn_probs
                    
                    metrics = self._compute_metrics(
                        fusion_probs.numpy(), labels.numpy(),
                        save_failures, dataset_name
                    )
                    metrics_by_model["fusion"] = metrics
                
                if mode in ["full", "comparison"]:
                    enc_metrics = self._compute_metrics(
                        enc_probs.numpy(), labels.numpy(),
                        save_failures, dataset_name
                    )
                    metrics_by_model["encoder"] = enc_metrics
                    
                    gnn_metrics = self._compute_metrics(
                        gnn_probs.numpy(), labels.numpy(),
                        save_failures, dataset_name
                    )
                    metrics_by_model["gnn"] = gnn_metrics
                
                all_metrics_by_dataset[dataset_name] = metrics_by_model
                
            else:
                if dataset_format == "manifest":
                    samples = self._load_manifest(data_path)
                elif dataset_format == "directory_structure":
                    samples = self._load_directory_structure(data_path)
                else:
                    logger.error(f"Unsupported format: {dataset_format}")
                    continue
                
                models_to_validate = []
                if mode == "fusion_only":
                    models_to_validate = ["fusion"]
                elif mode in ["full", "comparison"]:
                    models_to_validate = [m for m in self.model_names if m in self.checkpoints]
                
                metrics_by_model = {}
                
                for model_name in models_to_validate:
                    try:
                        pipeline = self._load_pipeline(model_name)
                        
                        if pipeline is None:
                            continue
                        
                        processor_cfg = BatchProcessorConfig(
                            batch_size=self.batch_size,
                            device=self.device,
                            warmup=False
                        )
                        
                        processor = BatchProcessor(pipeline, processor_cfg)
                        
                        all_probs = []
                        all_labels = []
                        
                        for sample in samples:
                            file_path = Path(sample["file"])
                            
                            if not file_path.exists():
                                continue
                            
                            result = processor.process_file(file_path)
                            
                            if result.get("status") == "error":
                                continue
                            
                            findings = result.get("findings", [])
                            
                            if findings:
                                max_score_finding = max(findings, key=lambda x: x["score"])
                                probs = max_score_finding.get("probs", [])
                            else:
                                num_classes = len(LABEL_MAP)
                                probs = [1.0 / num_classes] * num_classes
                            
                            all_probs.append(probs)
                            all_labels.append(sample["label"])
                        
                        if not all_probs:
                            logger.warning(f"No valid samples for {model_name} on {dataset_name}")
                            continue
                        
                        probs_array = np.array(all_probs)
                        labels_array = np.array(all_labels)
                        
                        metrics = self._compute_metrics(
                            probs_array, labels_array,
                            save_failures, dataset_name
                        )
                        
                        metrics_by_model[model_name] = metrics
                        
                        processor.cleanup()
                        
                    except Exception as e:
                        logger.error(f"Validation failed for {model_name} on {dataset_name}: {e}")
                        if self.strict:
                            raise
                
                all_metrics_by_dataset[dataset_name] = metrics_by_model
        
        results["test_datasets"] = all_metrics_by_dataset
        
        if len(all_metrics_by_dataset) > 1:
            aggregated = {}
            
            for model_name in self.model_names:
                model_metrics = []
                
                for dataset_metrics in all_metrics_by_dataset.values():
                    if model_name in dataset_metrics:
                        model_metrics.append(dataset_metrics[model_name])
                
                if model_metrics:
                    aggregated[model_name] = {
                        "accuracy": np.mean([m["accuracy"] for m in model_metrics]),
                        "f1_macro": np.mean([m["f1_macro"] for m in model_metrics]),
                        "f1_weighted": np.mean([m["f1_weighted"] for m in model_metrics])
                    }
            
            results["overall"] = aggregated
        else:
            dataset_name = list(all_metrics_by_dataset.keys())[0]
            results["overall"] = all_metrics_by_dataset[dataset_name]
        
        if compare_previous:
            for model_name in self.model_names:
                if model_name not in self.old_metrics:
                    continue
                
                if model_name not in results["overall"]:
                    continue
                
                old_f1 = self.old_metrics[model_name].get("test_metrics", {}).get("f1_macro", 0)
                new_f1 = results["overall"][model_name].get("f1_macro", 0)
                
                improved = new_f1 > old_f1
                
                results["comparison"][model_name] = {
                    "old_f1_macro": old_f1,
                    "new_f1_macro": new_f1,
                    "delta": new_f1 - old_f1,
                    "improved": improved
                }
                
                results["improved"][model_name] = improved
        
        return results
    
    def save_results(self, results: Dict[str, Any], output_path: str,
                    save_updated_metrics: bool = False):
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Validation results saved: {output_path}")
        
        if save_updated_metrics:
            for model_name in self.model_names:
                if model_name not in results["overall"]:
                    continue
                
                model_dir = self.runs_dir / model_name
                metrics_path = model_dir / "metrics.json"
                
                if metrics_path.exists():
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                else:
                    metrics = {}
                
                metrics["test_metrics"] = results["overall"][model_name]
                metrics["validation_timestamp"] = results["timestamp"]
                
                with open(metrics_path, 'w') as f:
                    json.dump(metrics, f, indent=2)
                
                logger.info(f"Updated metrics for {model_name}")
                
                history_path = model_dir / "history.json"
                
                if history_path.exists():
                    with open(history_path, 'r') as f:
                        history = json.load(f)
                else:
                    history = []
                
                history.append({
                    "timestamp": results["timestamp"],
                    "f1_macro": results["overall"][model_name].get("f1_macro", 0),
                    "accuracy": results["overall"][model_name].get("accuracy", 0)
                })
                
                with open(history_path, 'w') as f:
                    json.dump(history, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="IronCode2 Model Validator")
    parser.add_argument("--runs-dir", required=True, help="Directory containing model runs")
    parser.add_argument("--test-data", required=True, help="Test data path or paths")
    parser.add_argument("--pipeline-cfg", required=True, help="Pipeline config YAML")
    parser.add_argument("--models", default="fusion,encoder,gnn", help="Models to validate")
    parser.add_argument("--mode", default="fusion_only", choices=["fusion_only", "full", "comparison"])
    parser.add_argument("--output", required=True, help="Output path for results")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compare-previous", action="store_true", default=True)
    parser.add_argument("--save-updated-metrics", action="store_true")
    parser.add_argument("--save-failures", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("\nIronCode2 - Model Validator")
    print("=" * 60)
    
    device = "cpu" if args.force_cpu else args.device
    model_list = [m.strip() for m in args.models.split(",")]
    
    validator = Validator(
        runs_dir=args.runs_dir,
        pipeline_cfg=args.pipeline_cfg,
        models=model_list,
        device=device,
        batch_size=args.batch_size,
        strict=args.strict
    )
    
    start_time = time.time()
    
    results = validator.validate(
        test_data=args.test_data,
        mode=args.mode,
        save_failures=args.save_failures,
        compare_previous=args.compare_previous
    )
    
    elapsed = time.time() - start_time
    
    validator.save_results(
        results,
        args.output,
        save_updated_metrics=args.save_updated_metrics
    )
    
    print(f"\nValidation Results:")
    print(f"  Time: {elapsed:.2f}s")
    
    if results["overall"]:
        for model_name, metrics in results["overall"].items():
            f1 = metrics.get("f1_macro", 0)
            acc = metrics.get("accuracy", 0)
            print(f"  {model_name.capitalize()}: F1={f1:.4f}, Acc={acc:.4f}")
    
    if results.get("comparison"):
        print(f"\nComparison with Previous:")
        for model_name, comp in results["comparison"].items():
            delta = comp["delta"]
            symbol = "+" if delta > 0 else ""
            status = "improved" if comp["improved"] else "worse"
            print(f"  {model_name.capitalize()}: {symbol}{delta:.4f} ({status})")
    
    print(f"\nResults saved to: {args.output}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())