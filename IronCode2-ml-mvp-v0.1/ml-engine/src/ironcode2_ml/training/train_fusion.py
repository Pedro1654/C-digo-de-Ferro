from __future__ import annotations
import os
import time
import json
import logging
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

logger = logging.getLogger(__name__)

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

from ..models.fusion import FusionModel, FusionConfig, WeightsConfig, MLPConfig

class FusionDataset(Dataset):
    
    def __init__(self, split_dir: str):
        self.split_dir = Path(split_dir)
        
        enc_path = self.split_dir / "encoder_probs.pt"
        gnn_path = self.split_dir / "gnn_probs.pt"
        labels_path = self.split_dir / "labels.pt"
        
        if not enc_path.exists():
            raise FileNotFoundError(f"encoder_probs.pt not found in {split_dir}")
        if not gnn_path.exists():
            raise FileNotFoundError(f"gnn_probs.pt not found in {split_dir}")
        if not labels_path.exists():
            raise FileNotFoundError(f"labels.pt not found in {split_dir}")
        
        self.enc_probs = torch.load(enc_path)
        self.gnn_probs = torch.load(gnn_path)
        self.labels = torch.load(labels_path)
        
        assert self.enc_probs.shape == self.gnn_probs.shape, "Encoder and GNN probs shape mismatch"
        assert self.enc_probs.shape[0] == self.labels.shape[0], "Probs and labels count mismatch"
        
        logger.info(f"Loaded {len(self)} samples from {split_dir}")
        logger.info(f"  Encoder probs: {self.enc_probs.shape}")
        logger.info(f"  GNN probs: {self.gnn_probs.shape}")
        logger.info(f"  Labels: {self.labels.shape}")
    
    def __len__(self):
        return self.labels.shape[0]
    
    def __getitem__(self, idx):
        return {
            "encoder_probs": self.enc_probs[idx],
            "gnn_probs": self.gnn_probs[idx],
            "label": self.labels[idx]
        }

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    class_counts = torch.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = total / (num_classes * class_counts.float())
    weights[class_counts == 0] = 0.0
    return weights

def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(labels)
    
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece.item()

class FusionTrainer:
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.mode = self.config["training"]["mode"]
        self.device = torch.device(self.config["training"].get("device", "cuda"))
        
        set_seed(self.config["training"].get("seed", 1337))
        
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        
        self.best_val_metric = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        
        self.history = {
            "train_loss": [],
            "train_f1": [],
            "val_loss": [],
            "val_f1": [],
            "learning_rates": []
        }
        
        self._setup_tracking()
    
    def _setup_tracking(self):
        if self.config["tracking"].get("wandb", False) and HAS_WANDB:
            try:
                wandb.init(project="ironcode2-fusion", config=self.config)
                logger.info("W&B tracking enabled")
            except Exception as e:
                logger.warning(f"W&B init failed: {e}")
        
        if self.config["tracking"].get("mlflow", False) and HAS_MLFLOW:
            try:
                mlflow.set_experiment("ironcode2-fusion")
                mlflow.start_run()
                mlflow.log_params(self._flatten_config(self.config))
                logger.info("MLflow tracking enabled")
            except Exception as e:
                logger.warning(f"MLflow init failed: {e}")
    
    def _flatten_config(self, d, parent_key='', sep='_'):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_config(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    def setup(self):
        self._load_data()
        
        if self.mode == "mlp":
            self._setup_mlp_training()
        elif self.mode == "grid_search":
            pass
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        logger.info("Fusion trainer setup complete")
    
    def _load_data(self):
        train_path = self.config["data"]["train_path"]
        val_path = self.config["data"]["val_path"]
        test_path = self.config["data"].get("test_path")
        
        train_ds = FusionDataset(train_path)
        val_ds = FusionDataset(val_path)
        
        batch_size = self.config["training"]["batch_size"]
        
        class_weights = compute_class_weights(
            train_ds.labels,
            train_ds.enc_probs.shape[1]
        )
        logger.info(f"Class weights: {class_weights.tolist()}")
        
        use_sampler = self.config["training"].get("use_weighted_sampler", False)
        
        if use_sampler:
            sample_weights = class_weights[train_ds.labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_ds),
                replacement=True
            )
            shuffle = False
        else:
            sampler = None
            shuffle = True
        
        self.train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=0
        )
        
        self.val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        if test_path and Path(test_path).exists():
            test_ds = FusionDataset(test_path)
            self.test_loader = DataLoader(
                test_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0
            )
        
        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")
        if self.test_loader:
            logger.info(f"Test batches: {len(self.test_loader)}")
    
    def _setup_mlp_training(self):
        num_classes = next(iter(self.train_loader))["encoder_probs"].shape[1]
        
        fusion_cfg = FusionConfig(
            type="mlp",
            num_classes=num_classes,
            use_meta_features=self.config["model"].get("use_meta_features", True)
        )
        
        fusion_cfg.mlp.hidden_dim = self.config["model"].get("mlp_hidden_dim", 64)
        fusion_cfg.mlp.dropout = self.config["model"].get("mlp_dropout", 0.2)
        
        self.model = FusionModel(fusion_cfg)
        self.model.to(self.device)
        
        train_ds = self.train_loader.dataset
        class_weights = compute_class_weights(train_ds.labels, num_classes)
        class_weights = class_weights.to(self.device)
        
        loss_type = self.config["loss"].get("type", "cross_entropy")
        
        if loss_type == "cross_entropy":
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        elif loss_type == "kl_div":
            self.criterion = None
        elif loss_type == "hybrid":
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        optimizer_type = self.config["optimizer"].get("type", "adamw")
        lr = self.config["training"]["learning_rate"]
        wd = self.config["training"]["weight_decay"]
        
        if optimizer_type == "adam":
            self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        else:
            self.optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        
        scheduler_type = self.config["scheduler"].get("type", "reduce_on_plateau")
        
        if scheduler_type == "reduce_on_plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                patience=self.config["scheduler"].get("patience", 3),
                factor=self.config["scheduler"].get("factor", 0.5),
                verbose=True
            )
        
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"MLP Fusion params: {total_params:,}")
    
    def train(self) -> Dict[str, Any]:
        if self.mode == "mlp":
            return self._train_mlp()
        elif self.mode == "grid_search":
            return self._grid_search()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
    
    def _train_mlp(self) -> Dict[str, Any]:
        logger.info("Starting MLP training...")
        
        epochs = self.config["training"]["epochs"]
        patience = self.config["training"]["early_stopping_patience"]
        log_every = self.config["tracking"]["log_every"]
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            train_metrics = self._train_epoch_mlp(epoch)
            val_metrics = self._validate_epoch_mlp(epoch)
            
            epoch_time = time.time() - epoch_start
            
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_f1"].append(train_metrics["f1_macro"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_f1"].append(val_metrics["f1_macro"])
            self.history["learning_rates"].append(self.optimizer.param_groups[0]['lr'])
            
            if (epoch + 1) % log_every == 0 or epoch == 0:
                logger.info(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Train F1: {train_metrics['f1_macro']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val F1: {val_metrics['f1_macro']:.4f} | "
                    f"Time: {epoch_time:.2f}s"
                )
            
            self._log_metrics(epoch, train_metrics, val_metrics)
            
            if self.scheduler:
                self.scheduler.step(val_metrics["f1_macro"])
            
            if val_metrics["f1_macro"] > self.best_val_metric:
                self.best_val_metric = val_metrics["f1_macro"]
                self.best_epoch = epoch
                self.patience_counter = 0
                
                self._save_checkpoint("best.pt", epoch, val_metrics)
                logger.info(f"Best model saved at epoch {epoch+1}")
            else:
                self.patience_counter += 1
            
            self._save_checkpoint("last.pt", epoch, val_metrics)
            
            if self.patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        logger.info(f"Training complete. Best epoch: {self.best_epoch+1}")
        
        self._save_metrics()
        
        if self.test_loader:
            test_metrics = self.evaluate()
            logger.info(f"Test F1: {test_metrics['f1_macro']:.4f}")
        
        baselines = self._compute_baselines()
        
        return {
            "best_epoch": self.best_epoch,
            "best_val_f1": self.best_val_metric,
            "history": self.history,
            "baselines": baselines
        }
    
    def _train_epoch_mlp(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        loss_type = self.config["loss"].get("type", "cross_entropy")
        kl_weight = self.config["loss"].get("kl_weight", 0.3)
        
        for batch in self.train_loader:
            enc_probs = batch["encoder_probs"].to(self.device)
            gnn_probs = batch["gnn_probs"].to(self.device)
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            
            output = self.model.fuse({
                "encoder": enc_probs,
                "gnn": gnn_probs
            })
            
            fused_probs = output["probs"]
            
            if loss_type == "cross_entropy":
                logits = torch.log(fused_probs + 1e-10)
                loss = self.criterion(logits, labels)
            elif loss_type == "kl_div":
                target_probs = (enc_probs + gnn_probs) / 2.0
                loss = F.kl_div(
                    torch.log(fused_probs + 1e-10),
                    target_probs,
                    reduction='batchmean'
                )
            elif loss_type == "hybrid":
                logits = torch.log(fused_probs + 1e-10)
                ce_loss = self.criterion(logits, labels)
                
                target_probs = (enc_probs + gnn_probs) / 2.0
                kl_loss = F.kl_div(
                    torch.log(fused_probs + 1e-10),
                    target_probs,
                    reduction='batchmean'
                )
                
                loss = (1 - kl_weight) * ce_loss + kl_weight * kl_loss
            else:
                logits = torch.log(fused_probs + 1e-10)
                loss = self.criterion(logits, labels)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            preds = output["labels"]
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.train_loader)
        
        _, _, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        
        return {
            "loss": avg_loss,
            "f1_macro": f1_macro
        }
    
    def _validate_epoch_mlp(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_fused_probs = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                enc_probs = batch["encoder_probs"].to(self.device)
                gnn_probs = batch["gnn_probs"].to(self.device)
                labels = batch["label"].to(self.device)
                
                output = self.model.fuse({
                    "encoder": enc_probs,
                    "gnn": gnn_probs
                })
                
                fused_probs = output["probs"]
                
                logits = torch.log(fused_probs + 1e-10)
                loss = F.cross_entropy(logits, labels)
                
                total_loss += loss.item()
                
                preds = output["labels"]
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_fused_probs.append(fused_probs.cpu())
        
        avg_loss = total_loss / len(self.val_loader)
        
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted
        }
    
    def _grid_search(self) -> Dict[str, Any]:
        logger.info("Starting grid search for best weights...")
        
        encoder_weights = self.config["grid_search"]["encoder_weights"]
        metric_name = self.config["grid_search"].get("metric", "f1_macro")
        
        best_weights = None
        best_metric = 0.0
        results = []
        
        for w_enc in encoder_weights:
            w_gnn = 1.0 - w_enc
            
            metrics = self._evaluate_weights(w_enc, w_gnn)
            
            results.append({
                "encoder_weight": w_enc,
                "gnn_weight": w_gnn,
                "val_f1_macro": metrics["f1_macro"],
                "val_accuracy": metrics["accuracy"]
            })
            
            logger.info(
                f"Weights [enc={w_enc:.2f}, gnn={w_gnn:.2f}] | "
                f"Val F1: {metrics['f1_macro']:.4f} | "
                f"Val Acc: {metrics['accuracy']:.4f}"
            )
            
            if metrics[metric_name] > best_metric:
                best_metric = metrics[metric_name]
                best_weights = {"encoder": w_enc, "gnn": w_gnn}
        
        logger.info(f"Best weights: {best_weights} with {metric_name}={best_metric:.4f}")
        
        self._save_best_weights(best_weights)
        
        baselines = self._compute_baselines()
        
        return {
            "best_weights": best_weights,
            "best_metric": best_metric,
            "all_results": results,
            "baselines": baselines
        }
    
    def _evaluate_weights(self, w_enc: float, w_gnn: float) -> Dict[str, float]:
        all_preds = []
        all_labels = []
        
        for batch in self.val_loader:
            enc_probs = batch["encoder_probs"]
            gnn_probs = batch["gnn_probs"]
            labels = batch["label"]
            
            fused_probs = w_enc * enc_probs + w_gnn * gnn_probs
            preds = torch.argmax(fused_probs, dim=1)
            
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        _, _, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted
        }
    
    def _compute_baselines(self) -> Dict[str, Dict[str, float]]:
        logger.info("Computing baseline comparisons...")
        
        baselines = {}
        
        baselines["encoder_only"] = self._evaluate_weights(1.0, 0.0)
        baselines["gnn_only"] = self._evaluate_weights(0.0, 1.0)
        baselines["uniform_0.5"] = self._evaluate_weights(0.5, 0.5)
        
        logger.info("Baseline Results:")
        for name, metrics in baselines.items():
            logger.info(f"  {name}: F1={metrics['f1_macro']:.4f}, Acc={metrics['accuracy']:.4f}")
        
        return baselines
    
    def evaluate(self) -> Dict[str, Any]:
        if not self.test_loader:
            raise ValueError("Test loader not available")
        
        logger.info("Evaluating on test set...")
        
        if self.mode == "mlp":
            return self._evaluate_mlp()
        elif self.mode == "grid_search":
            checkpoint_dir = Path(self.config["tracking"]["checkpoint_dir"])
            weights_path = checkpoint_dir / "best_weights.yaml"
            
            with open(weights_path, 'r') as f:
                weights = yaml.safe_load(f)
            
            return self._evaluate_weights_on_test(weights["encoder"], weights["gnn"])
        
        return {}
    
    def _evaluate_mlp(self) -> Dict[str, Any]:
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_enc_preds = []
        all_gnn_preds = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                enc_probs = batch["encoder_probs"].to(self.device)
                gnn_probs = batch["gnn_probs"].to(self.device)
                labels = batch["label"].to(self.device)
                
                output = self.model.fuse({
                    "encoder": enc_probs,
                    "gnn": gnn_probs
                })
                
                preds = output["labels"]
                
                enc_pred = torch.argmax(enc_probs, dim=1)
                gnn_pred = torch.argmax(gnn_probs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_enc_preds.extend(enc_pred.cpu().numpy())
                all_gnn_preds.extend(gnn_pred.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        cm = confusion_matrix(all_labels, all_preds)
        
        all_enc_preds = np.array(all_enc_preds)
        all_gnn_preds = np.array(all_gnn_preds)
        agreement = (all_enc_preds == all_gnn_preds)
        agreement_rate = agreement.mean()
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "confusion_matrix": cm.tolist(),
            "agreement_rate": float(agreement_rate)
        }
        
        logger.info(f"Test Results:")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  F1 Macro: {f1_macro:.4f}")
        logger.info(f"  F1 Weighted: {f1_weighted:.4f}")
        logger.info(f"  Agreement Rate: {agreement_rate:.4f}")
        
        return metrics
    
    def _evaluate_weights_on_test(self, w_enc: float, w_gnn: float) -> Dict[str, Any]:
        all_preds = []
        all_labels = []
        
        for batch in self.test_loader:
            enc_probs = batch["encoder_probs"]
            gnn_probs = batch["gnn_probs"]
            labels = batch["label"]
            
            fused_probs = w_enc * enc_probs + w_gnn * gnn_probs
            preds = torch.argmax(fused_probs, dim=1)
            
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())
        
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1_macro, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        _, _, f1_weighted, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        cm = confusion_matrix(all_labels, all_preds)
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "confusion_matrix": cm.tolist()
        }
        
        logger.info(f"Test Results (weights=[{w_enc:.2f}, {w_gnn:.2f}]):")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  F1 Macro: {f1_macro:.4f}")
        
        return metrics
    
    def _log_metrics(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        if self.config["tracking"].get("wandb", False) and HAS_WANDB:
            try:
                wandb.log({
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_f1": train_metrics["f1_macro"],
                    "val_loss": val_metrics["loss"],
                    "val_f1": val_metrics["f1_macro"],
                    "learning_rate": self.optimizer.param_groups[0]['lr']
                })
            except:
                pass
        
        if self.config["tracking"].get("mlflow", False) and HAS_MLFLOW:
            try:
                mlflow.log_metrics({
                    "train_loss": train_metrics["loss"],
                    "train_f1": train_metrics["f1_macro"],
                    "val_loss": val_metrics["loss"],
                    "val_f1": val_metrics["f1_macro"]
                }, step=epoch)
            except:
                pass
    
    def _save_checkpoint(self, filename: str, epoch: int, metrics: Dict):
        checkpoint_dir = Path(self.config["tracking"]["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / filename
        
        model_state = self.model.mlp.state_dict()
        
        checkpoint = {
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "epoch": epoch,
            "metrics": metrics,
            "config": self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
    
    def _save_best_weights(self, weights: Dict[str, float]):
        checkpoint_dir = Path(self.config["tracking"]["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        weights_path = checkpoint_dir / "best_weights.yaml"
        
        with open(weights_path, 'w') as f:
            yaml.dump(weights, f)
        
        logger.info(f"Best weights saved to {weights_path}")
    
    def _save_metrics(self):
        checkpoint_dir = Path(self.config["tracking"]["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        metrics_path = checkpoint_dir / "metrics.json"
        
        metrics = {
            "best_epoch": self.best_epoch,
            "best_val_f1": self.best_val_metric,
            "history": self.history
        }
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        config_path = checkpoint_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f)
        
        logger.info(f"Metrics saved to {metrics_path}")
    
    def cleanup(self):
        if self.config["tracking"].get("wandb", False) and HAS_WANDB:
            try:
                wandb.finish()
            except:
                pass
        
        if self.config["tracking"].get("mlflow", False) and HAS_MLFLOW:
            try:
                mlflow.end_run()
            except:
                pass
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Trainer cleanup complete")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fusion Trainer")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--mode", choices=["mlp", "grid_search"], help="Training mode")
    parser.add_argument("--evaluate-only", action="store_true", help="Only evaluate")
    parser.add_argument("--checkpoint", help="Checkpoint path for evaluation")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - Fusion Trainer")
    print("=" * 50)
    
    trainer = FusionTrainer(args.config)
    
    if args.mode:
        trainer.config["training"]["mode"] = args.mode
        trainer.mode = args.mode
    
    trainer.setup()
    
    if args.evaluate_only:
        if trainer.mode == "mlp" and args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=trainer.device)
            trainer.model.mlp.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded checkpoint from {args.checkpoint}")
        
        test_metrics = trainer.evaluate()
        
        print("\nTest Results:")
        for key, value in test_metrics.items():
            if key != "confusion_matrix":
                print(f"  {key}: {value:.4f}")
    else:
        results = trainer.train()
        
        print("\nTraining complete!")
        if trainer.mode == "mlp":
            print(f"Best epoch: {results['best_epoch']}")
            print(f"Best val F1: {results['best_val_f1']:.4f}")
        else:
            print(f"Best weights: {results['best_weights']}")
            print(f"Best metric: {results['best_metric']:.4f}")
    
    trainer.cleanup()
    
    print("\nDone!")