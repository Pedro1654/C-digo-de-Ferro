from __future__ import annotations
import os
import sys
import json
import shutil
import tarfile
import logging
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import argparse

import torch
import yaml

logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

LABEL_MAP = {
    0: "safe",
    1: "sql_injection",
    2: "xss",
    3: "lfi_lfd",
    4: "command_injection",
    5: "rfi",
    6: "code_injection"
}

class ModelExporter:
    
    def __init__(self, runs_dir: str, output_dir: str, version: str,
                 models: List[str], validate: bool = True, bundle: bool = True):
        self.runs_dir = Path(runs_dir)
        self.output_dir = Path(output_dir)
        self.version = version
        self.model_names = models
        self.validate_export = validate
        self.bundle = bundle
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.commit_hash = self._get_commit_hash()
        self.build_id = self._generate_build_id()
        
        self.checkpoints = {}
        self.configs = {}
        self.metrics = {}
        
        self._discover_artifacts()
    
    def _get_commit_hash(self) -> str:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()[:7]
        except Exception as e:
            logger.warning(f"Failed to get git commit hash: {e}")
            return "unknown"
    
    def _generate_build_id(self) -> str:
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        return f"build_{timestamp}_{self.commit_hash}"
    
    def _discover_artifacts(self):
        logger.info(f"Discovering artifacts in {self.runs_dir}...")
        
        for model_name in self.model_names:
            model_dir = self.runs_dir / model_name
            
            if not model_dir.exists():
                logger.warning(f"Model directory not found: {model_dir}")
                continue
            
            checkpoint_path = model_dir / "best.pt"
            if checkpoint_path.exists():
                self.checkpoints[model_name] = checkpoint_path
                logger.info(f"Found checkpoint: {model_name}")
            else:
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
            
            config_path = model_dir / "config.yaml"
            if config_path.exists():
                self.configs[model_name] = config_path
            
            metrics_path = model_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, 'r') as f:
                    self.metrics[model_name] = json.load(f)
    
    def _check_compatibility(self) -> bool:
        logger.info("Checking model compatibility...")
        
        if "encoder" in self.checkpoints and "gnn" in self.checkpoints:
            encoder_checkpoint = torch.load(self.checkpoints["encoder"], map_location="cpu")
            gnn_checkpoint = torch.load(self.checkpoints["gnn"], map_location="cpu")
            
            if "model_state_dict" in encoder_checkpoint:
                encoder_state = encoder_checkpoint["model_state_dict"]
            else:
                encoder_state = encoder_checkpoint
            
            if "model_state_dict" in gnn_checkpoint:
                gnn_state = gnn_checkpoint["model_state_dict"]
            else:
                gnn_state = gnn_checkpoint
        
        if "encoder" in self.metrics and "gnn" in self.metrics and "fusion" in self.metrics:
            enc_classes = len(self.metrics["encoder"].get("test_metrics", {}).get("by_class", {}))
            gnn_classes = len(self.metrics["gnn"].get("test_metrics", {}).get("by_class", {}))
            fusion_classes = len(self.metrics["fusion"].get("test_metrics", {}).get("by_class", {}))
            
            if enc_classes > 0 and gnn_classes > 0 and fusion_classes > 0:
                if not (enc_classes == gnn_classes == fusion_classes):
                    logger.error(f"Class mismatch: encoder={enc_classes}, gnn={gnn_classes}, fusion={fusion_classes}")
                    return False
                
                if fusion_classes != len(LABEL_MAP):
                    logger.warning(f"Classes ({fusion_classes}) != label_map size ({len(LABEL_MAP)})")
        
        logger.info("Compatibility checks passed")
        return True
    
    def _validate_model(self, model_path: Path, model_name: str) -> bool:
        logger.info(f"Validating {model_name}...")
        
        try:
            checkpoint = torch.load(model_path, map_location="cpu")
            
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint
            
            if not state_dict:
                logger.error(f"Empty state dict for {model_name}")
                return False
            
            total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
            logger.info(f"  Parameters: {total_params:,}")
            
            logger.info(f"  Validation passed for {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Validation failed for {model_name}: {e}")
            return False
    
    def _export_model_pt(self, model_name: str, export_dir: Path) -> Optional[Path]:
        checkpoint_path = self.checkpoints.get(model_name)
        
        if not checkpoint_path:
            logger.warning(f"No checkpoint found for {model_name}")
            return None
        
        output_filename = f"{model_name}_v{self.version}.pt"
        output_path = export_dir / output_filename
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint
            
            cpu_state_dict = {}
            for key, value in state_dict.items():
                if isinstance(value, torch.Tensor):
                    cpu_state_dict[key] = value.cpu()
                else:
                    cpu_state_dict[key] = value
            
            export_checkpoint = {
                "model_state_dict": cpu_state_dict,
                "version": self.version,
                "commit_hash": self.commit_hash,
                "exported_at": datetime.utcnow().isoformat() + "Z"
            }
            
            if model_name in self.metrics:
                export_checkpoint["metrics"] = self.metrics[model_name].get("test_metrics", {})
            
            torch.save(export_checkpoint, output_path)
            
            logger.info(f"Exported {model_name} to {output_path}")
            
            if self.validate_export:
                if not self._validate_model(output_path, model_name):
                    logger.error(f"Export validation failed for {model_name}")
                    return None
            
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to export {model_name}: {e}")
            return None
    
    def _generate_manifest(self, export_dir: Path, exported_models: Dict[str, Path]) -> Path:
        manifest = {
            "version": self.version,
            "build_id": self.build_id,
            "commit_hash": self.commit_hash,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "build_host": os.uname().nodename,
            "artifact_path": f"ironcode2_v{self.version}.tar.gz",
            "models": {},
            "label_map": LABEL_MAP,
            "system_requirements": {
                "python": ">=3.9",
                "torch": ">=2.0",
                "pytorch_geometric": ">=2.3",
                "transformers": ">=4.30"
            }
        }
        
        for model_name, model_path in exported_models.items():
            model_info = {
                "checkpoint": model_path.name,
                "config": f"{model_name}_config.yaml" if model_name in self.configs else None,
                "format": "pytorch",
            }
            
            if model_name in self.metrics:
                metrics = self.metrics[model_name].get("test_metrics", {})
                model_info["metrics"] = {
                    "accuracy": metrics.get("accuracy", 0),
                    "f1_macro": metrics.get("f1_macro", 0),
                    "f1_weighted": metrics.get("f1_weighted", 0)
                }
                
                checkpoint = torch.load(model_path, map_location="cpu")
                state_dict = checkpoint.get("model_state_dict", checkpoint)
                total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
                model_info["parameters"] = int(total_params)
            
            manifest["models"][model_name] = model_info
        
        if self.configs:
            pipeline_cfg = self.runs_dir.parent / "configs" / "pipeline.yaml"
            if pipeline_cfg.exists():
                manifest["pipeline_config"] = "pipeline.yaml"
        
        manifest_path = export_dir / "manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"Generated manifest: {manifest_path}")
        return manifest_path
    
    def _generate_metadata(self, export_dir: Path):
        metadata_dir = export_dir / "metadata"
        metadata_dir.mkdir(exist_ok=True)
        
        label_map_path = metadata_dir / "label_map.json"
        with open(label_map_path, 'w') as f:
            json.dump(LABEL_MAP, f, indent=2)
        
        aggregated_metrics = {}
        for model_name, metrics in self.metrics.items():
            aggregated_metrics[model_name] = metrics.get("test_metrics", {})
        
        metrics_path = metadata_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(aggregated_metrics, f, indent=2)
        
        requirements = [
            "torch>=2.0.0",
            "pytorch_geometric>=2.3.0",
            "transformers>=4.30.0",
            "numpy>=1.24.0",
            "scikit-learn>=1.3.0",
            "pyyaml>=6.0"
        ]
        
        requirements_path = metadata_dir / "requirements.txt"
        with open(requirements_path, 'w') as f:
            f.write('\n'.join(requirements))
        
        logger.info(f"Generated metadata in {metadata_dir}")
    
    def _generate_readme(self, export_dir: Path):
        readme_content = f"""# IronCode2 Model Export

Version: {self.version}
Build ID: {self.build_id}
Commit: {self.commit_hash}
Created: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}

## Models Included

"""
        
        for model_name in self.model_names:
            if model_name in self.metrics:
                metrics = self.metrics[model_name].get("test_metrics", {})
                f1 = metrics.get("f1_macro", 0)
                acc = metrics.get("accuracy", 0)
                readme_content += f"- **{model_name.capitalize()}**: F1={f1:.4f}, Accuracy={acc:.4f}\n"
        
        readme_content += """
## Installation
```bash
pip install -r metadata/requirements.txt
```

## Usage
```python
import torch
model = torch.load("models/fusion_v{version}.pt")
```

## Files

- `manifest.json` - Model metadata and configuration
- `models/` - Exported model checkpoints
- `configs/` - Model and pipeline configurations
- `metadata/` - Additional metadata (metrics, label map, requirements)

## License

MIT License
"""
        
        readme_path = export_dir / "README.md"
        with open(readme_path, 'w') as f:
            f.write(readme_content)
        
        logger.info(f"Generated README: {readme_path}")
    
    def _generate_test_script(self, export_dir: Path):
        test_script = f"""import sys
import torch
from pathlib import Path

def test_model(model_path):
    print(f"Testing {{model_path.name}}...")
    
    try:
        checkpoint = torch.load(model_path, map_location="cpu")
        
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        
        total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
        
        print(f"  [OK] Model loaded successfully")
        print(f"  Parameters: {{total_params:,}}")
        
        if "version" in checkpoint:
            print(f"  Version: {{checkpoint['version']}}")
        if "metrics" in checkpoint:
            metrics = checkpoint["metrics"]
            if "f1_macro" in metrics:
                print(f"  F1 Score: {{metrics['f1_macro']:.4f}}")
        
        return True
        
    except Exception as e:
        print(f"  [ERROR] Failed to load model: {{e}}")
        return False

def main():
    models_dir = Path(__file__).parent / "models"
    
    if not models_dir.exists():
        print("Models directory not found")
        return 1
    
    model_files = list(models_dir.glob("*.pt"))
    
    if not model_files:
        print("No model files found")
        return 1
    
    print(f"Found {{len(model_files)}} models\\n")
    
    all_passed = True
    
    for model_path in model_files:
        if not test_model(model_path):
            all_passed = False
        print()
    
    if all_passed:
        print("All models passed validation")
        return 0
    else:
        print("Some models failed validation")
        return 1

if __name__ == "__main__":
    sys.exit(main())
"""
        
        test_script_path = export_dir / "test_models.py"
        with open(test_script_path, 'w') as f:
            f.write(test_script)
        
        logger.info(f"Generated test script: {test_script_path}")
    
    def _copy_configs(self, export_dir: Path):
        if not self.configs:
            return
        
        configs_dir = export_dir / "configs"
        configs_dir.mkdir(exist_ok=True)
        
        for model_name, config_path in self.configs.items():
            dest_path = configs_dir / f"{model_name}_config.yaml"
            shutil.copy2(config_path, dest_path)
            logger.info(f"Copied config: {model_name}")
        
        pipeline_cfg = self.runs_dir.parent / "configs" / "pipeline.yaml"
        if pipeline_cfg.exists():
            shutil.copy2(pipeline_cfg, configs_dir / "pipeline.yaml")
            logger.info("Copied pipeline config")
    
    def _create_tarball(self, export_dir: Path) -> Path:
        tarball_name = f"ironcode2_v{self.version}.tar.gz"
        tarball_path = self.output_dir / tarball_name
        
        with tarfile.open(tarball_path, "w:gz") as tar:
            tar.add(export_dir, arcname=f"ironcode2_v{self.version}")
        
        logger.info(f"Created tarball: {tarball_path}")
        return tarball_path
    
    def export(self) -> Dict[str, Any]:
        logger.info(f"Starting export for version {self.version}...")
        
        if not self._check_compatibility():
            logger.error("Compatibility check failed")
            return {"success": False, "error": "Compatibility check failed"}
        
        temp_dir = self.output_dir / f"ironcode2_v{self.version}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        models_dir = temp_dir / "models"
        models_dir.mkdir(exist_ok=True)
        
        exported_models = {}
        
        for model_name in self.model_names:
            model_path = self._export_model_pt(model_name, models_dir)
            
            if model_path:
                exported_models[model_name] = model_path
        
        if not exported_models:
            logger.error("No models were successfully exported")
            return {"success": False, "error": "No models exported"}
        
        manifest_path = self._generate_manifest(temp_dir, exported_models)
        
        self._generate_metadata(temp_dir)
        
        self._copy_configs(temp_dir)
        
        self._generate_readme(temp_dir)
        
        self._generate_test_script(temp_dir)
        
        tarball_path = None
        if self.bundle:
            tarball_path = self._create_tarball(temp_dir)
        
        result = {
            "success": True,
            "version": self.version,
            "build_id": self.build_id,
            "commit_hash": self.commit_hash,
            "export_dir": str(temp_dir),
            "manifest": str(manifest_path),
            "models": {name: str(path) for name, path in exported_models.items()},
            "tarball": str(tarball_path) if tarball_path else None
        }
        
        result_path = self.output_dir / f"export_result_v{self.version}.json"
        with open(result_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        logger.info(f"Export complete: {result_path}")
        
        return result

def main():
    parser = argparse.ArgumentParser(description="IronCode2 Model Exporter")
    parser.add_argument("--runs-dir", required=True, help="Directory containing model runs")
    parser.add_argument("--output", required=True, help="Output directory for exports")
    parser.add_argument("--version", required=True, help="Version string (e.g., 1.0.0)")
    parser.add_argument("--models", default="fusion,encoder,gnn", help="Models to export")
    parser.add_argument("--format", default="pt,json,tar.gz", help="Export formats")
    parser.add_argument("--validate", action="store_true", default=True, help="Validate exports")
    parser.add_argument("--bundle", action="store_true", default=True, help="Create tarball")
    parser.add_argument("--no-validate", dest="validate", action="store_false")
    parser.add_argument("--no-bundle", dest="bundle", action="store_false")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("\nIronCode2 - Model Exporter")
    print("=" * 60)
    print(f"Version: {args.version}")
    print(f"Output: {args.output}\n")
    
    model_list = [m.strip() for m in args.models.split(",")]
    
    exporter = ModelExporter(
        runs_dir=args.runs_dir,
        output_dir=args.output,
        version=args.version,
        models=model_list,
        validate=args.validate,
        bundle=args.bundle
    )
    
    result = exporter.export()
    
    if result["success"]:
        print("\nExport successful!")
        print(f"  Version: {result['version']}")
        print(f"  Build ID: {result['build_id']}")
        print(f"  Models: {', '.join(result['models'].keys())}")
        
        if result.get("tarball"):
            print(f"  Tarball: {result['tarball']}")
        
        return 0
    else:
        print(f"\nExport failed: {result.get('error', 'Unknown error')}")
        return 1

if __name__ == "__main__":
    sys.exit(main())