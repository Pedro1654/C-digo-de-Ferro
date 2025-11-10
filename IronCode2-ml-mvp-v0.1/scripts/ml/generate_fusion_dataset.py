from __future__ import annotations
import os
import sys
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import Counter
import argparse

import torch
import torch.nn.functional as F
import yaml

logger = logging.getLogger(__name__)

try:
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml-engine" / "src"))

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

def compute_cache_key(file_path: str, pipeline_cfg: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(file_path.encode())
    hasher.update(Path(file_path).read_bytes() if Path(file_path).exists() else b"")
    hasher.update(pipeline_cfg.encode())
    return hasher.hexdigest()[:16]

def load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    manifest_file = Path(manifest_path)
    
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    
    if manifest_file.suffix == ".json":
        with open(manifest_file, 'r') as f:
            data = json.load(f)
    elif manifest_file.suffix == ".csv":
        import csv
        with open(manifest_file, 'r') as f:
            reader = csv.DictReader(f)
            data = list(reader)
            
            for item in data:
                item["label"] = int(item["label"])
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_file.suffix}")
    
    logger.info(f"Loaded {len(data)} entries from manifest")
    return data

def read_file_safe(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding='latin-1', errors='ignore')
        except Exception as e:
            logger.warning(f"Failed to read {path}: {e}")
            return None

def verify_dataset(split_dir: Path, num_classes: int = 7):
    logger.info(f"Verifying {split_dir}...")
    
    enc_probs_path = split_dir / "encoder_probs.pt"
    enc_logits_path = split_dir / "encoder_logits.pt"
    gnn_probs_path = split_dir / "gnn_probs.pt"
    gnn_logits_path = split_dir / "gnn_logits.pt"
    labels_path = split_dir / "labels.pt"
    meta_path = split_dir / "meta.json"
    
    assert enc_probs_path.exists(), f"Missing encoder_probs.pt"
    assert gnn_probs_path.exists(), f"Missing gnn_probs.pt"
    assert labels_path.exists(), f"Missing labels.pt"
    assert meta_path.exists(), f"Missing meta.json"
    
    enc_probs = torch.load(enc_probs_path)
    enc_logits = torch.load(enc_logits_path) if enc_logits_path.exists() else None
    gnn_probs = torch.load(gnn_probs_path)
    gnn_logits = torch.load(gnn_logits_path) if gnn_logits_path.exists() else None
    labels = torch.load(labels_path)
    
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    
    assert enc_probs.shape == gnn_probs.shape, "Encoder and GNN probs shape mismatch"
    assert enc_probs.shape[0] == labels.shape[0], "Probs and labels count mismatch"
    assert enc_probs.shape[1] == num_classes, f"Expected {num_classes} classes"
    assert labels.max().item() < num_classes, "Label out of range"
    assert labels.min().item() >= 0, "Negative label found"
    assert len(meta) == labels.shape[0], "Metadata count mismatch"
    
    if enc_logits is not None:
        assert enc_logits.shape == enc_probs.shape, "Logits shape mismatch"
    
    if gnn_logits is not None:
        assert gnn_logits.shape == gnn_probs.shape, "Logits shape mismatch"
    
    logger.info(f"✓ {split_dir.name} validated: {labels.shape[0]} samples")

def print_statistics(splits_data: Dict[str, Dict[str, Any]]):
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    
    total_samples = sum(data["labels"].shape[0] for data in splits_data.values())
    
    print(f"\nTotal samples: {total_samples}")
    for split, data in splits_data.items():
        print(f"  {split.capitalize()}: {data['labels'].shape[0]}")
    
    for split, data in splits_data.items():
        labels = data["labels"]
        label_counts = Counter(labels.tolist())
        
        print(f"\nClass distribution ({split}):")
        for label_id in sorted(label_counts.keys()):
            count = label_counts[label_id]
            pct = count / len(labels) * 100
            vuln_name = VULN_MAP.get(label_id, "unknown")
            print(f"  {vuln_name:20s}: {count:6d} ({pct:5.1f}%)")

class FusionDatasetGenerator:
    
    def __init__(self, pipeline_cfg: str, cache_dir: Optional[str] = ".cache/fusion",
                 batch_size: int = 16, workers: int = 4, device: str = "auto",
                 overwrite: bool = False):
        self.pipeline_cfg = pipeline_cfg
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self.workers = workers
        self.device = device
        self.overwrite = overwrite
        
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        with open(pipeline_cfg, 'r') as f:
            cfg = yaml.safe_load(f)
        
        logger.info("Loading pipeline...")
        self.pipeline = load_pipeline(cfg, device=self.device)
        
        processor_cfg = BatchProcessorConfig(
            batch_size=batch_size,
            max_tokens=1024,
            device=self.device,
            warmup=True,
            prefetch=True,
            dynamic_batch_size=True
        )
        
        self.processor = BatchProcessor(self.pipeline, processor_cfg)
        
        logger.info("Pipeline and processor ready")
    
    def _get_cache_path(self, file_path: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        
        cache_key = compute_cache_key(file_path, self.pipeline_cfg)
        return self.cache_dir / f"{cache_key}.pt"
    
    def _load_from_cache(self, file_path: str) -> Optional[Dict[str, Any]]:
        if self.overwrite:
            return None
        
        cache_path = self._get_cache_path(file_path)
        
        if cache_path and cache_path.exists():
            try:
                cached = torch.load(cache_path)
                logger.debug(f"Cache hit: {file_path}")
                return cached
            except Exception as e:
                logger.warning(f"Cache load failed: {e}")
        
        return None
    
    def _save_to_cache(self, file_path: str, data: Dict[str, Any]):
        if not self.cache_dir:
            return
        
        cache_path = self._get_cache_path(file_path)
        
        try:
            torch.save(data, cache_path)
            logger.debug(f"Cached: {file_path}")
        except Exception as e:
            logger.warning(f"Cache save failed: {e}")
    
    def process_file(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        file_path = entry["file"]
        label = entry["label"]
        vuln_type = entry["type"]
        split = entry["split"]
        
        file_obj = Path(file_path)
        
        if not file_obj.exists():
            logger.warning(f"File not found: {file_path}")
            return []
        
        cached = self._load_from_cache(file_path)
        if cached:
            return cached
        
        code = read_file_safe(file_obj)
        if code is None:
            return []
        
        chunks = self.processor.chunk_code(code, file_path)
        
        samples = []
        
        for chunk in chunks:
            try:
                result = self.pipeline.analyze_code(chunk["text"], meta=chunk)
                
                model_meta = result.get("model_meta", {})
                
                enc_meta = model_meta.get("encoder", {})
                gnn_meta = model_meta.get("gnn", {})
                
                enc_probs = enc_meta.get("probs")
                enc_logits = enc_meta.get("logits")
                gnn_probs = gnn_meta.get("probs")
                gnn_logits = gnn_meta.get("logits")
                
                if enc_probs is None or gnn_probs is None:
                    logger.warning(f"Missing probs in chunk {chunk['chunk_id']} of {file_path}")
                    continue
                
                if isinstance(enc_probs, list):
                    enc_probs = torch.tensor(enc_probs)
                if isinstance(gnn_probs, list):
                    gnn_probs = torch.tensor(gnn_probs)
                
                if enc_logits is not None and isinstance(enc_logits, list):
                    enc_logits = torch.tensor(enc_logits)
                if gnn_logits is not None and isinstance(gnn_logits, list):
                    gnn_logits = torch.tensor(gnn_logits)
                
                if not torch.allclose(enc_probs.sum(), torch.tensor(1.0), atol=1e-3):
                    if enc_logits is not None:
                        enc_probs = F.softmax(enc_logits, dim=0)
                    else:
                        enc_probs = enc_probs / enc_probs.sum()
                
                if not torch.allclose(gnn_probs.sum(), torch.tensor(1.0), atol=1e-3):
                    if gnn_logits is not None:
                        gnn_probs = F.softmax(gnn_logits, dim=0)
                    else:
                        gnn_probs = gnn_probs / gnn_probs.sum()
                
                sample = {
                    "encoder_probs": enc_probs,
                    "encoder_logits": enc_logits,
                    "gnn_probs": gnn_probs,
                    "gnn_logits": gnn_logits,
                    "label": label,
                    "meta": {
                        "file": file_path,
                        "chunk_id": chunk["chunk_id"],
                        "vuln_type": vuln_type,
                        "split": split,
                        "start_line": chunk.get("start_line", 0),
                        "end_line": chunk.get("end_line", 0)
                    }
                }
                
                samples.append(sample)
                
            except Exception as e:
                logger.error(f"Failed to process chunk {chunk['chunk_id']} of {file_path}: {e}")
                continue
        
        if samples:
            self._save_to_cache(file_path, samples)
        
        return samples
    
    def generate(self, manifest: List[Dict[str, Any]], output_dir: str):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        splits = {}
        for entry in manifest:
            split = entry["split"]
            if split not in splits:
                splits[split] = []
            splits[split].append(entry)
        
        logger.info(f"Found splits: {list(splits.keys())}")
        
        splits_data = {}
        errors = []
        
        for split_name, entries in splits.items():
            logger.info(f"\nProcessing {split_name} split ({len(entries)} files)...")
            
            all_encoder_probs = []
            all_encoder_logits = []
            all_gnn_probs = []
            all_gnn_logits = []
            all_labels = []
            all_meta = []
            
            sample_id = 0
            
            if HAS_RICH:
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn()
                ) as progress:
                    task = progress.add_task(f"Processing {split_name}...", total=len(entries))
                    
                    for entry in entries:
                        try:
                            samples = self.process_file(entry)
                            
                            for sample in samples:
                                all_encoder_probs.append(sample["encoder_probs"])
                                all_encoder_logits.append(sample["encoder_logits"])
                                all_gnn_probs.append(sample["gnn_probs"])
                                all_gnn_logits.append(sample["gnn_logits"])
                                all_labels.append(sample["label"])
                                
                                meta = sample["meta"].copy()
                                meta["sample_id"] = sample_id
                                all_meta.append(meta)
                                
                                sample_id += 1
                            
                        except Exception as e:
                            logger.error(f"Error processing {entry['file']}: {e}")
                            errors.append({
                                "file": entry["file"],
                                "error": str(e),
                                "split": split_name
                            })
                        
                        progress.update(task, advance=1)
            else:
                for i, entry in enumerate(entries, 1):
                    print(f"[{i}/{len(entries)}] Processing {entry['file']}...")
                    
                    try:
                        samples = self.process_file(entry)
                        
                        for sample in samples:
                            all_encoder_probs.append(sample["encoder_probs"])
                            all_encoder_logits.append(sample["encoder_logits"])
                            all_gnn_probs.append(sample["gnn_probs"])
                            all_gnn_logits.append(sample["gnn_logits"])
                            all_labels.append(sample["label"])
                            
                            meta = sample["meta"].copy()
                            meta["sample_id"] = sample_id
                            all_meta.append(meta)
                            
                            sample_id += 1
                        
                    except Exception as e:
                        logger.error(f"Error processing {entry['file']}: {e}")
                        errors.append({
                            "file": entry["file"],
                            "error": str(e),
                            "split": split_name
                        })
            
            if not all_encoder_probs:
                logger.warning(f"No samples generated for {split_name} split")
                continue
            
            encoder_probs = torch.stack(all_encoder_probs)
            gnn_probs = torch.stack(all_gnn_probs)
            labels = torch.tensor(all_labels, dtype=torch.long)
            
            encoder_logits = None
            if all(l is not None for l in all_encoder_logits):
                encoder_logits = torch.stack(all_encoder_logits)
            
            gnn_logits = None
            if all(l is not None for l in all_gnn_logits):
                gnn_logits = torch.stack(all_gnn_logits)
            
            split_dir = output_path / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            torch.save(encoder_probs, split_dir / "encoder_probs.pt")
            torch.save(gnn_probs, split_dir / "gnn_probs.pt")
            torch.save(labels, split_dir / "labels.pt")
            
            if encoder_logits is not None:
                torch.save(encoder_logits, split_dir / "encoder_logits.pt")
            if gnn_logits is not None:
                torch.save(gnn_logits, split_dir / "gnn_logits.pt")
            
            with open(split_dir / "meta.json", 'w') as f:
                json.dump(all_meta, f, indent=2)
            
            splits_data[split_name] = {
                "encoder_probs": encoder_probs,
                "gnn_probs": gnn_probs,
                "labels": labels,
                "meta": all_meta
            }
            
            logger.info(f"Saved {len(labels)} samples to {split_dir}")
        
        if errors:
            errors_file = output_path / "errors.json"
            with open(errors_file, 'w') as f:
                json.dump(errors, f, indent=2)
            logger.warning(f"Saved {len(errors)} errors to {errors_file}")
        
        for split_name in splits_data.keys():
            verify_dataset(output_path / split_name)
        
        print_statistics(splits_data)
        
        self.processor.cleanup()
        
        return splits_data

def main():
    parser = argparse.ArgumentParser(description="Generate Fusion Dataset")
    parser.add_argument("--manifest", required=True, help="Path to manifest JSON/CSV")
    parser.add_argument("--pipeline-cfg", required=True, help="Pipeline config YAML")
    parser.add_argument("--output", default="data/fusion/", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--device", default="auto", help="Device (auto/cuda/cpu)")
    parser.add_argument("--format", default="aggregated", choices=["aggregated", "individual"])
    parser.add_argument("--overwrite", action="store_true", help="Overwrite cache")
    parser.add_argument("--no-cache", action="store_true", help="Disable cache")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format='%(levelname)s: %(message)s'
    )
    
    device = "cpu" if args.force_cpu else args.device
    cache_dir = None if args.no_cache else ".cache/fusion"
    
    print("\nIronCode2 - Fusion Dataset Generator")
    print("=" * 60)
    
    manifest = load_manifest(args.manifest)
    
    generator = FusionDatasetGenerator(
        pipeline_cfg=args.pipeline_cfg,
        cache_dir=cache_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        device=device,
        overwrite=args.overwrite
    )
    
    start_time = time.time()
    
    splits_data = generator.generate(manifest, args.output)
    
    elapsed = time.time() - start_time
    
    print(f"\nGeneration complete in {elapsed:.2f}s")
    print(f"Output saved to: {args.output}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())