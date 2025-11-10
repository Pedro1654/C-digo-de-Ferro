from __future__ import annotations
import os
import time
import logging
import traceback
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

import yaml
import torch
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class FusionConfig:
    type: str = "weighted"
    encoder_weight: float = 0.6
    threshold: float = 0.60
    min_explain_score: float = 0.6

@dataclass
class PipelineConfig:
    encoder_cfg: Optional[str] = None
    graph_cfg: Optional[str] = None
    gen_cfg: Optional[str] = None
    emb_cfg: Optional[str] = None
    fusion_cfg: Optional[Dict[str, Any]] = None
    device: Optional[str] = None
    max_chunk_len: int = 1536
    chunk_stride: Optional[int] = None
    batch_size: int = 8
    snippet_max_chars: int = 400

class PipelineException(Exception):
    pass

class ModelLoadError(PipelineException):
    pass

class AnalysisError(PipelineException):
    pass

def _load_yaml(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    
    path_obj = Path(path)
    
    if not path_obj.is_absolute():
        repo_root = Path(__file__).parent.parent.parent.parent
        path_obj = repo_root / path
    
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path_obj}")
    
    with open(path_obj, 'r') as f:
        return yaml.safe_load(f) or {}

def _get_repo_root() -> Path:
    return Path(__file__).parent.parent.parent.parent

def chunk_code(code: str, tokenizer=None, max_len: int = 1536, 
               stride: Optional[int] = None) -> List[Dict[str, Any]]:
    if not code or not code.strip():
        return []
    
    if stride is None:
        stride = max_len
    
    if tokenizer:
        try:
            encoded = tokenizer.encode(code, add_special_tokens=False)
            
            if len(encoded) <= max_len:
                return [{
                    "id": 0,
                    "text": code,
                    "start_line": 1,
                    "end_line": code.count('\n') + 1,
                    "token_count": len(encoded)
                }]
            
            chunks = []
            lines = code.split('\n')
            
            for i in range(0, len(encoded), stride):
                chunk_tokens = encoded[i:i + max_len]
                chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                
                start_line = 1 + code[:code.find(chunk_text)].count('\n') if chunk_text in code else 1
                end_line = start_line + chunk_text.count('\n')
                
                chunks.append({
                    "id": len(chunks),
                    "text": chunk_text,
                    "start_line": start_line,
                    "end_line": end_line,
                    "token_count": len(chunk_tokens)
                })
            
            return chunks
            
        except Exception as e:
            logger.warning(f"Tokenizer-based chunking failed: {e}, falling back to line-based")
    
    lines = code.split('\n')
    avg_chars_per_line = len(code) / max(len(lines), 1)
    lines_per_chunk = max(int(max_len / max(avg_chars_per_line, 1)), 10)
    stride_lines = max(int(stride / max(avg_chars_per_line, 1)), lines_per_chunk)
    
    chunks = []
    for i in range(0, len(lines), stride_lines):
        chunk_lines = lines[i:i + lines_per_chunk]
        chunk_text = '\n'.join(chunk_lines)
        
        chunks.append({
            "id": len(chunks),
            "text": chunk_text,
            "start_line": i + 1,
            "end_line": min(i + lines_per_chunk, len(lines)),
            "token_count": len(chunk_text)
        })
    
    return chunks

def uniform_probs(num_classes: int = 2) -> np.ndarray:
    return np.ones(num_classes) / num_classes

def fuse_probs(enc_probs: np.ndarray, gnn_probs: np.ndarray, 
               fusion_cfg: FusionConfig) -> np.ndarray:
    if fusion_cfg.type == "weighted":
        w_enc = fusion_cfg.encoder_weight
        w_gnn = 1.0 - w_enc
        
        fused = w_enc * enc_probs + w_gnn * gnn_probs
        return fused
    
    return (enc_probs + gnn_probs) / 2.0

def make_explanation_prompt(finding: Dict[str, Any]) -> str:
    snippet = finding.get("snippet", "")
    label = finding.get("label", 0)
    
    vuln_map = {
        0: "safe code",
        1: "SQL Injection",
        2: "XSS",
        3: "LFI/LFD",
        4: "Command Injection"
    }
    
    vuln_type = vuln_map.get(label, "vulnerability")
    
    prompt = f"Explain why this PHP code has {vuln_type}:\n\n{snippet}\n\nExplanation:"
    return prompt

class Pipeline:
    
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.encoder = None
        self.gnn = None
        self.generator = None
        self.embedder = None
        self.fusion_cfg = None
        self._initialized = False
        self._metrics = {
            "total_analyses": 0,
            "total_chunks": 0,
            "total_findings": 0,
            "model_timings": {
                "encoder": 0.0,
                "gnn": 0.0,
                "generator": 0.0,
                "embedder": 0.0
            }
        }
    
    def load(self, models_cfg: Dict[str, str], device: str = None):
        try:
            logger.info("Loading pipeline models...")
            
            if device:
                self.config.device = device
            elif self.config.device is None:
                self.config.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            fusion_data = models_cfg.get("fusion_cfg") or self.config.fusion_cfg
            if isinstance(fusion_data, str):
                fusion_data = _load_yaml(fusion_data).get("fusion", {})
            elif fusion_data is None:
                fusion_data = {}
            
            self.fusion_cfg = FusionConfig(**fusion_data)
            
            self._load_encoder(models_cfg.get("encoder_cfg"))
            self._load_gnn(models_cfg.get("graph_cfg"))
            self._load_generator(models_cfg.get("gen_cfg"))
            self._load_embedder(models_cfg.get("emb_cfg"))
            
            self._initialized = True
            logger.info("Pipeline loaded successfully")
            
        except Exception as e:
            logger.error(f"Pipeline loading failed: {e}")
            logger.debug(traceback.format_exc())
            raise ModelLoadError(f"Failed to load pipeline: {str(e)}") from e
    
    def _load_encoder(self, cfg_path: Optional[str]):
        if not cfg_path:
            logger.warning("No encoder config provided, skipping encoder")
            return
        
        try:
            from ..models.registry import REGISTRY
            
            cfg = _load_yaml(cfg_path)
            kind = cfg.get("kind", "classify/codet5")
            
            if kind not in REGISTRY:
                logger.warning(f"Encoder kind '{kind}' not in registry, skipping")
                return
            
            encoder_cls = REGISTRY[kind]
            self.encoder = encoder_cls()
            
            load_params = {k: v for k, v in cfg.items() if k != "kind"}
            load_params["device"] = self.config.device
            
            self.encoder.load(**load_params)
            logger.info(f"Encoder loaded: {kind}")
            
        except Exception as e:
            logger.warning(f"Failed to load encoder: {e}, will use fallback")
            self.encoder = None
    
    def _load_gnn(self, cfg_path: Optional[str]):
        if not cfg_path:
            logger.warning("No GNN config provided, skipping GNN")
            return
        
        try:
            from ..models.registry import REGISTRY
            
            cfg = _load_yaml(cfg_path)
            kind = cfg.get("kind", "gnn/gat")
            
            if kind not in REGISTRY:
                logger.warning(f"GNN kind '{kind}' not in registry, skipping")
                return
            
            gnn_cls = REGISTRY[kind]
            self.gnn = gnn_cls()
            
            load_params = {k: v for k, v in cfg.items() if k != "kind"}
            load_params["device"] = self.config.device
            
            self.gnn.load(**load_params)
            logger.info(f"GNN loaded: {kind}")
            
        except Exception as e:
            logger.warning(f"Failed to load GNN: {e}, will use fallback")
            self.gnn = None
    
    def _load_generator(self, cfg_path: Optional[str]):
        if not cfg_path:
            logger.warning("No generator config provided, skipping generator")
            return
        
        try:
            from ..models.registry import REGISTRY
            
            cfg = _load_yaml(cfg_path)
            kind = cfg.get("kind", "gen/starcoder")
            
            if kind not in REGISTRY:
                logger.warning(f"Generator kind '{kind}' not in registry, skipping")
                return
            
            gen_cls = REGISTRY[kind]
            self.generator = gen_cls()
            
            load_params = {k: v for k, v in cfg.items() if k != "kind"}
            load_params["device"] = self.config.device
            
            self.generator.load(**load_params)
            logger.info(f"Generator loaded: {kind}")
            
        except Exception as e:
            logger.warning(f"Failed to load generator: {e}, explanations will be empty")
            self.generator = None
    
    def _load_embedder(self, cfg_path: Optional[str]):
        if not cfg_path:
            logger.info("No embedder config provided, skipping embedder")
            return
        
        try:
            from ..models.registry import REGISTRY
            
            cfg = _load_yaml(cfg_path)
            kind = cfg.get("kind", "embed/jina")
            
            if kind not in REGISTRY:
                logger.warning(f"Embedder kind '{kind}' not in registry, skipping")
                return
            
            emb_cls = REGISTRY[kind]
            self.embedder = emb_cls()
            
            load_params = {k: v for k, v in cfg.items() if k != "kind"}
            load_params["device"] = self.config.device
            
            self.embedder.load(**load_params)
            logger.info(f"Embedder loaded: {kind}")
            
        except Exception as e:
            logger.warning(f"Failed to load embedder: {e}, skipping embedder")
            self.embedder = None
    
    def analyze_code(self, code: str, meta: Dict[str, Any] = None) -> Dict[str, Any]:
        if not self._initialized:
            raise RuntimeError("Pipeline not initialized. Call .load() first.")
        
        self._metrics["total_analyses"] += 1
        
        start_time = time.perf_counter()
        
        meta = meta or {}
        
        try:
            chunks = self._create_chunks(code)
            
            if not chunks:
                return {
                    "summary": {
                        "n_chunks": 0,
                        "n_findings": 0,
                        "analysis_time_ms": 0
                    },
                    "findings": [],
                    "model_meta": self._get_model_meta()
                }
            
            self._metrics["total_chunks"] += len(chunks)
            
            enc_outputs = self._run_encoder(chunks)
            gnn_outputs = self._run_gnn(code, len(chunks))
            
            findings = self._build_findings(chunks, enc_outputs, gnn_outputs, meta)
            
            if findings and self.generator:
                findings = self._add_explanations(findings)
            
            self._metrics["total_findings"] += len(findings)
            
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            
            return {
                "summary": {
                    "n_chunks": len(chunks),
                    "n_findings": len(findings),
                    "analysis_time_ms": elapsed_ms
                },
                "findings": findings,
                "model_meta": self._get_model_meta()
            }
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            logger.debug(traceback.format_exc())
            raise AnalysisError(f"Code analysis failed: {str(e)}") from e
    
    def _create_chunks(self, code: str) -> List[Dict[str, Any]]:
        tokenizer = None
        if self.encoder and hasattr(self.encoder, 'tok'):
            tokenizer = self.encoder.tok
        
        return chunk_code(
            code,
            tokenizer=tokenizer,
            max_len=self.config.max_chunk_len,
            stride=self.config.chunk_stride
        )
    
    def _run_encoder(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.encoder:
            logger.debug("No encoder available, using uniform probs")
            return [{"probs": uniform_probs(), "label": 0, "score": 0.5} for _ in chunks]
        
        start = time.perf_counter()
        
        try:
            chunk_texts = [c["text"] for c in chunks]
            
            results = []
            for i in range(0, len(chunk_texts), self.config.batch_size):
                batch = chunk_texts[i:i + self.config.batch_size]
                batch_results = self.encoder.classify(batch)
                results.extend(batch_results)
            
            self._metrics["model_timings"]["encoder"] += (time.perf_counter() - start) * 1000
            
            return results
            
        except Exception as e:
            logger.warning(f"Encoder failed: {e}, using fallback")
            self._metrics["model_timings"]["encoder"] += (time.perf_counter() - start) * 1000
            return [{"probs": uniform_probs(), "label": 0, "score": 0.5} for _ in chunks]
    
    def _run_gnn(self, code: str, num_chunks: int) -> List[Dict[str, Any]]:
        if not self.gnn:
            logger.debug("No GNN available, using uniform probs")
            return [{"probs": uniform_probs(), "label": 0, "score": 0.5} for _ in range(num_chunks)]
        
        start = time.perf_counter()
        
        try:
            from ..graph.builder import build_graph
            
            graph = build_graph(code)
            
            graphs = [graph] * num_chunks
            
            results = self.gnn.infer(graphs)
            
            self._metrics["model_timings"]["gnn"] += (time.perf_counter() - start) * 1000
            
            return results
            
        except Exception as e:
            logger.warning(f"GNN failed: {e}, using fallback")
            self._metrics["model_timings"]["gnn"] += (time.perf_counter() - start) * 1000
            return [{"probs": uniform_probs(), "label": 0, "score": 0.5} for _ in range(num_chunks)]
    
    def _build_findings(self, chunks: List[Dict[str, Any]], 
                       enc_outputs: List[Dict[str, Any]],
                       gnn_outputs: List[Dict[str, Any]],
                       meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        findings = []
        
        for i, chunk in enumerate(chunks):
            enc_out = enc_outputs[i] if i < len(enc_outputs) else {"probs": uniform_probs(), "label": 0}
            gnn_out = gnn_outputs[i] if i < len(gnn_outputs) else {"probs": uniform_probs(), "label": 0}
            
            enc_probs = np.array(enc_out.get("probs", uniform_probs()))
            gnn_probs = np.array(gnn_out.get("probs", uniform_probs()))
            
            if len(enc_probs) != len(gnn_probs):
                max_len = max(len(enc_probs), len(gnn_probs))
                if len(enc_probs) < max_len:
                    enc_probs = np.pad(enc_probs, (0, max_len - len(enc_probs)))
                if len(gnn_probs) < max_len:
                    gnn_probs = np.pad(gnn_probs, (0, max_len - len(gnn_probs)))
            
            fused_probs = fuse_probs(enc_probs, gnn_probs, self.fusion_cfg)
            
            score = float(np.max(fused_probs))
            label = int(np.argmax(fused_probs))
            
            if score >= self.fusion_cfg.threshold:
                snippet = chunk["text"][:self.config.snippet_max_chars]
                if len(chunk["text"]) > self.config.snippet_max_chars:
                    snippet += "..."
                
                finding = {
                    "chunk_id": chunk["id"],
                    "label": label,
                    "score": score,
                    "probs": fused_probs.tolist(),
                    "snippet": snippet,
                    "explanation": "",
                    "meta": {
                        "start_line": chunk.get("start_line", 1),
                        "end_line": chunk.get("end_line", 1),
                        "enc_conf": float(np.max(enc_probs)),
                        "gnn_conf": float(np.max(gnn_probs)),
                        "enc_label": int(enc_out.get("label", 0)),
                        "gnn_label": int(gnn_out.get("label", 0))
                    }
                }
                
                if "file" in meta:
                    finding["file"] = meta["file"]
                
                findings.append(finding)
        
        return findings
    
    def _add_explanations(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.generator:
            return findings
        
        start = time.perf_counter()
        
        try:
            tasks = []
            for finding in findings:
                if finding["score"] >= self.fusion_cfg.min_explain_score:
                    prompt = make_explanation_prompt(finding)
                    tasks.append({
                        "mode": "explain",
                        "code": finding["snippet"],
                        "max_new_tokens": 150,
                        "temperature": 0.3
                    })
            
            if not tasks:
                return findings
            
            results = self.generator.generate(tasks)
            
            result_idx = 0
            for finding in findings:
                if finding["score"] >= self.fusion_cfg.min_explain_score:
                    if result_idx < len(results) and results[result_idx].get("ok"):
                        explanation = results[result_idx].get("text", "")
                        finding["explanation"] = self._sanitize_explanation(explanation)
                    result_idx += 1
            
            self._metrics["model_timings"]["generator"] += (time.perf_counter() - start) * 1000
            
        except Exception as e:
            logger.warning(f"Explanation generation failed: {e}")
            self._metrics["model_timings"]["generator"] += (time.perf_counter() - start) * 1000
        
        return findings
    
    def _sanitize_explanation(self, text: str) -> str:
        dangerous = ["rm -rf", "format c:", "drop database", "wget http://"]
        
        text_lower = text.lower()
        for pattern in dangerous:
            if pattern in text_lower:
                return "[Explanation blocked for safety]"
        
        return text.strip()
    
    def _get_model_meta(self) -> Dict[str, Any]:
        meta = {
            "encoder": None,
            "gnn": None,
            "generator": None,
            "embedder": None,
            "timings_ms": self._metrics["model_timings"].copy()
        }
        
        if self.encoder:
            meta["encoder"] = {
                "available": True,
                "model": getattr(self.encoder, "model_id", "unknown")
            }
        
        if self.gnn:
            meta["gnn"] = {
                "available": True,
                "model": getattr(self.gnn, "model_name", "unknown")
            }
        
        if self.generator:
            meta["generator"] = {
                "available": True,
                "model": getattr(self.generator.config if hasattr(self.generator, "config") else self.generator, "model_id", "unknown")
            }
        
        if self.embedder:
            meta["embedder"] = {
                "available": True,
                "model": getattr(self.embedder.config if hasattr(self.embedder, "config") else self.embedder, "model_id", "unknown")
            }
        
        return meta
    
    def get_metrics(self) -> Dict[str, Any]:
        return self._metrics.copy()
    
    def reset_metrics(self):
        self._metrics = {
            "total_analyses": 0,
            "total_chunks": 0,
            "total_findings": 0,
            "model_timings": {
                "encoder": 0.0,
                "gnn": 0.0,
                "generator": 0.0,
                "embedder": 0.0
            }
        }
    
    def cleanup(self):
        if self.encoder:
            if hasattr(self.encoder, 'cleanup'):
                self.encoder.cleanup()
        
        if self.gnn:
            if hasattr(self.gnn, 'cleanup'):
                self.gnn.cleanup()
        
        if self.generator:
            if hasattr(self.generator, 'cleanup'):
                self.generator.cleanup()
        
        if self.embedder:
            if hasattr(self.embedder, 'cleanup'):
                self.embedder.cleanup()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Pipeline cleaned up")

def load_pipeline(models_cfg: Dict[str, str], device: str = None) -> Pipeline:
    pipeline = Pipeline()
    pipeline.load(models_cfg, device=device)
    return pipeline

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - Pipeline Test")
    print("=" * 50)
    
    test_code = """<?php
$id = $_GET['id'];
$query = "SELECT * FROM users WHERE id = " . $id;
mysql_query($query);

echo "<div>" . $_POST['comment'] . "</div>";
?>"""
    
    models_cfg = {
        "encoder_cfg": "ml-engine/configs/models/classify.codet5-vuln.yaml",
        "graph_cfg": None,
        "gen_cfg": "ml-engine/configs/models/gen.starcoder.yaml",
        "emb_cfg": None,
        "fusion_cfg": {
            "type": "weighted",
            "encoder_weight": 0.7,
            "threshold": 0.5,
            "min_explain_score": 0.5
        }
    }
    
    try:
        pipeline = load_pipeline(models_cfg)
        
        print("\nAnalyzing test code...")
        result = pipeline.analyze_code(test_code, meta={"file": "test.php"})
        
        print(f"\nSummary:")
        print(f"  Chunks: {result['summary']['n_chunks']}")
        print(f"  Findings: {result['summary']['n_findings']}")
        print(f"  Time: {result['summary']['analysis_time_ms']:.2f}ms")
        
        if result['findings']:
            print(f"\nFindings:")
            for finding in result['findings']:
                print(f"\n  Chunk {finding['chunk_id']}:")
                print(f"    Label: {finding['label']}")
                print(f"    Score: {finding['score']:.3f}")
                print(f"    Lines: {finding['meta']['start_line']}-{finding['meta']['end_line']}")
                print(f"    Snippet: {finding['snippet'][:100]}...")
                if finding['explanation']:
                    print(f"    Explanation: {finding['explanation'][:150]}...")
        
        pipeline.cleanup()
        
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
    
    print("\nDone!")