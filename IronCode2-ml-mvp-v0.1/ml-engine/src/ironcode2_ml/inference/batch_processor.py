from __future__ import annotations
import os
import time
import logging
import threading
import queue
from pathlib import Path
from typing import Dict, Any, List, Optional, Generator, Callable
from dataclasses import dataclass, field
from contextlib import contextmanager
import signal

import torch
import yaml

logger = logging.getLogger(__name__)

@dataclass
class BatchProcessorConfig:
    batch_size: int = 8
    max_tokens: int = 1024
    device: str = "auto"
    retry_on_failure: bool = True
    max_retries: int = 2
    timeout_sec: int = 60
    chunk_timeout_sec: int = 30
    prefetch: bool = False
    dynamic_batch_size: bool = False
    overlap_lines: int = 10
    warmup: bool = True
    backoff_factor: float = 2.0
    
    @classmethod
    def from_yaml(cls, path: str) -> "BatchProcessorConfig":
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        batch_config = config_dict.get("batch_processor", {})
        return cls(**batch_config)

class TimeoutException(Exception):
    pass

@contextmanager
def timeout_context(seconds: int):
    def timeout_handler(signum, frame):
        raise TimeoutException(f"Operation exceeded {seconds}s timeout")
    
    if hasattr(signal, 'SIGALRM'):
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        yield

def read_file_safe(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding='latin-1', errors='ignore')
        except Exception as e:
            logger.warning(f"Failed to read {path}: {e}")
            return None

class BatchProcessor:
    
    def __init__(self, pipeline, config: BatchProcessorConfig = None):
        self.pipeline = pipeline
        self.config = config or BatchProcessorConfig()
        
        self.device = self.config.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.batch_size = self.config.batch_size
        self.original_batch_size = self.config.batch_size
        
        self.stats = {
            "files_processed": 0,
            "chunks_processed": 0,
            "gpu_oom_count": 0,
            "timeout_count": 0,
            "retry_count": 0,
            "total_time": 0.0
        }
        
        self.prefetch_queue = None
        self.prefetch_thread = None
        
        if self.config.warmup:
            self._warmup()
    
    def _warmup(self):
        logger.info("Warming up BatchProcessor...")
        
        dummy_code = "<?php echo 'test'; ?>"
        
        try:
            self.pipeline.analyze_code(dummy_code)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            logger.info("BatchProcessor warmed up")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
    
    def _adjust_batch_size(self):
        if not self.config.dynamic_batch_size or self.device == "cpu":
            return
        
        if not torch.cuda.is_available():
            return
        
        try:
            free_mem = torch.cuda.mem_get_info()[0] / 1e9
            
            if free_mem < 2.0 and self.batch_size > 1:
                self.batch_size = max(1, self.batch_size // 2)
                logger.info(f"Reduced batch_size to {self.batch_size} (low memory)")
            elif free_mem > 8.0 and self.batch_size < self.original_batch_size:
                self.batch_size = min(self.original_batch_size, self.batch_size * 2)
                logger.info(f"Increased batch_size to {self.batch_size} (high memory)")
        except Exception as e:
            logger.debug(f"Failed to adjust batch size: {e}")
    
    def chunk_code(self, code: str, file_path: str = "") -> List[Dict[str, Any]]:
        if hasattr(self.pipeline, 'encoder') and hasattr(self.pipeline.encoder, 'tok'):
            return self._chunk_code_tokenizer(code, file_path)
        else:
            return self._chunk_code_lines(code, file_path)
    
    def _chunk_code_tokenizer(self, code: str, file_path: str) -> List[Dict[str, Any]]:
        try:
            tokenizer = self.pipeline.encoder.tok
            tokens = tokenizer.encode(code, add_special_tokens=False)
            
            if len(tokens) <= self.config.max_tokens:
                return [{
                    "text": code,
                    "chunk_id": 0,
                    "start_token": 0,
                    "end_token": len(tokens),
                    "start_line": 1,
                    "end_line": code.count('\n') + 1,
                    "total_chunks": 1,
                    "file": file_path
                }]
            
            chunks = []
            stride = self.config.max_tokens - self.config.overlap_lines
            
            for i in range(0, len(tokens), stride):
                chunk_tokens = tokens[i:i + self.config.max_tokens]
                chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                
                start_line = 1 + code[:code.find(chunk_text)].count('\n') if chunk_text in code else 1
                end_line = start_line + chunk_text.count('\n')
                
                chunks.append({
                    "text": chunk_text,
                    "chunk_id": len(chunks),
                    "start_token": i,
                    "end_token": min(i + self.config.max_tokens, len(tokens)),
                    "start_line": start_line,
                    "end_line": end_line,
                    "total_chunks": 0,
                    "file": file_path
                })
            
            for chunk in chunks:
                chunk["total_chunks"] = len(chunks)
            
            return chunks
            
        except Exception as e:
            logger.warning(f"Tokenizer chunking failed: {e}, falling back to line-based")
            return self._chunk_code_lines(code, file_path)
    
    def _chunk_code_lines(self, code: str, file_path: str) -> List[Dict[str, Any]]:
        lines = code.split('\n')
        
        avg_chars_per_line = len(code) / max(len(lines), 1)
        lines_per_chunk = max(int(self.config.max_tokens / max(avg_chars_per_line, 1)), 10)
        
        if len(lines) <= lines_per_chunk:
            return [{
                "text": code,
                "chunk_id": 0,
                "start_line": 1,
                "end_line": len(lines),
                "total_chunks": 1,
                "file": file_path
            }]
        
        chunks = []
        stride = max(lines_per_chunk - self.config.overlap_lines, 1)
        
        for i in range(0, len(lines), stride):
            chunk_lines = lines[i:i + lines_per_chunk]
            chunk_text = '\n'.join(chunk_lines)
            
            chunks.append({
                "text": chunk_text,
                "chunk_id": len(chunks),
                "start_line": i + 1,
                "end_line": min(i + lines_per_chunk, len(lines)),
                "total_chunks": 0,
                "file": file_path
            })
        
        for chunk in chunks:
            chunk["total_chunks"] = len(chunks)
        
        return chunks
    
    def _process_chunk_with_retry(self, chunk: Dict[str, Any], retry_count: int = 0) -> Dict[str, Any]:
        try:
            with timeout_context(self.config.chunk_timeout_sec):
                result = self.pipeline.analyze_code(chunk["text"], meta=chunk)
                return result
                
        except TimeoutException as e:
            self.stats["timeout_count"] += 1
            
            if self.config.retry_on_failure and retry_count < self.config.max_retries:
                self.stats["retry_count"] += 1
                wait_time = self.config.backoff_factor ** retry_count
                logger.warning(f"Timeout on chunk {chunk['chunk_id']}, retrying in {wait_time}s...")
                time.sleep(wait_time)
                return self._process_chunk_with_retry(chunk, retry_count + 1)
            
            raise
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.stats["gpu_oom_count"] += 1
                torch.cuda.empty_cache()
                
                if self.config.retry_on_failure and retry_count < self.config.max_retries:
                    self.stats["retry_count"] += 1
                    
                    if self.batch_size > 1:
                        self.batch_size = max(1, self.batch_size // 2)
                        logger.warning(f"GPU OOM, reduced batch_size to {self.batch_size}")
                    
                    return self._process_chunk_with_retry(chunk, retry_count + 1)
            
            raise
    
    def process_file(self, path: str | Path, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        path = Path(path)
        
        if meta is None:
            meta = {}
        
        start_time = time.time()
        
        code = read_file_safe(path)
        if code is None:
            return {
                "file": str(path),
                "status": "error",
                "error": "Failed to read file",
                "error_type": "encoding_error",
                "chunks_processed": 0,
                "partial_findings": [],
                "timing": {"elapsed": time.time() - start_time},
                "retry_count": 0
            }
        
        try:
            with timeout_context(self.config.timeout_sec):
                chunks = self.chunk_code(code, str(path))
                
                self._adjust_batch_size()
                
                all_findings = []
                chunks_processed = 0
                partial_results = []
                
                for chunk in chunks:
                    try:
                        result = self._process_chunk_with_retry(chunk)
                        
                        findings = result.get("findings", [])
                        for finding in findings:
                            finding["file"] = str(path)
                            if "chunk_id" not in finding:
                                finding["chunk_id"] = chunk["chunk_id"]
                        
                        all_findings.extend(findings)
                        chunks_processed += 1
                        partial_results.append(result)
                        
                        self.stats["chunks_processed"] += 1
                        
                    except Exception as e:
                        logger.warning(f"Chunk {chunk['chunk_id']} failed: {e}")
                        
                        if not self.config.retry_on_failure:
                            raise
                
                self.stats["files_processed"] += 1
                elapsed = time.time() - start_time
                self.stats["total_time"] += elapsed
                
                return {
                    "file": str(path),
                    "status": "success",
                    "findings": all_findings,
                    "chunks_processed": chunks_processed,
                    "total_chunks": len(chunks),
                    "timing": {
                        "elapsed": elapsed,
                        "per_chunk": elapsed / max(chunks_processed, 1)
                    },
                    "meta": meta
                }
                
        except TimeoutException as e:
            self.stats["timeout_count"] += 1
            elapsed = time.time() - start_time
            
            return {
                "file": str(path),
                "status": "error",
                "error": str(e),
                "error_type": "timeout",
                "chunks_processed": chunks_processed if 'chunks_processed' in locals() else 0,
                "partial_findings": all_findings if 'all_findings' in locals() else [],
                "timing": {"elapsed": elapsed},
                "retry_count": self.stats["retry_count"]
            }
            
        except Exception as e:
            elapsed = time.time() - start_time
            
            return {
                "file": str(path),
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "chunks_processed": chunks_processed if 'chunks_processed' in locals() else 0,
                "partial_findings": all_findings if 'all_findings' in locals() else [],
                "timing": {"elapsed": elapsed},
                "retry_count": self.stats["retry_count"]
            }
    
    def _prefetch_worker(self, files: List[Path]):
        for file_path in files:
            try:
                code = read_file_safe(file_path)
                self.prefetch_queue.put((file_path, code))
            except Exception as e:
                logger.warning(f"Prefetch failed for {file_path}: {e}")
                self.prefetch_queue.put((file_path, None))
        
        self.prefetch_queue.put((None, None))
    
    def process_batch(self, files: List[str | Path], streaming: bool = False,
                     progress_callback: Optional[Callable] = None):
        files = [Path(f) for f in files]
        
        if self.config.prefetch and len(files) > 1:
            self.prefetch_queue = queue.Queue(maxsize=2)
            self.prefetch_thread = threading.Thread(
                target=self._prefetch_worker,
                args=(files,),
                daemon=True
            )
            self.prefetch_thread.start()
        
        def generator():
            for i, file_path in enumerate(files):
                result = self.process_file(file_path)
                
                if progress_callback:
                    progress_callback(i + 1, len(files), result)
                
                yield result
        
        if streaming:
            return generator()
        else:
            return list(generator())
    
    def collect_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_files = len(results)
        successful = [r for r in results if r.get("status") == "success"]
        errors = [r for r in results if r.get("status") == "error"]
        
        total_chunks = sum(r.get("chunks_processed", 0) for r in results)
        total_findings = sum(len(r.get("findings", [])) for r in successful)
        
        total_time = sum(r.get("timing", {}).get("elapsed", 0) for r in results)
        avg_per_file = total_time / max(total_files, 1)
        avg_per_chunk = total_time / max(total_chunks, 1)
        
        peak_gpu_mb = 0.0
        if torch.cuda.is_available():
            try:
                peak_gpu_mb = torch.cuda.max_memory_allocated() / 1e6
                torch.cuda.reset_peak_memory_stats()
            except:
                pass
        
        return {
            "total_files": total_files,
            "successful_files": len(successful),
            "failed_files": len(errors),
            "total_chunks": total_chunks,
            "total_findings": total_findings,
            
            "timing": {
                "total_sec": total_time,
                "avg_per_file_sec": avg_per_file,
                "avg_per_chunk_sec": avg_per_chunk
            },
            
            "memory": {
                "peak_gpu_mb": peak_gpu_mb,
                "device": self.device
            },
            
            "errors": errors,
            "success_rate": len(successful) / max(total_files, 1),
            
            "stats": self.get_stats()
        }
    
    def get_stats(self) -> Dict[str, Any]:
        return self.stats.copy()
    
    def reset_stats(self):
        self.stats = {
            "files_processed": 0,
            "chunks_processed": 0,
            "gpu_oom_count": 0,
            "timeout_count": 0,
            "retry_count": 0,
            "total_time": 0.0
        }
        
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def cleanup(self):
        if self.prefetch_thread and self.prefetch_thread.is_alive():
            try:
                self.prefetch_thread.join(timeout=1.0)
            except:
                pass
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - Batch Processor Test")
    print("=" * 50)
    
    test_code = """<?php
$id = $_GET['id'];
$query = "SELECT * FROM users WHERE id = " . $id;
mysql_query($query);

echo "<div>" . $_POST['comment'] . "</div>";

$file = $_GET['file'];
include($file . ".php");
?>"""
    
    test_file = Path("test_batch.php")
    test_file.write_text(test_code)
    
    try:
        from .pipeline import load_pipeline
        
        pipeline_cfg = {
            "encoder_cfg": None,
            "graph_cfg": None,
            "gen_cfg": None,
            "emb_cfg": None,
            "fusion_cfg": None
        }
        
        print("\nNote: Using mock pipeline for testing")
        print("In production, load actual pipeline with models\n")
        
        class MockPipeline:
            def analyze_code(self, code, meta=None):
                return {
                    "summary": {"n_chunks": 1, "n_findings": 2},
                    "findings": [
                        {
                            "chunk_id": 0,
                            "label": 1,
                            "score": 0.95,
                            "snippet": "$query = ...",
                            "probs": [0.05, 0.95],
                            "meta": {}
                        },
                        {
                            "chunk_id": 0,
                            "label": 2,
                            "score": 0.87,
                            "snippet": "echo ...",
                            "probs": [0.13, 0.87],
                            "meta": {}
                        }
                    ]
                }
        
        config = BatchProcessorConfig(
            batch_size=4,
            max_tokens=512,
            warmup=False,
            prefetch=False
        )
        
        processor = BatchProcessor(MockPipeline(), config)
        
        print("Testing single file processing...")
        result = processor.process_file(test_file)
        
        print(f"\nResult:")
        print(f"  Status: {result['status']}")
        print(f"  Chunks: {result['chunks_processed']}/{result['total_chunks']}")
        print(f"  Findings: {len(result['findings'])}")
        print(f"  Time: {result['timing']['elapsed']:.3f}s")
        
        print("\nTesting batch processing...")
        files = [test_file] * 3
        
        results = processor.process_batch(files, streaming=False)
        
        aggregated = processor.collect_results(results)
        
        print(f"\nAggregated Results:")
        print(f"  Files: {aggregated['total_files']}")
        print(f"  Chunks: {aggregated['total_chunks']}")
        print(f"  Findings: {aggregated['total_findings']}")
        print(f"  Success rate: {aggregated['success_rate']:.2%}")
        print(f"  Total time: {aggregated['timing']['total_sec']:.3f}s")
        
        processor.cleanup()
        
    finally:
        test_file.unlink()
    
    print("\nDone!")