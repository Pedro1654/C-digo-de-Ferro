from __future__ import annotations
import os
import sys
import json
import time
import hashlib
import logging
import threading
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fnmatch

import yaml

logger = logging.getLogger(__name__)

try:
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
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

DEFAULT_EXCLUDES = [
    "vendor/**",
    "node_modules/**",
    ".git/**",
    "cache/**",
    "storage/**",
    "tests/**",
    "**/test_*.php",
    "**/*_test.php"
]

EXIT_SUCCESS = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2
EXIT_NO_FILES = 3

MAX_FILE_SIZE_MB = 5
TIMEOUT_SEC = 60

thread_local = threading.local()

def get_version_info():
    try:
        from .. import __version__, __repo__, __org__
        return {
            "version": __version__,
            "repo": __repo__,
            "organization": __org__
        }
    except:
        return {
            "version": "1.0.0",
            "repo": "https://github.com/ThiagoGrigoleti/IronCode2",
            "organization": "IronCode2 Team"
        }

def score_to_severity(score: float) -> str:
    if score >= 0.9:
        return "critical"
    elif score >= 0.75:
        return "high"
    elif score >= 0.6:
        return "medium"
    else:
        return "low"

def severity_to_level(severity: str) -> str:
    mapping = {
        "low": "note",
        "medium": "warning",
        "high": "error",
        "critical": "error"
    }
    return mapping.get(severity, "warning")

def compute_file_hash(path: Path) -> str:
    stat = path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(path).encode())
    hasher.update(str(stat.st_size).encode())
    hasher.update(str(stat.st_mtime).encode())
    return hasher.hexdigest()

def relativize(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)

def is_binary_file(path: Path) -> bool:
    try:
        with open(path, 'rb') as f:
            chunk = f.read(1024)
            return b'\x00' in chunk
    except:
        return True

def read_file_safe(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding='latin-1', errors='ignore')
        except Exception as e:
            logger.warning(f"Failed to read {path}: {e}")
            return None

def get_pipeline(pipeline_cfg: str, device: str = "auto"):
    if not hasattr(thread_local, "pipeline"):
        from .pipeline import load_pipeline
        
        with open(pipeline_cfg, 'r') as f:
            cfg = yaml.safe_load(f)
        
        thread_local.pipeline = load_pipeline(cfg, device=device)
    
    return thread_local.pipeline

class RepoScanner:
    
    def __init__(self, pipeline_cfg: str, include_tests: bool = False, 
                 workers: int = 4, cache_dir: Optional[str] = ".cache/scans",
                 severity_threshold: str = "medium", debug: bool = False):
        self.pipeline_cfg = pipeline_cfg
        self.include_tests = include_tests
        self.workers = workers
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.severity_threshold = severity_threshold
        self.debug = debug
        
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.stats = {
            "files_scanned": 0,
            "files_cached": 0,
            "files_error": 0,
            "total_findings": 0
        }
    
    def collect_php_files(self, root: Path, globs: Optional[List[str]] = None,
                         exclude: Optional[List[str]] = None) -> List[Path]:
        if globs is None:
            globs = ["**/*.php", "**/*.phtml"]
        
        if exclude is None:
            exclude = DEFAULT_EXCLUDES.copy()
        else:
            exclude = DEFAULT_EXCLUDES + exclude
        
        if not self.include_tests:
            exclude.extend(["tests/**", "**/test_*.php", "**/*_test.php"])
        
        files = []
        
        for pattern in globs:
            for file in root.glob(pattern):
                if not file.is_file():
                    continue
                
                if file.is_symlink():
                    continue
                
                if file.name.startswith('.'):
                    continue
                
                rel_path = relativize(file, root)
                
                excluded = False
                for excl_pattern in exclude:
                    if fnmatch.fnmatch(rel_path, excl_pattern):
                        excluded = True
                        break
                
                if excluded:
                    continue
                
                if file.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
                    logger.warning(f"Skipping large file: {rel_path}")
                    continue
                
                if is_binary_file(file):
                    logger.warning(f"Skipping binary file: {rel_path}")
                    continue
                
                files.append(file)
        
        return sorted(set(files))
    
    def _get_model_versions(self) -> Dict[str, str]:
        try:
            pipeline = get_pipeline(self.pipeline_cfg)
            meta = pipeline._get_model_meta()
            
            versions = {}
            if meta.get("encoder"):
                versions["encoder"] = meta["encoder"].get("model", "unknown")
            if meta.get("gnn"):
                versions["gnn"] = meta["gnn"].get("model", "unknown")
            if meta.get("generator"):
                versions["generator"] = meta["generator"].get("model", "unknown")
            
            return versions
        except:
            return {}
    
    def _load_cache(self, file_path: Path) -> Optional[Dict[str, Any]]:
        if not self.cache_dir:
            return None
        
        file_hash = compute_file_hash(file_path)
        cache_file = self.cache_dir / f"{file_hash}.json"
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'r') as f:
                cached = json.load(f)
            
            stat = file_path.stat()
            if cached["file_size"] != stat.st_size or cached["file_mtime"] != stat.st_mtime:
                return None
            
            current_versions = self._get_model_versions()
            if cached.get("model_versions") != current_versions:
                return None
            
            return cached
        except Exception as e:
            logger.debug(f"Cache load failed for {file_path}: {e}")
            return None
    
    def _save_cache(self, file_path: Path, findings: List[Dict], summary: Dict):
        if not self.cache_dir:
            return
        
        file_hash = compute_file_hash(file_path)
        cache_file = self.cache_dir / f"{file_hash}.json"
        
        stat = file_path.stat()
        
        cache_data = {
            "file_path": str(file_path),
            "file_hash": f"sha256:{file_hash}",
            "file_size": stat.st_size,
            "file_mtime": stat.st_mtime,
            "model_versions": self._get_model_versions(),
            "findings": findings,
            "summary": summary,
            "scan_timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        try:
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f, indent=2)
        except Exception as e:
            logger.debug(f"Cache save failed for {file_path}: {e}")
    
    def _analyze_file(self, file_path: Path, root: Path) -> Dict[str, Any]:
        rel_path = relativize(file_path, root)
        
        cached = self._load_cache(file_path)
        if cached:
            self.stats["files_cached"] += 1
            return {
                "path": rel_path,
                "findings": cached["findings"],
                "timings_ms": {},
                "cached": True
            }
        
        code = read_file_safe(file_path)
        if code is None:
            self.stats["files_error"] += 1
            return {
                "path": rel_path,
                "error": "Failed to read file",
                "error_type": "encoding_error"
            }
        
        try:
            pipeline = get_pipeline(self.pipeline_cfg)
            
            result = pipeline.analyze_code(code, meta={"file": rel_path})
            
            findings = result.get("findings", [])
            
            for finding in findings:
                finding["file"] = rel_path
                
                if "meta" not in finding:
                    finding["meta"] = {}
                
                finding["meta"]["severity"] = score_to_severity(finding["score"])
                
                label = finding.get("label", 0)
                finding["meta"]["type"] = VULN_MAP.get(label, "unknown")
            
            self.stats["files_scanned"] += 1
            self.stats["total_findings"] += len(findings)
            
            self._save_cache(file_path, findings, result.get("summary", {}))
            
            return {
                "path": rel_path,
                "findings": findings,
                "timings_ms": result.get("model_meta", {}).get("timings_ms", {}),
                "cached": False
            }
            
        except Exception as e:
            self.stats["files_error"] += 1
            
            error_info = {
                "path": rel_path,
                "error": str(e),
                "error_type": type(e).__name__
            }
            
            if self.debug:
                import traceback
                error_info["traceback"] = traceback.format_exc()
            
            return error_info
    
    def scan_path(self, root: str | Path, globs: Optional[List[str]] = None,
                  exclude: Optional[List[str]] = None) -> Dict[str, Any]:
        root_path = Path(root).resolve()
        
        if not root_path.exists():
            raise ValueError(f"Root path does not exist: {root}")
        
        logger.info(f"Scanning {root_path}...")
        
        files = self.collect_php_files(root_path, globs, exclude)
        
        if not files:
            logger.warning("No PHP files found")
            return {
                "summary": {
                    "total_files": 0,
                    "files_with_findings": 0,
                    "total_findings": 0,
                    "by_severity": {},
                    "by_type": {},
                    "scan_info": {
                        "started_at": datetime.utcnow().isoformat() + "Z",
                        "completed_at": datetime.utcnow().isoformat() + "Z",
                        "duration_sec": 0.0
                    }
                },
                "files": [],
                "errors": []
            }
        
        logger.info(f"Found {len(files)} PHP files")
        
        start_time = time.time()
        results = []
        errors = []
        
        if HAS_RICH and not self.debug:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn()
            ) as progress:
                task = progress.add_task("Scanning files...", total=len(files))
                
                with ThreadPoolExecutor(max_workers=self.workers) as executor:
                    futures = {
                        executor.submit(self._analyze_file, f, root_path): f 
                        for f in files
                    }
                    
                    for future in as_completed(futures):
                        result = future.result()
                        
                        if "error" in result:
                            errors.append(result)
                        else:
                            results.append(result)
                        
                        progress.update(task, advance=1)
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                futures = {
                    executor.submit(self._analyze_file, f, root_path): f 
                    for f in files
                }
                
                for i, future in enumerate(as_completed(futures), 1):
                    result = future.result()
                    
                    if "error" in result:
                        errors.append(result)
                    else:
                        results.append(result)
                    
                    if not self.debug:
                        print(f"[{i}/{len(files)}] Scanned: {result.get('path', 'unknown')}")
        
        end_time = time.time()
        duration = end_time - start_time
        
        summary = self._aggregate_results(results, start_time, end_time)
        
        logger.info(f"Scan complete in {duration:.2f}s")
        logger.info(f"Files: {len(results)}, Findings: {summary['total_findings']}, Errors: {len(errors)}")
        
        return {
            "summary": summary,
            "files": results,
            "errors": errors
        }
    
    def _aggregate_results(self, results: List[Dict], start_time: float, 
                          end_time: float) -> Dict[str, Any]:
        total_findings = 0
        files_with_findings = 0
        by_severity = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        by_type = {}
        by_directory = {}
        top_files = []
        
        for result in results:
            findings = result.get("findings", [])
            
            if findings:
                files_with_findings += 1
                total_findings += len(findings)
                
                max_score = max((f["score"] for f in findings), default=0.0)
                top_files.append({
                    "path": result["path"],
                    "findings": len(findings),
                    "max_score": max_score
                })
            
            for finding in findings:
                severity = finding["meta"]["severity"]
                by_severity[severity] = by_severity.get(severity, 0) + 1
                
                vuln_type = finding["meta"]["type"]
                by_type[vuln_type] = by_type.get(vuln_type, 0) + 1
                
                directory = str(Path(result["path"]).parent)
                by_directory[directory] = by_directory.get(directory, 0) + 1
        
        top_files.sort(key=lambda x: (x["findings"], x["max_score"]), reverse=True)
        top_files = top_files[:10]
        
        return {
            "total_files": len(results),
            "files_with_findings": files_with_findings,
            "total_findings": total_findings,
            "by_severity": by_severity,
            "by_type": by_type,
            "by_directory": dict(sorted(by_directory.items(), key=lambda x: x[1], reverse=True)[:10]),
            "top_vulnerable_files": top_files,
            "scan_info": {
                "started_at": datetime.fromtimestamp(start_time).isoformat() + "Z",
                "completed_at": datetime.fromtimestamp(end_time).isoformat() + "Z",
                "duration_sec": end_time - start_time,
                "models_used": self._get_model_versions()
            }
        }
    
    def to_json(self, results: Dict[str, Any], out_path: str, pretty: bool = True):
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(out_file, 'w') as f:
            if pretty:
                json.dump(results, f, indent=2)
            else:
                json.dump(results, f)
        
        logger.info(f"JSON report saved to {out_path}")
    
    def to_sarif(self, results: Dict[str, Any], out_path: str):
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        sarif = self._make_sarif(results)
        
        with open(out_file, 'w') as f:
            json.dump(sarif, f, indent=2)
        
        logger.info(f"SARIF report saved to {out_path}")
    
    def _make_sarif(self, results: Dict[str, Any]) -> Dict[str, Any]:
        version_info = get_version_info()
        
        rules = []
        for label, vuln_name in VULN_MAP.items():
            if label == 0:
                continue
            
            rules.append({
                "id": f"ironcode2/{vuln_name}",
                "name": vuln_name.replace("_", " ").title(),
                "shortDescription": {
                    "text": f"Potential {vuln_name.replace('_', ' ')} vulnerability detected"
                },
                "fullDescription": {
                    "text": f"Machine learning model detected potential {vuln_name.replace('_', ' ')} vulnerability in PHP code."
                },
                "help": {
                    "text": "Review the code and apply appropriate security measures."
                },
                "properties": {
                    "tags": ["security", "php", vuln_name]
                }
            })
        
        sarif_results = []
        
        for file_result in results.get("files", []):
            file_path = file_result.get("path", "unknown")
            
            for finding in file_result.get("findings", []):
                vuln_type = finding["meta"]["type"]
                severity = finding["meta"]["severity"]
                score = finding["score"]
                
                rule_id = f"ironcode2/{vuln_type}"
                level = severity_to_level(severity)
                
                fingerprint_data = f"{file_path}:{finding.get('chunk_id', 0)}:{vuln_type}"
                fingerprint = hashlib.sha256(fingerprint_data.encode()).hexdigest()[:16]
                
                message_text = finding.get("explanation", "").strip()
                if not message_text:
                    message_text = f"Potential {vuln_type.replace('_', ' ')} detected with confidence {score:.2%}"
                
                sarif_result = {
                    "ruleId": rule_id,
                    "level": level,
                    "message": {
                        "text": message_text
                    },
                    "locations": [{
                        "physicalLocation": {
                            "artifactLocation": {
                                "uri": file_path
                            },
                            "region": {
                                "startLine": finding["meta"].get("start_line", 1),
                                "endLine": finding["meta"].get("end_line", 1),
                                "snippet": {
                                    "text": finding.get("snippet", "")
                                }
                            }
                        }
                    }],
                    "partialFingerprints": {
                        "primaryLocationLineHash": fingerprint
                    },
                    "properties": {
                        "score": score,
                        "severity": severity,
                        "vulnerability_type": vuln_type
                    }
                }
                
                sarif_results.append(sarif_result)
        
        sarif = {
            "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
            "version": "2.1.0",
            "runs": [{
                "tool": {
                    "driver": {
                        "name": "IronCode2",
                        "version": version_info["version"],
                        "semanticVersion": version_info["version"],
                        "informationUri": version_info["repo"],
                        "organization": version_info["organization"],
                        "rules": rules
                    }
                },
                "results": sarif_results
            }]
        }
        
        return sarif
    
    def to_markdown(self, results: Dict[str, Any], out_path: str, max_files: int = 30):
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        summary = results.get("summary", {})
        files = results.get("files", [])
        
        lines = []
        lines.append("# IronCode2 Security Scan Report\n")
        
        lines.append("## Summary\n")
        lines.append("| Severity | Count |")
        lines.append("|----------|-------|")
        
        by_severity = summary.get("by_severity", {})
        for sev in ["critical", "high", "medium", "low"]:
            count = by_severity.get(sev, 0)
            lines.append(f"| {sev.capitalize()} | {count} |")
        
        lines.append("")
        
        lines.append("### Statistics\n")
        lines.append(f"- Total Files Scanned: {summary.get('total_files', 0)}")
        lines.append(f"- Files with Findings: {summary.get('files_with_findings', 0)}")
        lines.append(f"- Total Findings: {summary.get('total_findings', 0)}")
        
        scan_info = summary.get("scan_info", {})
        duration = scan_info.get("duration_sec", 0)
        lines.append(f"- Scan Duration: {duration:.2f}s")
        lines.append("")
        
        if summary.get("by_type"):
            lines.append("### Findings by Type\n")
            lines.append("| Type | Count |")
            lines.append("|------|-------|")
            
            by_type = summary.get("by_type", {})
            for vuln_type, count in sorted(by_type.items(), key=lambda x: x[1], reverse=True):
                lines.append(f"| {vuln_type.replace('_', ' ').title()} | {count} |")
            
            lines.append("")
        
        top_files = summary.get("top_vulnerable_files", [])
        if top_files:
            lines.append("### Top Vulnerable Files\n")
            lines.append("| File | Findings | Max Score |")
            lines.append("|------|----------|-----------|")
            
            for tf in top_files[:10]:
                lines.append(f"| {tf['path']} | {tf['findings']} | {tf['max_score']:.3f} |")
            
            lines.append("")
        
        lines.append("## Detailed Findings\n")
        
        files_with_findings = [f for f in files if f.get("findings")]
        
        if not files_with_findings:
            lines.append("No vulnerabilities detected.")
        else:
            lines.append("| File | Severity | Score | Type | Line | Snippet |")
            lines.append("|------|----------|-------|------|------|---------|")
            
            for file_result in files_with_findings[:max_files]:
                file_path = file_result["path"]
                
                for finding in file_result.get("findings", []):
                    severity = finding["meta"]["severity"]
                    score = finding["score"]
                    vuln_type = finding["meta"]["type"]
                    line = finding["meta"].get("start_line", "?")
                    snippet = finding.get("snippet", "")[:60]
                    snippet = snippet.replace("\n", " ").replace("|", "\\|")
                    
                    lines.append(
                        f"| {file_path} | {severity.capitalize()} | {score:.3f} | "
                        f"{vuln_type.replace('_', ' ').title()} | {line} | `{snippet}` |"
                    )
        
        with open(out_file, 'w') as f:
            f.write('\n'.join(lines))
        
        logger.info(f"Markdown report saved to {out_path}")
    
    def should_fail(self, results: Dict[str, Any]) -> bool:
        summary = results.get("summary", {})
        by_severity = summary.get("by_severity", {})
        
        if self.severity_threshold == "low":
            return summary.get("total_findings", 0) > 0
        elif self.severity_threshold == "medium":
            return (by_severity.get("medium", 0) + 
                   by_severity.get("high", 0) + 
                   by_severity.get("critical", 0)) > 0
        elif self.severity_threshold == "high":
            return (by_severity.get("high", 0) + 
                   by_severity.get("critical", 0)) > 0
        elif self.severity_threshold == "critical":
            return by_severity.get("critical", 0) > 0
        
        return False

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="IronCode2 Repository Scanner")
    parser.add_argument("--root", required=True, help="Root path to scan")
    parser.add_argument("--pipeline-cfg", required=True, help="Pipeline config YAML")
    parser.add_argument("--include-tests", action="store_true", help="Include test files")
    parser.add_argument("--glob", action="append", help="File patterns to include")
    parser.add_argument("--exclude", action="append", help="Patterns to exclude")
    parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    parser.add_argument("--format", choices=["json", "sarif", "md", "all"], default="all")
    parser.add_argument("--outdir", default="reports/", help="Output directory")
    parser.add_argument("--severity-th", default="medium", choices=["low", "medium", "high", "critical"])
    parser.add_argument("--fail-on-none", action="store_true", help="Fail if no files found")
    parser.add_argument("--min-score", type=float, help="Minimum score to include")
    parser.add_argument("--types", help="Comma-separated vuln types to filter")
    parser.add_argument("--max-findings", type=int, help="Max findings to report")
    parser.add_argument("--json-pretty", action="store_true", default=True)
    parser.add_argument("--no-cache", action="store_true", help="Disable cache")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--quiet", action="store_true", help="Quiet mode")
    parser.add_argument("--list-files", action="store_true", help="List files only")
    
    args = parser.parse_args()
    
    if not args.quiet:
        logging.basicConfig(
            level=logging.DEBUG if args.debug else logging.INFO,
            format='%(levelname)s: %(message)s'
        )
    else:
        logging.basicConfig(level=logging.ERROR)
    
    cache_dir = None if args.no_cache else ".cache/scans"
    
    scanner = RepoScanner(
        pipeline_cfg=args.pipeline_cfg,
        include_tests=args.include_tests,
        workers=args.workers,
        cache_dir=cache_dir,
        severity_threshold=args.severity_th,
        debug=args.debug
    )
    
    root_path = Path(args.root).resolve()
    
    if args.list_files:
        files = scanner.collect_php_files(root_path, args.glob, args.exclude)
        print(f"Found {len(files)} PHP files:")
        for f in files:
            print(f"  {relativize(f, root_path)}")
        return EXIT_SUCCESS
    
    try:
        results = scanner.scan_path(args.root, args.glob, args.exclude)
        
        if results["summary"]["total_files"] == 0 and args.fail_on_none:
            logger.error("No PHP files found")
            return EXIT_NO_FILES
        
        if args.min_score:
            for file_result in results["files"]:
                file_result["findings"] = [
                    f for f in file_result.get("findings", [])
                    if f["score"] >= args.min_score
                ]
        
        if args.types:
            allowed_types = set(args.types.split(","))
            for file_result in results["files"]:
                file_result["findings"] = [
                    f for f in file_result.get("findings", [])
                    if f["meta"]["type"] in allowed_types
                ]
        
        if args.max_findings:
            all_findings = []
            for file_result in results["files"]:
                for finding in file_result.get("findings", []):
                    all_findings.append((file_result, finding))
            
            all_findings.sort(key=lambda x: x[1]["score"], reverse=True)
            all_findings = all_findings[:args.max_findings]
            
            filtered_files = {}
            for file_result, finding in all_findings:
                path = file_result["path"]
                if path not in filtered_files:
                    filtered_files[path] = {
                        "path": path,
                        "findings": [],
                        "timings_ms": file_result.get("timings_ms", {})
                    }
                filtered_files[path]["findings"].append(finding)
            
            results["files"] = list(filtered_files.values())
        
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        
        if args.format in ["json", "all"]:
            scanner.to_json(results, outdir / "ironcode2_scan.json", args.json_pretty)
        
        if args.format in ["sarif", "all"]:
            scanner.to_sarif(results, outdir / "ironcode2_scan.sarif.json")
        
        if args.format in ["md", "all"]:
            scanner.to_markdown(results, outdir / "ironcode2_scan.md")
        
        if not args.quiet:
            summary = results["summary"]
            print(f"\nScan Complete:")
            print(f"  Files: {summary['total_files']}")
            print(f"  Findings: {summary['total_findings']}")
            print(f"  Critical: {summary['by_severity'].get('critical', 0)}")
            print(f"  High: {summary['by_severity'].get('high', 0)}")
            print(f"  Medium: {summary['by_severity'].get('medium', 0)}")
            print(f"  Low: {summary['by_severity'].get('low', 0)}")
        
        if scanner.should_fail(results):
            return EXIT_FINDINGS
        
        return EXIT_SUCCESS
        
    except Exception as e:
        logger.error(f"Scan failed: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        return EXIT_ERROR

if __name__ == "__main__":
    sys.exit(main())