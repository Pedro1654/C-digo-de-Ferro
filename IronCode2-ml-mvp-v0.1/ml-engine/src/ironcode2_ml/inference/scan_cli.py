from __future__ import annotations
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from collections import Counter

import yaml
import torch

logger = logging.getLogger(__name__)

try:
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ironcode2_ml.inference.pipeline import load_pipeline
from ironcode2_ml.inference.batch_processor import BatchProcessor, BatchProcessorConfig
from ironcode2_ml.inference.repo_scanner import RepoScanner

EXIT_SUCCESS = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2
EXIT_CONFIG_ERROR = 3
EXIT_NO_FILES = 4

DEFAULT_EXTENSIONS = [".php", ".php3", ".php4", ".php5", ".phtml"]

def load_label_map() -> Dict[str, str]:
    label_map_path = Path(__file__).parent.parent / "features" / "label_map.json"
    
    if not label_map_path.exists():
        logger.warning(f"Label map not found: {label_map_path}")
        return {
            "0": "safe",
            "1": "sql_injection",
            "2": "xss",
            "3": "lfi_lfd",
            "4": "command_injection",
            "5": "rfi",
            "6": "code_injection"
        }
    
    with open(label_map_path, 'r') as f:
        return json.load(f)

def validate_config(config_path: Path) -> bool:
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return False
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML: {e}")
        return False
    
    required_sections = ["model", "fusion", "graph", "pipeline"]
    
    for section in required_sections:
        if section not in config:
            logger.error(f"Missing required config section: {section}")
            return False
    
    if "encoder" not in config["model"] and "gnn" not in config["model"]:
        logger.error("Config must have at least encoder or gnn")
        return False
    
    return True

def collect_files(paths: List[Path], extensions: List[str], 
                 recursive: bool = True) -> List[Path]:
    files = []
    
    for path in paths:
        if not path.exists():
            logger.warning(f"Path does not exist: {path}")
            continue
        
        if path.is_file():
            if path.suffix in extensions:
                files.append(path)
        elif path.is_dir():
            if recursive:
                for ext in extensions:
                    files.extend(path.rglob(f"*{ext}"))
            else:
                for ext in extensions:
                    files.extend(path.glob(f"*{ext}"))
    
    return sorted(set(files))

def normalize_paths(paths: List[str]) -> List[Path]:
    return [Path(p).resolve() for p in paths]

def relativize_path(file_path: Path, roots: List[Path]) -> str:
    file_abs = file_path.resolve()
    
    for root in roots:
        try:
            relative = file_abs.relative_to(root)
            return str(relative)
        except ValueError:
            continue
    
    return str(file_abs)

def filter_findings(findings: List[Dict], min_score: float, 
                   severities: Optional[List[str]], 
                   types: Optional[List[str]],
                   only_vulnerable: bool) -> List[Dict]:
    filtered = []
    
    for finding in findings:
        if finding["confidence"] < min_score:
            continue
        
        if severities and finding.get("severity") not in severities:
            continue
        
        if types and finding.get("type") not in types:
            continue
        
        if only_vulnerable and finding.get("type") == "safe":
            continue
        
        filtered.append(finding)
    
    return filtered

def generate_json_report(results: List[Dict], scan_info: Dict, 
                        summary: Dict, failed_files: List[Dict]) -> Dict:
    all_findings = []
    
    for result in results:
        if result["status"] == "success":
            all_findings.extend(result.get("findings", []))
    
    return {
        "scan_info": scan_info,
        "summary": summary,
        "findings": all_findings,
        "failed_files": failed_files
    }

def generate_markdown_report(results: List[Dict], scan_info: Dict, 
                            summary: Dict, failed_files: List[Dict]) -> str:
    lines = []
    
    lines.append("# IronCode2 Scan Report\n")
    
    lines.append(f"**Scanned:** {scan_info['started_at']}")
    lines.append(f"**Duration:** {scan_info['duration_seconds']:.1f}s")
    lines.append(f"**Scanner Version:** {scan_info['scanner_version']}\n")
    
    lines.append("## Summary\n")
    lines.append(f"- Total files: {summary['total_files']}")
    lines.append(f"- Scanned: {summary['scanned_files']}")
    lines.append(f"- Failed: {summary['failed_files']}")
    lines.append(f"- Findings: {summary['total_findings']}\n")
    
    if summary.get("by_severity"):
        lines.append("### By Severity\n")
        for sev, count in summary["by_severity"].items():
            lines.append(f"- {sev.capitalize()}: {count}")
        lines.append("")
    
    if summary.get("by_type"):
        lines.append("### By Type\n")
        for typ, count in summary["by_type"].items():
            lines.append(f"- {typ}: {count}")
        lines.append("")
    
    all_findings = []
    for result in results:
        if result["status"] == "success":
            all_findings.extend(result.get("findings", []))
    
    findings_by_severity = {}
    for finding in all_findings:
        sev = finding.get("severity", "unknown")
        if sev not in findings_by_severity:
            findings_by_severity[sev] = []
        findings_by_severity[sev].append(finding)
    
    severity_order = ["critical", "high", "medium", "low"]
    
    for severity in severity_order:
        if severity not in findings_by_severity:
            continue
        
        findings = findings_by_severity[severity]
        
        lines.append(f"## {severity.capitalize()} Severity Findings\n")
        lines.append("| File | Line | Type | Confidence | Message |")
        lines.append("|------|------|------|------------|---------|")
        
        for finding in findings[:50]:
            file_str = finding.get("file", "")
            line = finding.get("line", 0)
            typ = finding.get("type", "unknown")
            conf = finding.get("confidence", 0) * 100
            msg = finding.get("message", "")[:80]
            
            lines.append(f"| {file_str} | {line} | {typ} | {conf:.0f}% | {msg} |")
        
        if len(findings) > 50:
            lines.append(f"\n*...and {len(findings) - 50} more {severity} findings*")
        
        lines.append("")
    
    if failed_files:
        lines.append("## Failed Files\n")
        for failed in failed_files[:20]:
            lines.append(f"- {failed['file']}: {failed['error']}")
        lines.append("")
    
    return '\n'.join(lines)

def parse_extensions(ext_arg: str) -> List[str]:
    if ',' in ext_arg:
        parts = ext_arg.split(',')
    else:
        parts = ext_arg.split()
    
    extensions = []
    for part in parts:
        part = part.strip()
        if not part.startswith('.'):
            part = '.' + part
        extensions.append(part)
    
    return extensions

def setup_logging(verbose: bool = False, debug: bool = False, quiet: bool = False):
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    elif quiet:
        level = logging.ERROR
    else:
        level = logging.WARNING
    
    logging.basicConfig(
        level=level,
        format='%(levelname)s: %(message)s'
    )

def print_version():
    print("IronCode2 Scanner v1.0.0")
    print("Pipeline: mini")

def main():
    parser = argparse.ArgumentParser(
        description="IronCode2 ML Security Scanner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Scan a directory:
    python -m ironcode2_ml.inference.scan_cli --path samples/php --out results
  
  Scan with custom config:
    python -m ironcode2_ml.inference.scan_cli --path app/ --config my-config.yaml --min-score 0.8
  
  Multiple paths:
    python -m ironcode2_ml.inference.scan_cli --path src/ --path lib/ --out reports/
  
  Filter by severity:
    python -m ironcode2_ml.inference.scan_cli --path . --severity high,critical --only-vulnerable
"""
    )
    
    parser.add_argument("--path", nargs='+', help="Path(s) to scan")
    parser.add_argument("--path-list", help="File with list of paths (one per line)")
    parser.add_argument("--out", default="runs/demo", help="Output directory")
    parser.add_argument("--config", default="configs/pipeline.mini.yaml", help="Pipeline config")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--formats", default="json,md", help="Output formats (comma-separated)")
    parser.add_argument("--min-score", type=float, default=0.6, help="Minimum confidence score")
    parser.add_argument("--severity", help="Filter by severity (comma-separated)")
    parser.add_argument("--types", help="Filter by vulnerability types (comma-separated)")
    parser.add_argument("--only-vulnerable", action="store_true", help="Exclude safe findings")
    parser.add_argument("--extensions", default=",".join(DEFAULT_EXTENSIONS), help="File extensions")
    parser.add_argument("--no-recursive", action="store_true", help="Disable recursive scan")
    parser.add_argument("--batch-size", type=int, help="Batch size for processing")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    parser.add_argument("--cache-dir", help="Cache directory")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first error")
    parser.add_argument("--dry-run", action="store_true", help="List files without scanning")
    parser.add_argument("--append-timestamp", action="store_true", help="Append timestamp to output")
    parser.add_argument("--no-overwrite", action="store_true", help="Fail if output exists")
    parser.add_argument("--quiet", action="store_true", help="Quiet mode")
    parser.add_argument("--verbose", action="store_true", help="Verbose mode")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    parser.add_argument("--version", action="store_true", help="Show version")
    
    args = parser.parse_args()
    
    if args.version:
        print_version()
        return EXIT_SUCCESS
    
    setup_logging(args.verbose, args.debug, args.quiet)
    
    if not args.path and not args.path_list:
        parser.error("Either --path or --path-list is required")
    
    paths = []
    
    if args.path:
        paths.extend(args.path)
    
    if args.path_list:
        path_list_file = Path(args.path_list)
        if not path_list_file.exists():
            logger.error(f"Path list file not found: {args.path_list}")
            return EXIT_ERROR
        
        with open(path_list_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    paths.append(line)
    
    if not paths:
        logger.error("No paths specified")
        return EXIT_NO_FILES
    
    paths_normalized = normalize_paths(paths)
    
    config_path = Path(args.config)
    
    if not validate_config(config_path):
        return EXIT_CONFIG_ERROR
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    if "device" not in config:
        config["device"] = device
    elif args.device != "auto":
        config["device"] = device
    
    extensions = parse_extensions(args.extensions)
    
    files = collect_files(paths_normalized, extensions, not args.no_recursive)
    
    if not files:
        logger.error(f"No files found matching extensions: {extensions}")
        return EXIT_NO_FILES
    
    if args.dry_run:
        print(f"\nWould scan {len(files)} files:")
        for f in files[:20]:
            print(f"  {f}")
        if len(files) > 20:
            print(f"  ... and {len(files) - 20} more")
        return EXIT_SUCCESS
    
    if not args.quiet:
        print(f"\nIronCode2 Scanner")
        print(f"Config: {config_path}")
        print(f"Device: {device}")
        print(f"Files: {len(files)}")
        print("")
    
    try:
        pipeline = load_pipeline(config, device=device)
    except Exception as e:
        logger.error(f"Failed to load pipeline: {e}")
        return EXIT_CONFIG_ERROR
    
    batch_size = args.batch_size if args.batch_size else config.get("batch_size", 16)
    
    processor_config = BatchProcessorConfig(
        batch_size=batch_size,
        cache_enabled=not args.no_cache,
        cache_dir=args.cache_dir,
        device=device
    )
    
    processor = BatchProcessor(pipeline, processor_config)
    
    scanner = RepoScanner(processor, config)
    
    start_time = datetime.utcnow()
    
    results = []
    failed_files = []
    
    if HAS_RICH and not args.quiet:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn()
        ) as progress:
            task = progress.add_task("Scanning...", total=len(files))
            
            try:
                scan_results = scanner.scan_paths([str(f) for f in files])
                
                for result in scan_results:
                    if result["status"] == "error":
                        failed_files.append({
                            "file": result["file"],
                            "error": result.get("error", "Unknown error")
                        })
                        
                        if args.fail_fast:
                            logger.error(f"Stopping due to error: {result['file']}")
                            break
                    
                    results.append(result)
                    progress.update(task, advance=1)
                    
            except Exception as e:
                logger.error(f"Scan failed: {e}")
                return EXIT_ERROR
    else:
        try:
            scan_results = scanner.scan_paths([str(f) for f in files])
            
            for i, result in enumerate(scan_results):
                if not args.quiet and i % 10 == 0:
                    print(f"Scanned {i+1}/{len(files)} files...")
                
                if result["status"] == "error":
                    failed_files.append({
                        "file": result["file"],
                        "error": result.get("error", "Unknown error")
                    })
                    
                    if args.fail_fast:
                        logger.error(f"Stopping due to error: {result['file']}")
                        break
                
                results.append(result)
                
        except Exception as e:
            logger.error(f"Scan failed: {e}")
            return EXIT_ERROR
    
    end_time = datetime.utcnow()
    duration = (end_time - start_time).total_seconds()
    
    processor.cleanup()
    
    all_findings = []
    for result in results:
        if result["status"] == "success":
            all_findings.extend(result.get("findings", []))
    
    severities_filter = None
    if args.severity:
        severities_filter = [s.strip() for s in args.severity.split(',')]
    
    types_filter = None
    if args.types:
        types_filter = [t.strip() for t in args.types.split(',')]
        
        label_map = load_label_map()
        valid_types = set(label_map.values())
        
        for typ in types_filter:
            if typ not in valid_types:
                logger.warning(f"Unknown vulnerability type: {typ}")
    
    filtered_findings = filter_findings(
        all_findings,
        args.min_score,
        severities_filter,
        types_filter,
        args.only_vulnerable
    )
    
    severity_counts = Counter(f.get("severity", "unknown") for f in filtered_findings)
    type_counts = Counter(f.get("type", "unknown") for f in filtered_findings)
    
    scan_info = {
        "started_at": start_time.isoformat() + "Z",
        "completed_at": end_time.isoformat() + "Z",
        "duration_seconds": duration,
        "scanner_version": "1.0.0",
        "config": str(config_path)
    }
    
    summary = {
        "total_files": len(files),
        "scanned_files": len([r for r in results if r["status"] == "success"]),
        "failed_files": len(failed_files),
        "total_findings": len(filtered_findings),
        "by_severity": dict(severity_counts),
        "by_type": dict(type_counts)
    }
    
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp_suffix = ""
    if args.append_timestamp:
        timestamp_suffix = f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    formats = [f.strip() for f in args.formats.split(',')]
    
    if "json" in formats:
        json_filename = f"report{timestamp_suffix}.json"
        json_path = output_dir / json_filename
        
        if args.no_overwrite and json_path.exists():
            logger.error(f"Output file exists and --no-overwrite specified: {json_path}")
            return EXIT_ERROR
        
        for result in results:
            if result["status"] == "success":
                result["file"] = relativize_path(Path(result["file"]), paths_normalized)
                for finding in result.get("findings", []):
                    finding["file"] = relativize_path(Path(finding["file"]), paths_normalized)
        
        report_json = generate_json_report(results, scan_info, summary, failed_files)
        
        with open(json_path, 'w') as f:
            json.dump(report_json, f, indent=2)
        
        if not args.quiet:
            print(f"JSON report: {json_path}")
    
    if "md" in formats:
        md_filename = f"report{timestamp_suffix}.md"
        md_path = output_dir / md_filename
        
        if args.no_overwrite and md_path.exists():
            logger.error(f"Output file exists and --no-overwrite specified: {md_path}")
            return EXIT_ERROR
        
        report_md = generate_markdown_report(results, scan_info, summary, failed_files)
        
        with open(md_path, 'w') as f:
            f.write(report_md)
        
        if not args.quiet:
            print(f"Markdown report: {md_path}")
    
    if not args.quiet:
        print(f"\nScan complete:")
        print(f"  Duration: {duration:.1f}s")
        print(f"  Files scanned: {summary['scanned_files']}/{summary['total_files']}")
        print(f"  Findings: {summary['total_findings']}")
        
        if severity_counts:
            print(f"  By severity: {dict(severity_counts)}")
    
    if len(filtered_findings) > 0:
        return EXIT_FINDINGS
    
    return EXIT_SUCCESS

if __name__ == "__main__":
    sys.exit(main())