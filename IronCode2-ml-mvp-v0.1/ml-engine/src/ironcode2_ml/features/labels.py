from __future__ import annotations
import json
import logging
import functools
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

__all__ = [
    "load_label_map",
    "id_to_name",
    "name_to_id",
    "valid_type_names",
    "is_vulnerable",
    "get_all_vulnerable_types",
    "get_severity_for_type",
    "get_description",
    "validate_label_map",
    "NUM_CLASSES",
    "SAFE_TYPE",
    "VULNERABLE_TYPES"
]

def _labels_path() -> Path:
    path = Path(__file__).with_name("label_map.json")
    
    if not path.exists():
        raise FileNotFoundError(f"label_map.json not found at {path}")
    
    return path

@functools.lru_cache(maxsize=1)
def _load_raw_data() -> Dict:
    with _labels_path().open("r", encoding="utf-8") as f:
        return json.load(f)

@functools.lru_cache(maxsize=1)
def load_label_map() -> Dict[str, str]:
    """
    Load vulnerability label map.
    
    Returns:
        Dict mapping class IDs (as strings) to vulnerability type names.
    """
    data = _load_raw_data()
    return {k: v for k, v in data.items() if k.isdigit()}

@functools.lru_cache(maxsize=1)
def _get_reverse_map() -> Dict[str, int]:
    label_map = load_label_map()
    return {v: int(k) for k, v in label_map.items()}

@functools.lru_cache(maxsize=1)
def _get_severity_map() -> Dict[str, str]:
    data = _load_raw_data()
    return data.get("_severity_defaults", {})

@functools.lru_cache(maxsize=1)
def _get_descriptions() -> Dict[str, str]:
    data = _load_raw_data()
    return data.get("_descriptions", {})

def id_to_name(class_id: int) -> str:
    """
    Convert class ID to vulnerability type name.
    
    Args:
        class_id: Numeric class identifier
        
    Returns:
        Vulnerability type name or "unknown" if not found
    """
    label_map = load_label_map()
    return label_map.get(str(class_id), "unknown")

def name_to_id(name: str) -> int:
    """
    Convert vulnerability type name to class ID.
    
    Args:
        name: Vulnerability type name
        
    Returns:
        Class ID or -1 if not found
    """
    reverse_map = _get_reverse_map()
    return reverse_map.get(name, -1)

def valid_type_names() -> List[str]:
    """
    Get list of all valid vulnerability type names.
    
    Returns:
        List of vulnerability type names
    """
    return list(_get_reverse_map().keys())

def is_vulnerable(name: str) -> bool:
    """
    Check if a type represents a vulnerability.
    
    Args:
        name: Vulnerability type name
        
    Returns:
        True if vulnerable, False if safe or unknown
    """
    return name != "safe" and name in valid_type_names()

def get_all_vulnerable_types() -> List[str]:
    """
    Get list of all vulnerable types (excluding safe).
    
    Returns:
        List of vulnerability type names
    """
    return [name for name in valid_type_names() if name != "safe"]

def get_severity_for_type(name: str) -> str:
    """
    Get default severity for vulnerability type.
    
    Args:
        name: Vulnerability type name
        
    Returns:
        Severity level (critical/high/medium/low/info)
    """
    severity_map = _get_severity_map()
    
    if name in severity_map:
        return severity_map[name]
    
    fallback_map = {
        "sql_injection": "critical",
        "command_injection": "critical",
        "code_injection": "critical",
        "xss": "high",
        "rfi": "high",
        "lfi_lfd": "medium",
        "safe": "info"
    }
    
    return fallback_map.get(name, "medium")

def get_description(name: str) -> str:
    """
    Get description for vulnerability type.
    
    Args:
        name: Vulnerability type name
        
    Returns:
        Description text or empty string if not found
    """
    descriptions = _get_descriptions()
    return descriptions.get(name, "")

def validate_label_map() -> bool:
    """
    Validate label map integrity.
    
    Returns:
        True if valid, False otherwise
    """
    try:
        label_map = load_label_map()
        
        if not label_map:
            logger.error("Empty label map")
            return False
        
        ids = sorted(int(k) for k in label_map.keys())
        expected = list(range(len(ids)))
        
        if ids != expected:
            logger.error(f"Non-sequential IDs: {ids}, expected {expected}")
            return False
        
        names = list(label_map.values())
        if len(names) != len(set(names)):
            logger.error("Duplicate names found in label map")
            return False
        
        if "safe" not in names:
            logger.error("Label map missing 'safe' class")
            return False
        
        severity_map = _get_severity_map()
        
        for name in names:
            if name not in severity_map:
                logger.warning(f"Missing severity default for '{name}'")
        
        logger.info(f"Label map validated: {len(label_map)} classes")
        return True
        
    except Exception as e:
        logger.error(f"Label map validation failed: {e}")
        return False

label_map = load_label_map()
NUM_CLASSES = len(label_map)
SAFE_TYPE = "safe"
VULNERABLE_TYPES = get_all_vulnerable_types()

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - Label Map")
    print("=" * 60)
    
    if not validate_label_map():
        print("\nValidation FAILED")
        sys.exit(1)
    
    print("\nValidation PASSED")
    
    print(f"\nLabel Map:")
    label_map = load_label_map()
    for id_str, name in sorted(label_map.items(), key=lambda x: int(x[0])):
        severity = get_severity_for_type(name)
        desc = get_description(name)
        print(f"  {id_str}: {name:20s} [{severity:8s}] - {desc[:50]}")
    
    print(f"\nConstants:")
    print(f"  NUM_CLASSES: {NUM_CLASSES}")
    print(f"  SAFE_TYPE: {SAFE_TYPE}")
    print(f"  VULNERABLE_TYPES: {len(VULNERABLE_TYPES)} types")
    
    print(f"\nReverse Mapping Test:")
    for name in valid_type_names():
        class_id = name_to_id(name)
        reverse_name = id_to_name(class_id)
        status = "OK" if reverse_name == name else "FAIL"
        print(f"  {name} -> {class_id} -> {reverse_name} [{status}]")
    
    print(f"\nVulnerability Check:")
    for name in valid_type_names():
        vuln = "vulnerable" if is_vulnerable(name) else "safe"
        print(f"  {name:20s}: {vuln}")
    
    print(f"\nUnknown Type Handling:")
    unknown_id = id_to_name(999)
    print(f"  id_to_name(999) = '{unknown_id}'")
    
    unknown_name = name_to_id("unknown_type")
    print(f"  name_to_id('unknown_type') = {unknown_name}")
    
    print("\nDone!")