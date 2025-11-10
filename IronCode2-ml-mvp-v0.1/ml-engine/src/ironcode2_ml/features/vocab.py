from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_vocab_cache: Optional[Dict[str, int]] = None
_reverse_cache: Optional[Dict[int, str]] = None

TYPE_ALIASES = {
    "method_definition": "method_declaration",
    "func_definition": "function_definition",
    "function_declaration": "function_definition",
    "die_statement": "exit_statement",
    "stmt": "expression_statement",
    "call": "call_expression",
    "assign": "assignment_expression"
}

DANGEROUS_TYPES = {
    "eval_expression",
    "shell_command_expression",
    "exit_statement"
}

CONTAINER_TYPES = {
    "block",
    "parameter_list",
    "argument_list",
    "switch_block",
    "match_block",
    "array_creation_expression"
}

def load_vocab() -> Dict[str, int]:
    global _vocab_cache
    
    if _vocab_cache is not None:
        return _vocab_cache
    
    vocab_path = Path(__file__).parent / "vocab_ast.json"
    
    if not vocab_path.exists():
        logger.error(f"Vocabulary file not found: {vocab_path}")
        raise FileNotFoundError(f"vocab_ast.json not found at {vocab_path}")
    
    try:
        with open(vocab_path, 'r') as f:
            raw_vocab = json.load(f)
        
        _vocab_cache = {
            k: v for k, v in raw_vocab.items()
            if not k.startswith('_')
        }
        
        if "unknown" not in _vocab_cache:
            logger.error("Vocabulary missing 'unknown' type")
            raise ValueError("Invalid vocabulary: missing 'unknown' type")
        
        if _vocab_cache["unknown"] != 0:
            logger.error(f"'unknown' must be ID 0, got {_vocab_cache['unknown']}")
            raise ValueError("Invalid vocabulary: 'unknown' must be ID 0")
        
        metadata = {k: v for k, v in raw_vocab.items() if k.startswith('_')}
        version = metadata.get('_version', 'unknown')
        
        logger.info(f"Loaded vocabulary v{version} with {len(_vocab_cache)} types")
        
        return _vocab_cache
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse vocabulary JSON: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to load vocabulary: {e}")
        raise

def get_reverse_vocab() -> Dict[int, str]:
    global _reverse_cache
    
    if _reverse_cache is not None:
        return _reverse_cache
    
    vocab = load_vocab()
    _reverse_cache = {v: k for k, v in vocab.items()}
    
    return _reverse_cache

def get_type_id(node_type: str, use_aliases: bool = True) -> int:
    vocab = load_vocab()
    
    if node_type in vocab:
        return vocab[node_type]
    
    if use_aliases and node_type in TYPE_ALIASES:
        canonical_type = TYPE_ALIASES[node_type]
        if canonical_type in vocab:
            logger.debug(f"Mapped alias '{node_type}' -> '{canonical_type}'")
            return vocab[canonical_type]
    
    logger.debug(f"Unknown type '{node_type}', using fallback")
    return vocab["unknown"]

def get_type_name(type_id: int) -> str:
    reverse_vocab = get_reverse_vocab()
    return reverse_vocab.get(type_id, "unknown")

def is_dangerous_type(node_type: str) -> bool:
    return node_type in DANGEROUS_TYPES

def is_container_type(node_type: str) -> bool:
    return node_type in CONTAINER_TYPES

def validate_vocab(vocab_path: Optional[str] = None) -> bool:
    if vocab_path is None:
        vocab_path = Path(__file__).parent / "vocab_ast.json"
    else:
        vocab_path = Path(vocab_path)
    
    try:
        with open(vocab_path, 'r') as f:
            raw_vocab = json.load(f)
        
        vocab = {k: v for k, v in raw_vocab.items() if not k.startswith('_')}
        
        if "unknown" not in vocab:
            logger.error("Validation failed: missing 'unknown' type")
            return False
        
        if vocab["unknown"] != 0:
            logger.error(f"Validation failed: 'unknown' must be 0, got {vocab['unknown']}")
            return False
        
        ids = list(vocab.values())
        if len(ids) != len(set(ids)):
            logger.error("Validation failed: duplicate IDs found")
            duplicates = [id for id in ids if ids.count(id) > 1]
            logger.error(f"Duplicate IDs: {set(duplicates)}")
            return False
        
        max_id = max(vocab.values())
        expected_ids = set(range(max_id + 1))
        actual_ids = set(vocab.values())
        gaps = expected_ids - actual_ids
        
        if gaps:
            logger.warning(f"Vocabulary has gaps at IDs: {sorted(gaps)}")
        
        metadata = {k: v for k, v in raw_vocab.items() if k.startswith('_')}
        required_metadata = ['_language', '_version', '_created']
        
        for key in required_metadata:
            if key not in metadata:
                logger.warning(f"Missing recommended metadata: {key}")
        
        logger.info(f"Vocabulary validation passed: {len(vocab)} types, max_id={max_id}")
        
        return True
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return False

def get_vocab_stats() -> Dict[str, any]:
    vocab = load_vocab()
    
    max_id = max(vocab.values())
    gaps = set(range(max_id + 1)) - set(vocab.values())
    
    return {
        "num_types": len(vocab),
        "max_id": max_id,
        "has_gaps": len(gaps) > 0,
        "gaps": sorted(gaps),
        "dangerous_types": [t for t in vocab.keys() if is_dangerous_type(t)],
        "container_types": [t for t in vocab.keys() if is_container_type(t)]
    }

AST_VOCAB = load_vocab()
NUM_TYPES = len(AST_VOCAB)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - AST Vocabulary")
    print("=" * 60)
    
    if validate_vocab():
        print("\nVocabulary validation: PASSED")
    else:
        print("\nVocabulary validation: FAILED")
        exit(1)
    
    stats = get_vocab_stats()
    
    print(f"\nVocabulary statistics:")
    print(f"  Total types: {stats['num_types']}")
    print(f"  Max ID: {stats['max_id']}")
    print(f"  Has gaps: {stats['has_gaps']}")
    
    if stats['gaps']:
        print(f"  Gap IDs: {stats['gaps']}")
    
    print(f"\nDangerous types ({len(stats['dangerous_types'])}):")
    for dtype in stats['dangerous_types']:
        type_id = get_type_id(dtype)
        print(f"  {dtype}: {type_id}")
    
    print(f"\nType lookup tests:")
    test_types = ["if_statement", "eval_expression", "unknown_test_type", "stmt"]
    
    for test_type in test_types:
        type_id = get_type_id(test_type)
        type_name = get_type_name(type_id)
        print(f"  {test_type} -> {type_id} ({type_name})")
    
    print("\nDone!")