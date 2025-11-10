from __future__ import annotations
import re
import json
import hashlib
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_undirected, add_self_loops

logger = logging.getLogger(__name__)

try:
    from tree_sitter_languages import get_parser
    HAS_TREE_SITTER = True
except ImportError:
    HAS_TREE_SITTER = False
    logger.warning("tree-sitter-languages not available, will use regex fallback")

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

DEFAULT_VOCAB = {
    "unknown": 0,
    "program": 1,
    "function_definition": 2,
    "method_declaration": 3,
    "class_declaration": 4,
    "if_statement": 5,
    "else_clause": 6,
    "elseif_clause": 7,
    "while_statement": 8,
    "for_statement": 9,
    "foreach_statement": 10,
    "switch_statement": 11,
    "case_statement": 12,
    "try_statement": 13,
    "catch_clause": 14,
    "finally_clause": 15,
    "return_statement": 16,
    "break_statement": 17,
    "continue_statement": 18,
    "expression_statement": 19,
    "assignment_expression": 20,
    "augmented_assignment_expression": 21,
    "binary_expression": 22,
    "unary_expression": 23,
    "call_expression": 24,
    "function_call_expression": 25,
    "member_call_expression": 26,
    "scoped_call_expression": 27,
    "variable_name": 28,
    "name": 29,
    "qualified_name": 30,
    "namespace_name": 31,
    "string": 32,
    "string_content": 33,
    "integer": 34,
    "float": 35,
    "boolean": 36,
    "null": 37,
    "array": 38,
    "array_creation_expression": 39,
    "member_access_expression": 40,
    "subscript_expression": 41,
    "echo_statement": 42,
    "print_intrinsic": 43,
    "exit_statement": 44,
    "require_expression": 45,
    "require_once_expression": 46,
    "include_expression": 47,
    "include_once_expression": 48,
    "compound_statement": 49,
    "block": 50,
    "parameter": 51,
    "formal_parameters": 52,
    "arguments": 53,
    "argument": 54,
    "property_declaration": 55,
    "const_declaration": 56,
    "namespace_definition": 57,
    "use_declaration": 58,
    "trait_declaration": 59,
    "interface_declaration": 60,
    "declare_statement": 61,
    "goto_statement": 62,
    "named_label_statement": 63,
    "do_statement": 64,
    "conditional_expression": 65,
    "parenthesized_expression": 66,
    "cast_expression": 67,
    "clone_expression": 68,
    "new_expression": 69,
    "update_expression": 70,
    "shell_command_expression": 71,
    "yield_expression": 72,
    "instanceof_expression": 73,
    "anonymous_function_creation_expression": 74,
    "arrow_function": 75,
    "static_variable_declaration": 76,
    "global_declaration": 77,
    "unset_statement": 78,
    "list_literal": 79,
    "attribute": 80,
    "attribute_list": 81,
    "enum_declaration": 82,
    "match_expression": 83,
    "match_block": 84,
    "match_condition_list": 85,
    "match_default_expression": 86,
    "comment": 87,
    "text": 88,
    "php_tag": 89,
    "identifier": 90,
    "operator": 91,
    "punctuation": 92
}

IMPORTANT_NODE_TYPES = {
    "function_definition", "method_declaration", "class_declaration",
    "if_statement", "while_statement", "for_statement", "foreach_statement",
    "switch_statement", "try_statement", "call_expression",
    "function_call_expression", "member_call_expression"
}

class GraphBuilder:
    
    def __init__(self, config: Dict[str, Any]):
        graph_cfg = config.get("graph", {})
        
        self.parser_type = graph_cfg.get("parser", "tree_sitter_php")
        self.max_nodes = graph_cfg.get("max_nodes", 5000)
        self.use_edge_attr = graph_cfg.get("use_edge_attr", False)
        self.edges = graph_cfg.get("edges", ["ast"])
        self.add_self_loops_flag = graph_cfg.get("add_self_loops", True)
        self.undirected = graph_cfg.get("undirected", True)
        
        node_feat_cfg = graph_cfg.get("node_features", {})
        self.ast_type_emb_dim = node_feat_cfg.get("ast_type_emb_dim", 128)
        self.context_feats = node_feat_cfg.get("context_feats", 
            ["depth", "num_children", "is_leaf", "is_branch", 
             "line_start", "line_end", "token_len",
             "has_string_lit", "has_variable", "has_call",
             "is_in_function", "is_in_loop"])
        
        self.normalize_features = graph_cfg.get("normalize_features", True)
        
        if self.max_nodes <= 0:
            raise ValueError("max_nodes must be positive")
        
        if self.parser_type not in ["tree_sitter_php", "regex_fallback"]:
            raise ValueError(f"Unknown parser: {self.parser_type}")
        
        if "ast" not in self.edges:
            raise ValueError("AST edges are required")
        
        vocab_path = Path(__file__).parent / "vocab_ast.json"
        if vocab_path.exists():
            with open(vocab_path, 'r') as f:
                self.vocab = json.load(f)
            logger.info(f"Loaded AST vocabulary with {len(self.vocab)} types")
        else:
            self.vocab = DEFAULT_VOCAB
            logger.warning(f"Using default vocabulary with {len(self.vocab)} types")
        
        self.num_types = len(self.vocab)
        
        if HAS_TREE_SITTER and self.parser_type == "tree_sitter_php":
            try:
                self.parser = get_parser("php")
                logger.info("Initialized tree-sitter PHP parser")
            except Exception as e:
                logger.error(f"Failed to initialize tree-sitter: {e}")
                self.parser = None
        else:
            self.parser = None
            logger.info("Using regex fallback parser")
    
    def _get_type_id(self, node_type: str) -> int:
        type_id = self.vocab.get(node_type, self.vocab.get("unknown", 0))
        
        if type_id == 0 and node_type != "unknown":
            logger.debug(f"Unknown AST type: {node_type}")
        
        return type_id
    
    def _read_file(self, path: str) -> Optional[str]:
        file_path = Path(path)
        
        if not file_path.exists():
            logger.error(f"File not found: {path}")
            return None
        
        try:
            return file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                return file_path.read_text(encoding="latin-1", errors="ignore")
            except Exception as e:
                logger.error(f"Failed to read {path}: {e}")
                return None
    
    def _compute_sha1(self, code: str) -> str:
        return hashlib.sha1(code.encode()).hexdigest()
    
    def _tree_sitter_parse(self, code: str) -> Optional[List[Dict[str, Any]]]:
        if not self.parser:
            return None
        
        try:
            tree = self.parser.parse(bytes(code, "utf-8"))
            root = tree.root_node
            
            nodes = []
            node_map = {}
            
            def dfs_preorder(node, depth=0, parent_idx=None):
                idx = len(nodes)
                
                node_info = {
                    "idx": idx,
                    "type": node.type,
                    "depth": depth,
                    "parent_idx": parent_idx,
                    "children_indices": [],
                    "start_line": node.start_point[0],
                    "end_line": node.end_point[0],
                    "start_byte": node.start_byte,
                    "end_byte": node.end_byte,
                    "text": node.text.decode("utf-8", errors="ignore") if node.text else "",
                    "is_leaf": len(node.children) == 0,
                    "num_children": len(node.children)
                }
                
                nodes.append(node_info)
                node_map[id(node)] = idx
                
                child_indices = []
                for child in node.children:
                    child_idx = dfs_preorder(child, depth + 1, idx)
                    child_indices.append(child_idx)
                
                nodes[idx]["children_indices"] = child_indices
                
                return idx
            
            dfs_preorder(root)
            
            return nodes
            
        except Exception as e:
            logger.error(f"Tree-sitter parsing failed: {e}")
            return None
    
    def _regex_fallback_parse(self, code: str) -> List[Dict[str, Any]]:
        lines = code.split('\n')
        nodes = []
        block_stack = []
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            if not line_stripped or line_stripped.startswith('//') or line_stripped.startswith('#'):
                continue
            
            node_type = "expression_statement"
            
            if re.search(r'\bif\s*\(', line_stripped):
                node_type = "if_statement"
            elif re.search(r'\belseif\s*\(', line_stripped):
                node_type = "elseif_clause"
            elif re.search(r'\belse\b', line_stripped):
                node_type = "else_clause"
            elif re.search(r'\bwhile\s*\(', line_stripped):
                node_type = "while_statement"
            elif re.search(r'\bfor\s*\(', line_stripped):
                node_type = "for_statement"
            elif re.search(r'\bforeach\s*\(', line_stripped):
                node_type = "foreach_statement"
            elif re.search(r'\bswitch\s*\(', line_stripped):
                node_type = "switch_statement"
            elif re.search(r'\bcase\s+', line_stripped):
                node_type = "case_statement"
            elif re.search(r'\bfunction\s+\w+', line_stripped):
                node_type = "function_definition"
            elif re.search(r'\bclass\s+\w+', line_stripped):
                node_type = "class_declaration"
            elif re.search(r'\btry\b', line_stripped):
                node_type = "try_statement"
            elif re.search(r'\bcatch\s*\(', line_stripped):
                node_type = "catch_clause"
            elif re.search(r'\breturn\b', line_stripped):
                node_type = "return_statement"
            elif re.search(r'\becho\b', line_stripped):
                node_type = "echo_statement"
            elif re.search(r'\bprint\b', line_stripped):
                node_type = "print_intrinsic"
            elif re.search(r'\w+\s*\(', line_stripped):
                node_type = "call_expression"
            elif re.search(r'=', line_stripped):
                node_type = "assignment_expression"
            
            parent_idx = block_stack[-1] if block_stack else None
            
            node_info = {
                "idx": len(nodes),
                "type": node_type,
                "depth": len(block_stack),
                "parent_idx": parent_idx,
                "children_indices": [],
                "start_line": i,
                "end_line": i,
                "text": line_stripped,
                "is_leaf": True,
                "num_children": 0
            }
            
            nodes.append(node_info)
            
            if '{' in line_stripped:
                block_stack.append(len(nodes) - 1)
            
            if '}' in line_stripped and block_stack:
                block_stack.pop()
        
        return nodes
    
    def _extract_context_features(self, nodes: List[Dict[str, Any]], 
                                  code: str) -> torch.Tensor:
        num_lines = len(code.split('\n'))
        
        features = []
        
        function_stack = []
        loop_stack = []
        
        for node in nodes:
            node_type = node["type"]
            
            if "function" in node_type:
                function_stack.append(node["idx"])
            
            if any(loop in node_type for loop in ["while", "for", "foreach", "do"]):
                loop_stack.append(node["idx"])
            
            depth = node["depth"]
            num_children = node["num_children"]
            is_leaf = 1.0 if node["is_leaf"] else 0.0
            is_branch = 1.0 if num_children > 1 else 0.0
            line_start = node["start_line"]
            line_end = node["end_line"]
            text = node["text"]
            
            depth_norm = min(depth / 20.0, 1.0)
            num_children_norm = min(num_children / 10.0, 1.0)
            line_start_norm = line_start / max(num_lines, 1)
            line_end_norm = line_end / max(num_lines, 1)
            token_len_norm = min(len(text) / 128.0, 1.0)
            
            has_string_lit = 1.0 if any(q in text for q in ['"', "'"]) else 0.0
            has_variable = 1.0 if '$' in text else 0.0
            has_call = 1.0 if '(' in text else 0.0
            is_in_function = 1.0 if function_stack else 0.0
            is_in_loop = 1.0 if loop_stack else 0.0
            
            feature_vec = [
                depth_norm,
                num_children_norm,
                is_leaf,
                is_branch,
                line_start_norm,
                line_end_norm,
                token_len_norm,
                has_string_lit,
                has_variable,
                has_call,
                is_in_function,
                is_in_loop
            ]
            
            features.append(feature_vec)
            
            if node["idx"] in function_stack:
                function_stack.remove(node["idx"])
            if node["idx"] in loop_stack:
                loop_stack.remove(node["idx"])
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _build_edge_index(self, nodes: List[Dict[str, Any]]) -> torch.Tensor:
        edges = []
        
        for node in nodes:
            parent_idx = node["parent_idx"]
            
            if parent_idx is not None and parent_idx < len(nodes):
                edges.append([parent_idx, node["idx"]])
        
        if not edges:
            return torch.zeros((2, 0), dtype=torch.long)
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return edge_index
    
    def _truncate_nodes(self, nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(nodes) <= self.max_nodes:
            return nodes
        
        important_nodes = [n for n in nodes if n["type"] in IMPORTANT_NODE_TYPES]
        other_nodes = [n for n in nodes if n["type"] not in IMPORTANT_NODE_TYPES]
        
        if len(important_nodes) >= self.max_nodes:
            truncated = important_nodes[:self.max_nodes]
        else:
            remaining = self.max_nodes - len(important_nodes)
            truncated = important_nodes + other_nodes[:remaining]
        
        truncated.sort(key=lambda n: n["idx"])
        
        old_to_new = {n["idx"]: i for i, n in enumerate(truncated)}
        
        for i, node in enumerate(truncated):
            node["idx"] = i
            
            if node["parent_idx"] is not None:
                if node["parent_idx"] in old_to_new:
                    node["parent_idx"] = old_to_new[node["parent_idx"]]
                else:
                    node["parent_idx"] = None
            
            node["children_indices"] = [
                old_to_new[c] for c in node.get("children_indices", [])
                if c in old_to_new
            ]
        
        pct_truncated = (len(nodes) - len(truncated)) / len(nodes) * 100
        logger.warning(f"Truncated graph from {len(nodes)} to {len(truncated)} nodes ({pct_truncated:.1f}%)")
        
        return truncated
    
    def _remove_orphans(self, nodes: List[Dict[str, Any]], 
                       edge_index: torch.Tensor) -> Tuple[List[Dict[str, Any]], torch.Tensor]:
        if edge_index.shape[1] == 0:
            return nodes, edge_index
        
        connected_indices = set(edge_index[0].tolist() + edge_index[1].tolist())
        
        all_indices = set(range(len(nodes)))
        orphan_indices = all_indices - connected_indices
        
        if not orphan_indices:
            return nodes, edge_index
        
        keep_indices = sorted(connected_indices)
        old_to_new = {old: new for new, old in enumerate(keep_indices)}
        
        filtered_nodes = [nodes[i] for i in keep_indices]
        
        for i, node in enumerate(filtered_nodes):
            node["idx"] = i
        
        new_edges = []
        for src, dst in edge_index.t().tolist():
            if src in old_to_new and dst in old_to_new:
                new_edges.append([old_to_new[src], old_to_new[dst]])
        
        if new_edges:
            new_edge_index = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
        else:
            new_edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        logger.debug(f"Removed {len(orphan_indices)} orphan nodes")
        
        return filtered_nodes, new_edge_index
    
    def build_graph_from_code(self, code: str, label: Optional[int] = None,
                             file_path: Optional[str] = None) -> Optional[Data]:
        if not code or not code.strip():
            logger.warning("Empty code provided")
            return None
        
        parser_used = "unknown"
        
        if self.parser:
            nodes = self._tree_sitter_parse(code)
            parser_used = "tree_sitter"
        else:
            nodes = None
        
        if nodes is None:
            logger.warning("Falling back to regex parser")
            nodes = self._regex_fallback_parse(code)
            parser_used = "regex_fallback"
        
        if not nodes:
            logger.error("Failed to parse code")
            return None
        
        if len(nodes) > self.max_nodes:
            nodes = self._truncate_nodes(nodes)
        
        node_type_ids = torch.tensor(
            [self._get_type_id(n["type"]) for n in nodes],
            dtype=torch.long
        )
        
        x_context = self._extract_context_features(nodes, code)
        
        edge_index = self._build_edge_index(nodes)
        
        nodes, edge_index = self._remove_orphans(nodes, edge_index)
        
        node_type_ids = node_type_ids[:len(nodes)]
        x_context = x_context[:len(nodes)]
        
        if self.undirected and edge_index.shape[1] > 0:
            edge_index = to_undirected(edge_index, num_nodes=len(nodes))
        
        if self.add_self_loops_flag:
            edge_index, _ = add_self_loops(edge_index, num_nodes=len(nodes))
        
        data = Data(
            node_type_id=node_type_ids,
            x_context=x_context,
            edge_index=edge_index
        )
        
        if label is not None:
            data.y = torch.tensor(label, dtype=torch.long)
        
        data.file_path = file_path or "unknown"
        data.num_lines = len(code.split('\n'))
        data.num_nodes = len(nodes)
        data.num_edges = edge_index.shape[1]
        data.parser_used = parser_used
        data.sha1 = self._compute_sha1(code)
        
        return data
    
    def build_graphs_from_files(self, paths: List[str], 
                                labels: Optional[List[int]] = None) -> List[Data]:
        graphs = []
        
        iterator = enumerate(paths)
        if HAS_TQDM and len(paths) > 10:
            iterator = tqdm(enumerate(paths), total=len(paths), desc="Building graphs")
        
        for i, path in iterator:
            code = self._read_file(path)
            
            if code is None:
                continue
            
            label = labels[i] if labels and i < len(labels) else None
            
            data = self.build_graph_from_code(code, label=label, file_path=path)
            
            if data is not None:
                graphs.append(data)
        
        logger.info(f"Built {len(graphs)} graphs from {len(paths)} files")
        
        return graphs
    
    @staticmethod
    def collate_fn(data_list: List[Data]) -> Batch:
        return Batch.from_data_list(data_list)

def create_graph_builder(config: Dict[str, Any]) -> GraphBuilder:
    return GraphBuilder(config)

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    print("\nIronCode2 ML - Graph Builder Test")
    print("=" * 60)
    
    config = {
        "graph": {
            "parser": "tree_sitter_php",
            "max_nodes": 5000,
            "use_edge_attr": False,
            "edges": ["ast"],
            "add_self_loops": True,
            "undirected": True,
            "node_features": {
                "ast_type_emb_dim": 128,
                "context_feats": ["depth", "num_children"]
            },
            "normalize_features": True
        }
    }
    
    builder = GraphBuilder(config)
    
    print(f"\nBuilder initialized:")
    print(f"  Parser: {builder.parser_type}")
    print(f"  Max nodes: {builder.max_nodes}")
    print(f"  Vocabulary size: {builder.num_types}")
    
    test_code = """<?php
function vulnerable_login($username, $password) {
    $query = "SELECT * FROM users WHERE username = '$username' AND password = '$password'";
    $result = mysql_query($query);
    
    if (mysql_num_rows($result) > 0) {
        return true;
    }
    return false;
}

$user = $_GET['user'];
$pass = $_GET['pass'];
echo vulnerable_login($user, $pass);
?>"""
    
    print(f"\nTest code ({len(test_code)} chars)")
    
    data = builder.build_graph_from_code(test_code, label=1, file_path="test.php")
    
    if data:
        print(f"\nGraph built successfully:")
        print(f"  Nodes: {data.num_nodes}")
        print(f"  Edges: {data.num_edges}")
        print(f"  Node type IDs shape: {data.node_type_id.shape}")
        print(f"  Context features shape: {data.x_context.shape}")
        print(f"  Edge index shape: {data.edge_index.shape}")
        print(f"  Parser used: {data.parser_used}")
        print(f"  Label: {data.y.item() if hasattr(data, 'y') else 'None'}")
        
        batch = Batch.from_data_list([data, data])
        print(f"\nBatch test:")
        print(f"  Num graphs: {batch.num_graphs}")
        print(f"  Total nodes: {batch.node_type_id.shape[0]}")
        print(f"  Batch tensor: {batch.batch.shape}")
    else:
        print("\nFailed to build graph")
    
    print("\nDone!")