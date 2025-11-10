from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from tree_sitter import Parser, Node, Tree
from tree_sitter_php import language as php_lang
@dataclass
class NodeInfo:
    type: str; start_line: int; end_line: int; start_col: int; end_col: int; text: str
    children: List['NodeInfo']=field(default_factory=list); parent_type: Optional[str]=None
@dataclass
class ParsedPHP:
    tree: Tree; source_code: str; source_lines: List[str]
def parse_php(code: str) -> ParsedPHP:
    p=Parser(php_lang()); b=code.encode("utf-8"); t=p.parse(b)
    return ParsedPHP(tree=t, source_code=code, source_lines=code.splitlines())
