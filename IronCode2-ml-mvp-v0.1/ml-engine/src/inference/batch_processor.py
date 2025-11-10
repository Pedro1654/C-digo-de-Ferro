from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import re
from tree_sitter import Parser, Node, Tree
from tree_sitter_php import language as php_lang


@dataclass
class NodeInfo:
    type: str
    start_line: int
    end_line: int
    start_col: int
    end_col: int
    text: str
    children: List['NodeInfo'] = field(default_factory=list)
    parent_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'type': self.type,
            'start_line': self.start_line,
            'end_line': self.end_line,
            'start_col': self.start_col,
            'end_col': self.end_col,
            'text': self.text[:100] + '...' if len(self.text) > 100 else self.text,
            'parent_type': self.parent_type,
            'children_count': len(self.children)
        }


@dataclass
class ParsedPHP:
    tree: Tree
    source_code: str
    source_lines: List[str]
    nodes_by_line: Dict[int, List[NodeInfo]]
    functions: List[NodeInfo]
    classes: List[NodeInfo]
    variables: List[NodeInfo]
    function_calls: List[NodeInfo]
    includes: List[NodeInfo]
    sql_queries: List[NodeInfo]
    user_inputs: List[NodeInfo]
    dangerous_functions: List[NodeInfo]
    security_relevant_nodes: List[NodeInfo]

    def get_node_at_line(self, line: int) -> List[NodeInfo]:
        return self.nodes_by_line.get(line, [])

    def get_context_around_line(self, line: int, context_size: int = 2) -> List[str]:
        start = max(0, line - context_size - 1)
        end = min(len(self.source_lines), line + context_size)
        return self.source_lines[start:end]


class PHPParser:
    DANGEROUS_FUNCTIONS = {
        'eval', 'exec', 'system', 'shell_exec', 'passthru', 'proc_open',
        'popen', 'include', 'require', 'include_once', 'require_once',
        'file_get_contents', 'file_put_contents', 'fopen', 'readfile',
        'mysql_query', 'mysqli_query', 'pg_query', 'sqlite_query',
        'unserialize', 'assert', 'create_function', 'call_user_func',
        'call_user_func_array', 'preg_replace', 'extract', 'parse_str'
    }

    USER_INPUT_VARS = {
        '$_GET', '$_POST', '$_REQUEST', '$_COOKIE', '$_SESSION',
        '$_SERVER', '$_FILES', '$_ENV', '$GLOBALS', 'php://input'
    }

    def __init__(self):
        self._parser = Parser(php_lang())
        self._source_code: str = ""
        self._source_bytes: bytes = b""
        self._source_lines: List[str] = []

    def parse(self, code: str) -> ParsedPHP:
        self._source_code = code
        self._source_bytes = code.encode("utf-8")
        self._source_lines = code.split('\n')
        tree = self._parser.parse(self._source_bytes)
        root = tree.root_node
        nodes_by_line = self._map_nodes_by_line(root)
        functions = self._extract_functions(root)
        classes = self._extract_classes(root)
        variables = self._extract_variables(root)
        function_calls = self._extract_function_calls(root)
        includes = self._extract_includes(root)
        sql_queries = self._detect_sql_queries(root)
        user_inputs = self._detect_user_inputs(root)
        dangerous_functions = self._detect_dangerous_functions(root)
        security_relevant = self._extract_security_relevant_nodes(root)
        return ParsedPHP(
            tree=tree,
            source_code=code,
            source_lines=self._source_lines,
            nodes_by_line=nodes_by_line,
            functions=functions,
            classes=classes,
            variables=variables,
            function_calls=function_calls,
            includes=includes,
            sql_queries=sql_queries,
            user_inputs=user_inputs,
            dangerous_functions=dangerous_functions,
            security_relevant_nodes=security_relevant
        )

    def _node_to_info(self, node: Node, parent_type: Optional[str] = None) -> NodeInfo:
        sp, ep = node.start_point, node.end_point
        text = self._source_bytes[node.start_byte:node.end_byte].decode('utf-8', errors='ignore')
        return NodeInfo(
            type=node.type,
            start_line=sp[0] + 1,
            end_line=ep[0] + 1,
            start_col=sp[1],
            end_col=ep[1],
            text=text,
            parent_type=parent_type,
            children=[]
        )

    def _walk(self, root: Node) -> List[Node]:
        out: List[Node] = []
        stack = [root]
        while stack:
            n = stack.pop()
            out.append(n)
            if n.children:
                stack.extend(reversed(n.children))
        return out

    def _map_nodes_by_line(self, root: Node) -> Dict[int, List[NodeInfo]]:
        nodes_by_line: Dict[int, List[NodeInfo]] = {}
        for n in self._walk(root):
            info = self._node_to_info(n, n.parent.type if n.parent else None)
            for line_num in range(info.start_line, info.end_line + 1):
                nodes_by_line.setdefault(line_num, []).append(info)
        return nodes_by_line

    def _extract_functions(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        for n in self._walk(root):
            if n.type in ('function_definition', 'method_declaration'):
                out.append(self._node_to_info(n))
        return out

    def _extract_classes(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        for n in self._walk(root):
            if n.type in ('class_declaration', 'interface_declaration', 'trait_declaration'):
                out.append(self._node_to_info(n))
        return out

    def _extract_variables(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        for n in self._walk(root):
            if n.type in ('variable_name', 'simple_variable', 'variable'):
                out.append(self._node_to_info(n))
        return out

    def _extract_function_calls(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        call_types = {
            'function_call_expression', 'member_call_expression',
            'scoped_call_expression', 'nullsafe_member_call_expression'
        }
        for n in self._walk(root):
            if n.type in call_types:
                out.append(self._node_to_info(n))
        return out

    def _extract_includes(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        inc_types = {
            'include_expression', 'include_once_expression',
            'require_expression', 'require_once_expression'
        }
        for n in self._walk(root):
            if n.type in inc_types:
                out.append(self._node_to_info(n))
        return out

    def _detect_sql_queries(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        sql_keywords = re.compile(r'\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|FROM|WHERE|JOIN|UNION)\b', re.IGNORECASE)
        for n in self._walk(root):
            if n.type in ('string', 'encapsed_string', 'heredoc', 'concatenation'):
                text = self._source_bytes[n.start_byte:n.end_byte].decode('utf-8', errors='ignore')
                if sql_keywords.search(text):
                    out.append(self._node_to_info(n))
        return out

    def _detect_user_inputs(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        for n in self._walk(root):
            if n.type in ('variable_name', 'simple_variable', 'variable'):
                text = self._source_bytes[n.start_byte:n.end_byte].decode('utf-8', errors='ignore')
                if any(var in text for var in self.USER_INPUT_VARS):
                    out.append(self._node_to_info(n))
        return out

    def _detect_dangerous_functions(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        for n in self._walk(root):
            if n.type in ('function_call_expression', 'member_call_expression'):
                for c in n.children:
                    if c.type in ('name', 'qualified_name'):
                        fn = self._source_bytes[c.start_byte:c.end_byte].decode('utf-8', errors='ignore').lower()
                        if fn in self.DANGEROUS_FUNCTIONS:
                            out.append(self._node_to_info(n))
                            break
        return out

    def _extract_security_relevant_nodes(self, root: Node) -> List[NodeInfo]:
        out: List[NodeInfo] = []
        sec_types = {
            'echo_statement', 'print_statement',
            'binary_expression',
            'conditional_expression',
            'if_statement', 'switch_statement',
            'try_statement', 'catch_clause',
            'assignment_expression',
            'augmented_assignment_expression',
            'cast_expression',
            'shell_command_expression',
        }
        for n in self._walk(root):
            if n.type in sec_types:
                out.append(self._node_to_info(n))
        return out

    def get_ast_paths(self, root: Node, max_depth: int = 10) -> List[List[str]]:
        paths: List[List[str]] = []

        def dfs(node: Node, path: List[str], depth: int):
            if depth > max_depth:
                return
            p = path + [node.type]
            if not node.children:
                paths.append(p)
                return
            for c in node.children:
                dfs(c, p, depth + 1)

        dfs(root, [], 0)
        return paths

    def get_data_flow_edges(self, root: Node) -> List[Tuple[NodeInfo, NodeInfo]]:
        edges: List[Tuple[NodeInfo, NodeInfo]] = []
        defs: Dict[str, NodeInfo] = {}

        for n in self._walk(root):
            if n.type == 'assignment_expression':
                for c in n.children:
                    if c.type in ('variable_name', 'simple_variable'):
                        name = self._source_bytes[c.start_byte:c.end_byte].decode('utf-8', errors='ignore')
                        defs[name] = self._node_to_info(n)
                        break
            elif n.type in ('variable_name', 'simple_variable', 'variable'):
                name = self._source_bytes[n.start_byte:n.end_byte].decode('utf-8', errors='ignore')
                if name in defs:
                    edges.append((defs[name], self._node_to_info(n)))
        return edges

    def get_control_flow_edges(self, root: Node) -> List[Tuple[NodeInfo, NodeInfo]]:
        edges: List[Tuple[NodeInfo, NodeInfo]] = []

        def traverse(node: Node, prev: Optional[NodeInfo] = None):
            cur = self._node_to_info(node)
            if prev and node.type in ('expression_statement', 'return_statement', 'echo_statement', 'assignment_expression'):
                edges.append((prev, cur))
            if node.type in ('if_statement', 'while_statement', 'for_statement', 'foreach_statement', 'switch_statement'):
                for i, c in enumerate(node.children):
                    if i > 0:
                        traverse(c, cur)
            elif node.type == 'compound_statement':
                last = None
                for c in node.children:
                    if c.type not in ('{', '}'):
                        ci = self._node_to_info(c)
                        if last:
                            edges.append((last, ci))
                        last = ci
            else:
                for c in node.children:
                    traverse(c, cur if node.type == 'expression_statement' else prev)

        traverse(root)
        return edges


def parse_php(code: str) -> ParsedPHP:
    return PHPParser().parse(code)
