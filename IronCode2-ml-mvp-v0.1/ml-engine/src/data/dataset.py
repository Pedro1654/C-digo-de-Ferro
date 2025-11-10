import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from transformers import AutoTokenizer
import networkx as nx
from torch_geometric.data import Data, Batch
import random
import re


class PHPVulnerabilityDataset(Dataset):
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: Optional[AutoTokenizer] = None,
        max_length: int = 512,
        model_name: str = "microsoft/codebert-base",
        augment: bool = False,
        augment_prob: float = 0.5,
        cache_features: bool = True
    ):
        self.data_path = Path(data_path)
        self.max_length = max_length
        self.augment = augment
        self.augment_prob = augment_prob
        self.cache_features = cache_features
        self.feature_cache = {}
        
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        
        self.label_mapping = {
            'safe': 0,
            'sql_injection': 1,
            'xss': 2,
            'xss_reflected': 2,
            'xss_stored': 3,
            'xss_dom': 4,
            'lfi': 5,
            'lfd': 6,
            'command_injection': 7
        }
        
        self.samples = self._load_data()
        self.ast_extractor = SimpleASTExtractor()
        
    def _load_data(self) -> List[Dict[str, Any]]:
        if self.data_path.suffix == '.json':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif self.data_path.suffix == '.jsonl':
            data = []
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
        
        if isinstance(data, dict) and 'samples' in data:
            data = data['samples']
        
        processed_samples = []
        for sample in data:
            if isinstance(sample, dict) and 'code' in sample:
                processed_samples.append(sample)
        
        return processed_samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        code = sample['code']
        
        cache_key = hashlib.md5(code.encode()).hexdigest()
        
        if self.cache_features and cache_key in self.feature_cache:
            features = self.feature_cache[cache_key].copy()
        else:
            if self.augment and random.random() < self.augment_prob:
                code = self._augment_code(code)
            
            tokens = self.tokenizer(
                code,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            graph_data = self.ast_extractor.extract_graph(code)
            
            features = {
                'input_ids': tokens['input_ids'].squeeze(0),
                'attention_mask': tokens['attention_mask'].squeeze(0),
                'graph_nodes': graph_data['nodes'],
                'graph_edges': graph_data['edges']
            }
            
            if self.cache_features:
                self.feature_cache[cache_key] = features.copy()
        
        label_str = sample.get('label', 'safe')
        if isinstance(label_str, str):
            label = self.label_mapping.get(label_str.lower(), 0)
        else:
            label = int(label_str)
        
        features['label'] = torch.tensor(label, dtype=torch.long)
        features['idx'] = torch.tensor(idx, dtype=torch.long)
        
        if 'confidence' in sample:
            features['confidence'] = torch.tensor(sample['confidence'], dtype=torch.float)
        
        return features
    
    def _augment_code(self, code: str) -> str:
        augmentations = [
            self._rename_variables,
            self._add_whitespace,
            self._add_comments,
            self._reorder_statements
        ]
        
        num_augmentations = random.randint(1, 2)
        selected = random.sample(augmentations, num_augmentations)
        
        for aug_func in selected:
            code = aug_func(code)
        
        return code
    
    def _rename_variables(self, code: str) -> str:
        var_pattern = r'\$([a-zA-Z_][a-zA-Z0-9_]*)'
        variables = re.findall(var_pattern, code)
        
        replacements = {}
        for var in set(variables):
            if var not in ['_GET', '_POST', '_REQUEST', '_SESSION', '_COOKIE', '_FILES', '_SERVER']:
                replacements[var] = f"var_{hashlib.md5(var.encode()).hexdigest()[:8]}"
        
        for old, new in replacements.items():
            code = re.sub(r'\$' + old + r'\b', '$' + new, code)
        
        return code
    
    def _add_whitespace(self, code: str) -> str:
        code = re.sub(r';', '; ', code)
        code = re.sub(r'{', ' { ', code)
        code = re.sub(r'}', ' } ', code)
        code = re.sub(r'\s+', ' ', code)
        return code
    
    def _add_comments(self, code: str) -> str:
        lines = code.split('\n')
        if len(lines) > 2:
            insert_pos = random.randint(1, len(lines) - 1)
            lines.insert(insert_pos, '// augmented comment')
        return '\n'.join(lines)
    
    def _reorder_statements(self, code: str) -> str:
        return code


class SimpleASTExtractor:
    
    def __init__(self):
        self.node_types = {
            'variable': 0,
            'function': 1,
            'string': 2,
            'operator': 3,
            'keyword': 4,
            'literal': 5,
            'unknown': 6
        }
        
    def extract_graph(self, code: str) -> Dict[str, torch.Tensor]:
        nodes = []
        edges = []
        
        tokens = self._tokenize_php(code)
        
        for i, token in enumerate(tokens):
            node_type = self._get_node_type(token)
            nodes.append(node_type)
            
            if i > 0:
                edges.append([i-1, i])
            
            if token in ['if', 'else', 'while', 'for', 'foreach']:
                if i + 1 < len(tokens):
                    edges.append([i, min(i+3, len(tokens)-1)])
        
        if not nodes:
            nodes = [self.node_types['unknown']]
        
        if not edges:
            edges = [[0, 0]]
        
        nodes_tensor = torch.tensor(nodes, dtype=torch.long)
        edges_tensor = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return {
            'nodes': nodes_tensor,
            'edges': edges_tensor
        }
    
    def _tokenize_php(self, code: str) -> List[str]:
        pattern = r'(\$\w+|function|\(|\)|{|}|;|,|=|==|!=|<|>|<=|>=|\+|-|\*|/|%|&&|\|\||!|"[^"]*"|\'[^\']*\'|\d+|\w+)'
        tokens = re.findall(pattern, code)
        return tokens
    
    def _get_node_type(self, token: str) -> int:
        if token.startswith('$'):
            return self.node_types['variable']
        elif token in ['function', 'class', 'if', 'else', 'while', 'for', 'foreach', 'return', 'echo', 'print']:
            return self.node_types['keyword']
        elif token in ['=', '==', '!=', '<', '>', '<=', '>=', '+', '-', '*', '/', '%', '&&', '||', '!']:
            return self.node_types['operator']
        elif token.startswith('"') or token.startswith("'"):
            return self.node_types['string']
        elif token.isdigit():
            return self.node_types['literal']
        elif re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', token):
            return self.node_types['function']
        else:
            return self.node_types['unknown']


def collate_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    indices = torch.stack([item['idx'] for item in batch])
    
    graph_batch_nodes = []
    graph_batch_edges = []
    graph_batch_ptr = [0]
    
    offset = 0
    for item in batch:
        nodes = item['graph_nodes']
        edges = item['graph_edges']
        
        graph_batch_nodes.append(nodes)
        
        if edges.numel() > 0:
            shifted_edges = edges + offset
            graph_batch_edges.append(shifted_edges)
        
        offset += len(nodes)
        graph_batch_ptr.append(offset)
    
    if graph_batch_nodes:
        all_nodes = torch.cat(graph_batch_nodes)
    else:
        all_nodes = torch.tensor([0], dtype=torch.long)
    
    if graph_batch_edges:
        all_edges = torch.cat(graph_batch_edges, dim=1)
    else:
        all_edges = torch.tensor([[0], [0]], dtype=torch.long)
    
    batch_assignment = torch.cat([torch.full((graph_batch_ptr[i+1] - graph_batch_ptr[i],), i, dtype=torch.long) for i in range(len(batch))])
    
    graph_batch = Data(
        x=F.one_hot(all_nodes, num_classes=7).float(),
        edge_index=all_edges,
        batch=batch_assignment
    )
    
    collated = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'indices': indices,
        'graph_batch': graph_batch
    }
    
    if 'confidence' in batch[0]:
        confidences = torch.stack([item.get('confidence', torch.tensor(1.0)) for item in batch])
        collated['confidence'] = confidences
    
    return collated


def create_dataloaders(
    train_path: Union[str, Path],
    val_path: Optional[Union[str, Path]] = None,
    test_path: Optional[Union[str, Path]] = None,
    batch_size: int = 16,
    num_workers: int = 4,
    tokenizer: Optional[AutoTokenizer] = None,
    max_length: int = 512,
    augment_train: bool = True
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    
    train_dataset = PHPVulnerabilityDataset(
        train_path,
        tokenizer=tokenizer,
        max_length=max_length,
        augment=augment_train
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_batch,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = None
    if val_path:
        val_dataset = PHPVulnerabilityDataset(
            val_path,
            tokenizer=tokenizer,
            max_length=max_length,
            augment=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_batch,
            pin_memory=torch.cuda.is_available()
        )
    
    test_loader = None
    if test_path:
        test_dataset = PHPVulnerabilityDataset(
            test_path,
            tokenizer=tokenizer,
            max_length=max_length,
            augment=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_batch,
            pin_memory=torch.cuda.is_available()
        )
    
    return train_loader, val_loader, test_loader


import torch.nn.functional as F


if __name__ == "__main__":
    data = [
        {'code': '<?php echo $_GET["name"]; ?>', 'label': 'xss'},
        {'code': '<?php $id = (int)$_GET["id"]; ?>', 'label': 'safe'},
        {'code': '<?php mysql_query("SELECT * FROM users WHERE id = " . $_GET["id"]); ?>', 'label': 'sql_injection'}
    ]
    
    with open('test_data.json', 'w') as f:
        json.dump(data, f)
    
    dataset = PHPVulnerabilityDataset('test_data.json')
    print(f"Dataset size: {len(dataset)}")
    
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Input shape: {sample['input_ids'].shape}")
    print(f"Label: {sample['label']}")
    
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_batch)
    batch = next(iter(loader))
    print(f"Batch input shape: {batch['input_ids'].shape}")
    print(f"Batch labels: {batch['labels']}")