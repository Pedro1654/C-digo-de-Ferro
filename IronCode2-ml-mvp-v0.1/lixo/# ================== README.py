# ================== README.md Principal ==================
"""
# PHP Vulnerability Scanner 🔒

Sistema de detecção de vulnerabilidades em código PHP usando Machine Learning.

## 🎯 Objetivo
Analisar código PHP e detectar vulnerabilidades de segurança com precisão de 0-100%, 
identificando o tipo e localização exata da vulnerabilidade.

## 🛠️ Stack Tecnológica
- **ML Engine**: Python 3.10+ (PyTorch, Transformers, AST)
- **Backend**: Java 17 + Spring Boot 3.x
- **Frontend**: [A definir]
- **Cloud**: Azure (AKS, Blob Storage, Key Vault)
- **ML Tracking**: Weights & Biases + MLflow

## 📊 Vulnerabilidades Suportadas
- SQL Injection
- XSS (Reflected, Stored, DOM-based)
- Local File Inclusion (LFI)
- Local File Disclosure (LFD)
- Command Injection

## 🚀 Quick Start
```bash
# Configurar ambiente
make setup

# Rodar em desenvolvimento
make dev

# Treinar modelo
make train

# Deploy
make deploy
```

## 📚 Documentação
- [Arquitetura do Sistema](docs/architecture/system-design.md)
- [Guia de Contribuição](CONTRIBUTING.md)
- [API Documentation](docs/api/openapi.yaml)

## 👥 Time
- 2 pessoas: Machine Learning
- 2 pessoas: Backend
- 2 pessoas: Frontend
- 2 pessoas: Infraestrutura
- 1 pessoa: DevOps

## 📄 Licença
[MIT License](LICENSE)
"""

# ================== .gitignore ==================
"""
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
.venv
pip-log.txt
pip-delete-this-directory.txt
.pytest_cache/
*.egg-info/
dist/
build/

# ML/Data Science
*.h5
*.pkl
*.pth
*.onnx
data/raw/*
data/processed/*
data/models/*
!data/*/.gitkeep
*.ipynb_checkpoints
mlruns/
wandb/

# Java/Spring Boot
target/
!.mvn/wrapper/maven-wrapper.jar
!**/src/main/**/target/
!**/src/test/**/target/
.classpath
.project
.settings/
*.iml
.idea/

# Node/Frontend
node_modules/
npm-debug.log*
yarn-debug.log*
yarn-error.log*
.npm
dist/
.cache/

# Environment
.env
.env.local
.env.*.local
*.env

# Azure
.azure/
*.pfx
*.cer

# IDE
.vscode/
*.swp
*.swo
*~
.DS_Store

# Terraform
*.tfstate
*.tfstate.*
.terraform/
*.tfvars

# Docker
.dockerignore

# Logs
logs/
*.log
"""

# ================== ml-engine/requirements.txt ==================
"""
# Core ML
torch>=2.0.0
transformers>=4.30.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0

# AST Processing
tree-sitter>=0.20.0
tree-sitter-php>=0.20.0
astroid>=2.15.0

# ML Tracking
wandb>=0.15.0
mlflow>=2.0.0

# Data Processing
pyyaml>=6.0
jsonschema>=4.0.0

# API/Server
fastapi>=0.100.0
uvicorn>=0.23.0
pydantic>=2.0.0

# Azure Integration
azure-storage-blob>=12.0.0
azure-keyvault-secrets>=4.0.0
azure-identity>=1.0.0

# Testing
pytest>=7.0.0
pytest-cov>=4.0.0
pytest-asyncio>=0.21.0

# Code Quality
black>=23.0.0
flake8>=6.0.0
mypy>=1.0.0
pre-commit>=3.0.0

# Utilities
python-dotenv>=1.0.0
rich>=13.0.0
tqdm>=4.65.0
"""

# ================== ml-engine/src/utils/config.py ==================
"""
import os
from pathlib import Path
from typing import Dict, Any
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    '''Configuração centralizada do sistema ML'''
    
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR.parent / 'data'
    MODEL_DIR = DATA_DIR / 'models'
    
    # Azure
    AZURE_STORAGE_CONNECTION = os.getenv('AZURE_STORAGE_CONNECTION')
    AZURE_KEYVAULT_URL = os.getenv('AZURE_KEYVAULT_URL')
    
    # W&B
    WANDB_PROJECT = os.getenv('WANDB_PROJECT', 'php-vuln-scanner')
    WANDB_ENTITY = os.getenv('WANDB_ENTITY')
    
    # Model
    MODEL_VERSION = os.getenv('MODEL_VERSION', 'v1.0.0')
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '0.7'))
    
    # API
    API_PORT = int(os.getenv('API_PORT', '8000'))
    API_HOST = os.getenv('API_HOST', '0.0.0.0')
    
    @classmethod
    def load_yaml(cls, config_name: str) -> Dict[str, Any]:
        '''Carrega configuração YAML'''
        config_path = cls.BASE_DIR / 'configs' / f'{config_name}.yaml'
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
"""

# ================== ml-engine/src/vulnerabilities/detectors/sql_injection.py ==================
"""
from typing import List, Dict, Any, Tuple
import re
from dataclasses import dataclass

@dataclass
class VulnerabilityResult:
    '''Resultado da detecção de vulnerabilidade'''
    type: str
    severity: float  # 0-1
    confidence: float  # 0-1
    line_start: int
    line_end: int
    description: str
    recommendation: str

class SQLInjectionDetector:
    '''Detector de SQL Injection em código PHP'''
    
    def __init__(self):
        self.patterns = self._load_patterns()
        
    def _load_patterns(self) -> List[Dict[str, Any]]:
        '''Carrega padrões de SQL Injection'''
        return [
            {
                'pattern': r'\$_(GET|POST|REQUEST|COOKIE)\[.*?\].*?(mysql_query|mysqli_query|pg_query)',
                'severity': 0.9,
                'description': 'Input direto do usuário em query SQL'
            },
            {
                'pattern': r'\".*?WHERE.*?\$.*?\"',
                'severity': 0.7,
                'description': 'Variável não sanitizada em cláusula WHERE'
            },
            {
                'pattern': r'mysql_query\s*\(\s*["\'].*?\.\s*\$',
                'severity': 0.8,
                'description': 'Concatenação de variável em query SQL'
            }
        ]
    
    def detect(self, code: str, ast_features: Dict[str, Any]) -> List[VulnerabilityResult]:
        '''Detecta vulnerabilidades SQL Injection'''
        vulnerabilities = []
        
        # Análise baseada em padrões
        for pattern_info in self.patterns:
            matches = re.finditer(pattern_info['pattern'], code, re.IGNORECASE)
            for match in matches:
                line_num = code[:match.start()].count('\\n') + 1
                
                vuln = VulnerabilityResult(
                    type='SQL_INJECTION',
                    severity=pattern_info['severity'],
                    confidence=0.85,
                    line_start=line_num,
                    line_end=line_num,
                    description=pattern_info['description'],
                    recommendation='Use prepared statements ou escape de entrada'
                )
                vulnerabilities.append(vuln)
        
        # Análise baseada em AST
        if ast_features:
            vulnerabilities.extend(self._analyze_ast(ast_features))
        
        return vulnerabilities
    
    def _analyze_ast(self, ast_features: Dict[str, Any]) -> List[VulnerabilityResult]:
        '''Análise baseada em AST para detecção mais precisa'''
        # Implementar análise AST
        return []
"""

# ================== Makefile ==================
"""
.PHONY: help setup dev train deploy test clean

help:
	@echo "Comandos disponíveis:"
	@echo "  make setup    - Configura o ambiente de desenvolvimento"
	@echo "  make dev      - Roda o projeto em modo desenvolvimento"
	@echo "  make train    - Treina o modelo ML"
	@echo "  make test     - Roda os testes"
	@echo "  make deploy   - Deploy para produção"
	@echo "  make clean    - Limpa arquivos temporários"

setup:
	@echo "🔧 Configurando ambiente..."
	cd ml-engine && pip install -r requirements.txt
	cd backend && mvn install
	cd frontend && npm install
	@echo "✅ Ambiente configurado!"

dev:
	@echo "🚀 Iniciando em modo desenvolvimento..."
	docker-compose -f configs/docker-compose.dev.yml up

train:
	@echo "🧠 Treinando modelo..."
	cd ml-engine && python scripts/ml/train_model.py

test:
	@echo "🧪 Rodando testes..."
	cd ml-engine && pytest tests/
	cd backend && mvn test

deploy:
	@echo "📦 Fazendo deploy..."
	bash infrastructure/scripts/deploy.sh

clean:
	@echo "🧹 Limpando arquivos temporários..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
"""

# ================== configs/.env.example ==================
"""
# Azure
AZURE_SUBSCRIPTION_ID=your-subscription-id
AZURE_RESOURCE_GROUP=php-vuln-scanner-rg
AZURE_STORAGE_CONNECTION=your-connection-string
AZURE_KEYVAULT_URL=https://your-keyvault.vault.azure.net/

# Weights & Biases
WANDB_API_KEY=your-wandb-api-key
WANDB_PROJECT=php-vulnerability-scanner
WANDB_ENTITY=your-team-name

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=php-vuln-detection

# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=phpvulnscanner
DB_USER=admin
DB_PASSWORD=secure-password

# Spring Boot
SPRING_PROFILES_ACTIVE=dev
SERVER_PORT=8080

# ML Engine
ML_ENGINE_URL=http://localhost:8000
MODEL_VERSION=v1.0.0
CONFIDENCE_THRESHOLD=0.7

# Security
JWT_SECRET=your-jwt-secret-key
ENCRYPTION_KEY=your-encryption-key
"""