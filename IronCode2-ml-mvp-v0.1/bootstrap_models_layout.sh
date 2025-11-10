#!/usr/bin/env bash
set -euo pipefail

note(){ printf "\033[1;32m[ok]\033[0m %s\n" "$1"; }
skip(){ printf "\033[1;33m[skip]\033[0m %s\n" "$1"; }
mk(){ mkdir -p "$1" && note "dir: $1"; }

# ===== Pastas principais =====
mk ml-engine
mk ml-engine/configs
mk ml-engine/configs/models
mk ml-engine/src/ironcode2_ml
mk ml-engine/src/ironcode2_ml/models
mk ml-engine/src/ironcode2_ml/models/gnn
mk ml-engine/src/ironcode2_ml/features
mk ml-engine/src/ironcode2_ml/data
mk ml-engine/src/ironcode2_ml/inference
mk ml-engine/src/ironcode2_ml/training
mk models/encoders
mk models/generators
mk models/embeddings
mk models/gnn
mk adapters
mk runs
mk indexes

# ===== .gitignore de artefatos =====
if [ -e ".gitignore" ] && grep -q "models/" .gitignore; then
  skip ".gitignore já tem regras básicas"
else
  cat >> .gitignore <<'EOF'
# Artifacts / modelos / índices
models/
adapters/
runs/
indexes/
*.pt
*.bin
*.safetensors
# Python / venv
.venv/
__pycache__/
*.pyc
EOF
  note "arquivo: .gitignore (artefatos ignorados)"
fi

# ===== Configs de modelos (HF) =====
file_create_if_absent() { # $1=path $2=content
  if [ -e "$1" ]; then skip "$1"; else printf "%s\n" "$2" > "$1"; note "arquivo: $1"; fi
}

# Encoder: CodeT5
file_create_if_absent "ml-engine/configs/models/encoder.codet5-base.yaml" "$(cat <<'YAML'
kind: "encoder/codet5"
model_id: "Salesforce/codet5-base"
num_labels: 3
max_len: 1536
device: "cuda"
lora:
  enabled: false
YAML
)"

# Encoder: GraphCodeBERT
file_create_if_absent "ml-engine/configs/models/encoder.graphcodebert.yaml" "$(cat <<'YAML'
kind: "encoder/graphcodebert"
model_id: "microsoft/graphcodebert-base"
num_labels: 3
max_len: 1024
device: "cuda"
lora: { enabled: false }
YAML
)"

# Generator: StarCoder2-3B
file_create_if_absent "ml-engine/configs/models/generator.starcoder2-3b.yaml" "$(cat <<'YAML'
kind: "generator/starcoder"
model_id: "bigcode/starcoder2-3b"
device: "cuda"
load_4bit: true
max_new_tokens: 128
temperature: 0.2
lora:
  enabled: false
YAML
)"

# Embeddings: Jina code
file_create_if_absent "ml-engine/configs/models/embed.jina-code.yaml" "$(cat <<'YAML'
kind: "embed/jina"
model_id: "jinaai/jina-embeddings-v2-base-code"
device: "cuda"
YAML
)"

# Sua GNN (GIN)
file_create_if_absent "ml-engine/configs/models/graph.gnn-gin.yaml" "$(cat <<'YAML'
kind: "graph/pyg"
arch: "gin"
hidden_dim: 256
num_layers: 5
dropout: 0.1
ckpt: "models/gnn/gin_astdfg.pt"
device: "cuda"
YAML
)"

# Fusão (pesos)
file_create_if_absent "ml-engine/configs/fusion.yaml" "$(cat <<'YAML'
fusion:
  type: "late"
  encoder_weight: 0.6
  gnn_weight: 0.4
  threshold: 0.6
YAML
)"

# ===== Stubs de código (não sobrescreve se você já criou) =====
# Interfaces
file_create_if_absent "ml-engine/src/ironcode2_ml/models/interfaces.py" "$(cat <<'PY'
from typing import List, Dict, Any

class EncoderModel:
    def load(self, model_id: str, **kw): ...
    def classify(self, texts: List[str]) -> List[Dict[str, Any]]: ...

class GraphModel:
    def load(self, **kw): ...
    def infer(self, graphs: List[Any]) -> List[Dict[str, Any]]: ...

class GeneratorModel:
    def load(self, model_id: str, **kw): ...
    def generate(self, prompts: List[str], **kw) -> List[str]: ...

class EmbeddingModel:
    def load(self, model_id: str, **kw): ...
    def embed(self, texts: List[str]) -> List[List[float]]: ...
PY
)"

# Registry
file_create_if_absent "ml-engine/src/ironcode2_ml/models/registry.py" "$(cat <<'PY'
from .hf_encoder_codet5 import HFCodeT5Encoder  # opcional, pode não existir ainda
from .hf_encoder_graphcodebert import HFGraphCodeBERTEncoder  # idem
from .hf_generator_starcoder import HFStarCoderGen  # idem
from .hf_embed_jina import HFJinaEmbeddings  # idem
from .gnn.model import GNNModel  # SEU modelo
REGISTRY = {
  "encoder/codet5": HFCodeT5Encoder,
  "encoder/graphcodebert": HFGraphCodeBERTEncoder,
  "generator/starcoder": HFStarCoderGen,
  "embed/jina": HFJinaEmbeddings,
  "graph/pyg": GNNModel,
}
def build(kind: str, **kw):
    cls = REGISTRY[kind]
    obj = cls()
    obj.load(**kw)
    return obj
PY
)"

# Fusão
file_create_if_absent "ml-engine/src/ironcode2_ml/models/fusion.py" "$(cat <<'PY'
from typing import List

def fuse_probs(enc: List[float], gnn: List[float], alpha: float = 0.6) -> List[float]:
    return [alpha*e + (1-alpha)*g for e, g in zip(enc, gnn)]

def to_findings(fused: List[float], threshold: float = 0.6):
    label = int(max(range(len(fused)), key=lambda i: fused[i]))
    score = float(max(fused))
    return {"label": label, "score": score, "is_finding": score >= threshold}
PY
)"

# ===== Locais claros para O SEU CÓDIGO =====
# Sua GNN — módulos, modelo e trainer (stubs)
file_create_if_absent "ml-engine/src/ironcode2_ml/models/gnn/modules.py" "$(cat <<'PY'
# Aqui vão SUAS camadas PyG (GIN/GraphSAGE/Pooling) e utilitários.
# Ex.: GINConv stacks, readout, dropout, normalize, etc.
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/models/gnn/model.py" "$(cat <<'PY'
# Seu modelo GNN (PyG). Exponha a classe GNNModel com .load() e .infer().
from typing import List, Dict, Any
class GNNModel:
    def load(self, arch: str = "gin", ckpt: str = None, device: str = "cuda", **kw):
        self.device, self.arch, self.ckpt = device, arch, ckpt
        # TODO: construir a rede e carregar state_dict do ckpt se existir
    def infer(self, graphs: List[Any]) -> List[Dict[str, Any]]:
        # TODO: retornar logits ou probs por grafo
        return [{"probs": [0.5, 0.3, 0.2]} for _ in graphs]
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/models/gnn/trainer.py" "$(cat <<'PY'
# Loop de TREINO da sua GNN (PyG). Carrega dataset, DataLoader, optimizer e salva ckpt em models/gnn/*.pt
PY
)"

# Graph builder: AST/DFG -> PyG Data (TODO seu)
file_create_if_absent "ml-engine/src/ironcode2_ml/features/graph_builder.py" "$(cat <<'PY'
# Converta o AST/DFG em PyG Data aqui; usado por treino e inferência.
def build_graph_from_ast(root):
    return {"nodes": 10, "edges": 12}  # stub; substitua pelo seu Data do PyG
PY
)"

# Dataset & collate (para treino conjunto)
file_create_if_absent "ml-engine/src/ironcode2_ml/data/datasets.py" "$(cat <<'PY'
# Retorne batches com (tokens p/ encoder, graph p/ GNN, label, meta)
# Exemplo de leitura: JSONL com {id, code, label, spans, project}
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/data/collate.py" "$(cat <<'PY'
# Funções de collate para juntar samples em batches (texto e grafos)
PY
)"

# Inference pipeline (vai unir tudo via YAMLs; pode manter stub agora)
file_create_if_absent "ml-engine/src/ironcode2_ml/inference/pipeline.py" "$(cat <<'PY'
# Orquestrador de inferência: carrega YAMLs de modelos/fusão, chama encoder, gnn, faz fuse e retorna findings.
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/inference/scan_repo.py" "$(cat <<'PY'
# CLI: varre *.php, chama pipeline e imprime JSON de findings.
PY
)"

# Training scripts (stubs)
file_create_if_absent "ml-engine/src/ironcode2_ml/training/train_encoder.py" "$(cat <<'PY'
# Fine-tune (LoRA) do encoder HF; lê train.encoder.yaml; salva adapters/...
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/training/train_gnn.py" "$(cat <<'PY'
# Treino da sua GNN; lê train.gnn.yaml; salva models/gnn/*.pt
PY
)"
file_create_if_absent "ml-engine/src/ironcode2_ml/training/train_fusion.py" "$(cat <<'PY'
# Treino do MLP de fusão (opcional); lê train.fusion.yaml; salva models/fusion/*.pt
PY
)"

# Config de treino (stubs simples)
file_create_if_absent "ml-engine/configs/train.encoder.yaml" "$(cat <<'YAML'
seed: 42
trainer: {epochs: 3, lr: 2e-5, precision: bf16, grad_accum_steps: 8, micro_batch_size: 1}
data: {max_seq_len: 1536, path: "data/dataset.jsonl"}
model_cfg: "ml-engine/configs/models/encoder.codet5-base.yaml"
YAML
)"
file_create_if_absent "ml-engine/configs/train.gnn.yaml" "$(cat <<'YAML'
seed: 42
trainer: {epochs: 5, lr: 1e-3}
data: {graph_path: "data/graphs/", batch_size: 4}
model_cfg: "ml-engine/configs/models/graph.gnn-gin.yaml"
YAML
)"
file_create_if_absent "ml-engine/configs/train.fusion.yaml" "$(cat <<'YAML'
seed: 42
trainer: {epochs: 3, lr: 1e-3}
fusion_cfg: "ml-engine/configs/fusion.yaml"
encoder_cfg: "ml-engine/configs/models/encoder.codet5-base.yaml"
graph_cfg: "ml-engine/configs/models/graph.gnn-gin.yaml"
YAML
)"

echo
note "Organização criada/atualizada. Próximos passos:"
echo "  git add . && git commit -m \"chore: organizar modelos HF + locais do meu código\" && git push"
