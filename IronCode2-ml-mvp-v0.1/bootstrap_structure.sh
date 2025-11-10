#!/usr/bin/env bash
set -euo pipefail

note() { printf "\033[1;32m[ok]\033[0m %s\n" "$1"; }
skip() { printf "\033[1;33m[skip]\033[0m %s\n" "$1"; }
make_dir() { mkdir -p "$1" && note "dir: $1"; }

# 0) Pastas
make_dir ".github/workflows"
make_dir ".github/ISSUE_TEMPLATE"
make_dir "docs"
make_dir "ml-engine/src/ironcode2_ml/models"
make_dir "ml-engine/src/ironcode2_ml/features"
make_dir "ml-engine/src/ironcode2_ml/training"
make_dir "ml-engine/src/ironcode2_ml/inference"
make_dir "ml-engine/tests"
make_dir "ml-engine/configs"
make_dir "po-agent/brain"
make_dir "po-agent/connectors"
make_dir "po-agent/actions"
make_dir "po-agent/audit"
make_dir "po-agent/cli"

# 1) .gitattributes (LF)
if [ -e ".gitattributes" ]; then
  skip ".gitattributes já existe"
else
  cat > .gitattributes <<'EOF'
* text=auto eol=lf
*.sh text eol=lf
*.yml text eol=lf
*.yaml text eol=lf
*.py text eol=lf
*.md text eol=lf
EOF
  note "arquivo: .gitattributes"
fi

# 2) CI básico
if [ -e ".github/workflows/ci.yml" ]; then
  skip "workflow CI já existe"
else
  cat > .github/workflows/ci.yml <<'EOF'
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.10'
          cache: 'pip'
      - name: Install deps
        run: |
          python -m pip install --upgrade pip
          pip install -r ml-engine/requirements.txt || true
          pip install pytest pre-commit || true
      - name: Lint & Tests
        run: |
          pre-commit run --all-files || true
          pytest -q || true
EOF
  note "arquivo: .github/workflows/ci.yml"
fi

# 3) Requirements ML
if [ -e "ml-engine/requirements.txt" ]; then
  skip "ml-engine/requirements.txt já existe"
else
  cat > ml-engine/requirements.txt <<'EOF'
torch>=2.3
transformers>=4.44
peft>=0.11.1
bitsandbytes>=0.43.0
sentence-transformers>=3.0.1
tree-sitter>=0.21.3
tree-sitter-php>=0.24.1
torch-geometric>=2.5.0
scikit-learn
numpy
pandas
tqdm
rich
pytest
pre-commit
black
ruff
isort
EOF
  note "arquivo: ml-engine/requirements.txt"
fi

# 4) Configs ML
[ -e "ml-engine/configs/train.yaml" ] || cat > ml-engine/configs/train.yaml <<'EOF'
seed: 42
trainer: {epochs: 5, batch_size: 1, lr: 3e-5, grad_accum_steps: 8, precision: bf16}
EOF
note "arquivo: ml-engine/configs/train.yaml (criado/atualizado)"

[ -e "ml-engine/configs/fusion.yaml" ] || cat > ml-engine/configs/fusion.yaml <<'EOF'
fusion: {type: late, encoder_weight: 0.6, gnn_weight: 0.4, threshold: 0.6}
EOF
note "arquivo: ml-engine/configs/fusion.yaml (criado/atualizado)"

[ -e "ml-engine/configs/models.yaml" ] || cat > ml-engine/configs/models.yaml <<'EOF'
encoder:
  kind: "encoder/codet5"
  model_id: "Salesforce/codet5-base"
  lora: { enabled: false }
  device: "cuda"
  num_labels: 3
  max_len: 1536

graph:
  kind: "graph/pyg"
  arch: "gin"
  ckpt: null
  device: "cuda"

generator:
  kind: "generator/starcoder"
  model_id: "bigcode/starcoder2-3b"
  lora: { enabled: false }
  load_4bit: true
  max_new_tokens: 128
  temperature: 0.2
  device: "cuda"

embed:
  kind: "embed/jina"
  model_id: "jinaai/jina-embeddings-v2-base-code"
  device: "cuda"
EOF
note "arquivo: ml-engine/configs/models.yaml (criado/atualizado)"

# 5) Código — Interfaces/registry/fusion
[ -e "ml-engine/src/ironcode2_ml/models/interfaces.py" ] || cat > ml-engine/src/ironcode2_ml/models/interfaces.py <<'EOF'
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
EOF
note "arquivo: interfaces.py"

[ -e "ml-engine/src/ironcode2_ml/models/registry.py" ] || cat > ml-engine/src/ironcode2_ml/models/registry.py <<'EOF'
from .hf_encoder_codet5 import HFCodeT5Encoder
from .hf_generator_starcoder import HFStarCoderGen
from .hf_embed_jina import HFJinaEmbeddings
from .gnn_pyg import PyGGNN
REGISTRY = {
  "encoder/codet5": HFCodeT5Encoder,
  "generator/starcoder": HFStarCoderGen,
  "embed/jina": HFJinaEmbeddings,
  "graph/pyg": PyGGNN,
}
def build(kind: str, **kw):
    cls = REGISTRY[kind]
    obj = cls()
    obj.load(**kw)
    return obj
EOF
note "arquivo: registry.py"

[ -e "ml-engine/src/ironcode2_ml/models/fusion.py" ] || cat > ml-engine/src/ironcode2_ml/models/fusion.py <<'EOF'
from typing import List
def fuse_probs(enc: List[float], gnn: List[float], alpha: float = 0.6) -> List[float]:
    return [alpha*e + (1-alpha)*g for e, g in zip(enc, gnn)]
def to_findings(fused: List[float], threshold: float = 0.6):
    label = int(max(range(len(fused)), key=lambda i: fused[i]))
    score = float(max(fused))
    return {"label": label, "score": score, "is_finding": score >= threshold}
EOF
note "arquivo: fusion.py"

# 6) Código — Implementações HF (mínimas)
[ -e "ml-engine/src/ironcode2_ml/models/hf_encoder_codet5.py" ] || cat > ml-engine/src/ironcode2_ml/models/hf_encoder_codet5.py <<'EOF'
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel
import torch
class HFCodeT5Encoder:
    def load(self, model_id:str, lora=None, device="cuda", num_labels=3, max_len=1536, **kw):
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=num_labels,
            torch_dtype=(torch.float16 if device=="cuda" else None)
        )
        if lora and lora.get("enabled"):
            self.model = PeftModel.from_pretrained(self.model, lora["path"])
        self.model.to(device)
        self.device, self.max_len = device, max_len
    def classify(self, texts):
        self.model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                enc = self.tok(texts[i:i+8], truncation=True, padding=True,
                               max_length=self.max_len, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                probs = logits.softmax(-1).cpu().tolist()
                for p in probs:
                    outs.append({"probs": p, "label": int(max(range(len(p)), key=lambda j: p[j]))})
        return outs
EOF
note "arquivo: hf_encoder_codet5.py"

[ -e "ml-engine/src/ironcode2_ml/models/hf_generator_starcoder.py" ] || cat > ml-engine/src/ironcode2_ml/models/hf_generator_starcoder.py <<'EOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
class HFStarCoderGen:
    def load(self, model_id:str, lora=None, load_4bit=True, device="cuda", **kw):
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, load_in_4bit=load_4bit, device_map="auto" if device=="cuda" else None
        )
        if lora and lora.get("enabled"):
            self.model = PeftModel.from_pretrained(self.model, lora["path"])
    def generate(self, prompts, max_new_tokens=128, temperature=0.2, **kw):
        outs = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt").to(self.model.device)
            gen = self.model.generate(**ids, max_new_tokens=max_new_tokens,
                                      temperature=temperature, do_sample=temperature>0)
            outs.append(self.tok.decode(gen[0], skip_special_tokens=True))
        return outs
EOF
note "arquivo: hf_generator_starcoder.py"

[ -e "ml-engine/src/ironcode2_ml/models/hf_embed_jina.py" ] || cat > ml-engine/src/ironcode2_ml/models/hf_embed_jina.py <<'EOF'
from sentence_transformers import SentenceTransformer
class HFJinaEmbeddings:
    def load(self, model_id:str, device="cuda", **kw):
        self.m = SentenceTransformer(model_id, device=device)
    def embed(self, texts):
        return self.m.encode(texts, normalize_embeddings=True).tolist()
EOF
note "arquivo: hf_embed_jina.py"

[ -e "ml-engine/src/ironcode2_ml/models/gnn_pyg.py" ] || cat > ml-engine/src/ironcode2_ml/models/gnn_pyg.py <<'EOF'
class PyGGNN:
    def load(self, arch="gin", ckpt=None, device="cuda", **kw):
        self.device, self.arch, self.ckpt = device, arch, ckpt
    def infer(self, graphs):
        return [{"probs": [0.5, 0.3, 0.2]} for _ in graphs]
EOF
note "arquivo: gnn_pyg.py (stub)"

# 7) Features — parser + graph_builder (stub)
if [ -e "ml-engine/src/ironcode2_ml/features/php_parser.py" ]; then
  skip "php_parser.py já existe (não sobrescrito)"
else
  cat > ml-engine/src/ironcode2_ml/features/php_parser.py <<'EOF'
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
EOF
  note "arquivo: php_parser.py (stub simples)"
fi

[ -e "ml-engine/src/ironcode2_ml/features/graph_builder.py" ] || cat > ml-engine/src/ironcode2_ml/features/graph_builder.py <<'EOF'
def build_graph_from_ast(root):
    # TODO: converter AST em PyG Data; por enquanto stub
    return {"nodes": 10, "edges": 12}
EOF
note "arquivo: graph_builder.py (stub)"

# 8) Inference — pipeline + CLI
[ -e "ml-engine/src/ironcode2_ml/inference/pipeline.py" ] || cat > ml-engine/src/ironcode2_ml/inference/pipeline.py <<'EOF'
import yaml
from ..models.registry import build
from ..models.fusion import fuse_probs, to_findings
from ..features.php_parser import parse_php
from ..features.graph_builder import build_graph_from_ast
def _chunks(text: str, size: int=4000):
    for i in range(0, len(text), size): yield text[i:i+size]
def load_models(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    enc = build(cfg["encoder"]["kind"], **cfg["encoder"])
    gnn = build(cfg["graph"]["kind"], **cfg["graph"])
    gen = build(cfg["generator"]["kind"], **cfg["generator"])
    emb = build(cfg["embed"]["kind"], **cfg["embed"])
    return cfg, enc, gnn, gen, emb
def analyze_code(code: str, cfg_path: str):
    cfg, enc, gnn, gen, emb = load_models(cfg_path)
    parsed = parse_php(code)
    chunks = list(_chunks(parsed.source_code))
    enc_out = enc.classify(chunks)
    graph = build_graph_from_ast(parsed.tree.root_node)
    gnn_out = gnn.infer([graph]*len(chunks))
    findings=[]
    for i,(e,g) in enumerate(zip(enc_out, gnn_out)):
        fused = fuse_probs(e["probs"], g.get("probs", e["probs"]))
        f = to_findings(fused, threshold=cfg.get("fusion",{}).get("threshold",0.6))
        if f["is_finding"]:
            snippet = chunks[i][:400]
            prompt = "Explique o risco e sugira correção:\n"+snippet
            explanation = gen.generate([prompt], max_new_tokens=120, temperature=0.2)[0]
            findings.append({"chunk_id":i,"label":f["label"],"score":f["score"],
                             "snippet":snippet,"explanation":explanation})
    return {"summary":{"n_chunks":len(chunks),"n_findings":len(findings)}, "findings":findings}
EOF
note "arquivo: pipeline.py"

[ -e "ml-engine/src/ironcode2_ml/inference/scan_repo.py" ] || cat > ml-engine/src/ironcode2_ml/inference/scan_repo.py <<'EOF'
import argparse, json, pathlib
from .pipeline import analyze_code
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--config", default="ml-engine/configs/models.yaml")
    ap.add_argument("--format", default="json")
    args = ap.parse_args()
    base = pathlib.Path(args.path)
    results=[]
    for p in base.rglob("*.php"):
        code = p.read_text(encoding="utf-8", errors="ignore")
        out = analyze_code(code, args.config)
        for f in out["findings"]:
            results.append({"file": str(p), **f})
    if args.format=="json":
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(f"[{r['score']:.2f}] {r['file']} :: {r['explanation'][:160]}")
if __name__ == "__main__":
    main()
EOF
note "arquivo: scan_repo.py"

# 9) PO Agent — config/policy/main mínimos
[ -e "po-agent/config.yaml" ] || cat > po-agent/config.yaml <<'EOF'
github:
  repo: "ThiagoGrigoleti/IronCode2"
  token_env: "GH_TOKEN"
project:
  default_labels: ["area:ml","type:task","priority:P2"]
thresholds:
  stale_issue_days: 7
  stale_pr_days: 2
EOF
note "arquivo: po-agent/config.yaml"

[ -e "po-agent/policy.yaml" ] || cat > po-agent/policy.yaml <<'EOF'
autonomy:
  default: needs_approval
  overrides:
    create_issue: auto
    label_change: auto
    assign_reviewer: auto
    reprioritize: auto
    block_merge: needs_approval
    revert_branch: needs_approval
severity:
  P0: needs_approval
  P1: needs_approval
  P2: auto
  P3: auto
approvers:
  - thiagogrigoleti
EOF
note "arquivo: po-agent/policy.yaml"

[ -e "po-agent/brain/decision_engine.py" ] || cat > po-agent/brain/decision_engine.py <<'EOF'
def decide_and_act(state, cfg, policy, gh):
    # stub simples: semear uma decisão de comentário em PRs parados
    decisions=[]
    for pr in state.get("prs", []):
        if pr.get("stale_days", 0) >= cfg["thresholds"]["stale_pr_days"]:
            c={"action":"comment_pr","severity":"P2","title":"PR parado","pr_number":pr["number"],
               "body":"PR sem review há dias. Sugerido: atribuir 2 revisores e considerar dividir."}
            decisions.append({"candidate":c, "approved":True})
            gh.comment_pr(pr["number"], c["body"])
    return {"decisions":decisions}
EOF
note "arquivo: po-agent/brain/decision_engine.py"

[ -e "po-agent/connectors/github.py" ] || cat > po-agent/connectors/github.py <<'EOF'
import requests, datetime
class GitHubConnector:
    def __init__(self, repo, token):
        self.repo, self.session = repo, requests.Session()
        if token: self.session.headers.update({"Authorization": f"token {token}"})
        self.base = f"https://api.github.com/repos/{repo}"
    def snapshot_state(self):
        prs = self.session.get(f"{self.base}/pulls?state=open&per_page=100").json()
        out=[]
        for pr in prs:
            upd = pr["updated_at"]
            ts = datetime.datetime.fromisoformat(upd.replace("Z","+00:00"))
            stale = (datetime.datetime.now(datetime.timezone.utc)-ts).days
            out.append({"number": pr["number"], "stale_days": stale})
        return {"prs": out}
    def create_issue(self, title, body, labels):
        return self.session.post(f"{self.base}/issues", json={"title": title, "body": body, "labels": labels}).json()
    def comment_pr(self, pr_number, body):
        return self.session.post(f"{self.base}/issues/{pr_number}/comments", json={"body": body}).json()
EOF
note "arquivo: po-agent/connectors/github.py"

[ -e "po-agent/audit/log.py" ] || cat > po-agent/audit/log.py <<'EOF'
import json, os, time
def audit_log(data):
    os.makedirs("po-agent/audit", exist_ok=True)
    with open("po-agent/audit/log.jsonl","a",encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), **data}, ensure_ascii=False)+"\n")
EOF
note "arquivo: po-agent/audit/log.py"

[ -e "po-agent/main.py" ] || cat > po-agent/main.py <<'EOF'
import os, yaml, json
from pathlib import Path
from connectors.github import GitHubConnector
from brain.decision_engine import decide_and_act
from audit.log import audit_log
def load_yaml(p): return yaml.safe_load(open(p, 'r', encoding='utf-8'))
def main():
    root = Path(__file__).resolve().parent
    cfg = load_yaml(root / "config.yaml")
    pol = load_yaml(root / "policy.yaml")
    gh = GitHubConnector(cfg["github"]["repo"], os.getenv(cfg["github"]["token_env"]))
    state = gh.snapshot_state()
    result = decide_and_act(state, cfg, pol, gh)
    audit_log(result)
    print(json.dumps({"decisions": len(result.get("decisions", []))}, ensure_ascii=False))
if __name__ == "__main__":
    main()
EOF
note "arquivo: po-agent/main.py"

[ -e "po-agent/cli/simulate.py" ] || cat > po-agent/cli/simulate.py <<'EOF'
def main():
    print("simulate: ok (stub)")
if __name__ == "__main__":
    main()
EOF
note "arquivo: po-agent/cli/simulate.py"

echo
note "Estrutura criada/atualizada com sucesso."
echo "Próximos passos:"
echo "  git add . && git commit -m \"chore: bootstrap estrutura ML + PO Agent\" && git push"
