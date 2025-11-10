# scripts/ml/check_mvp.py
from __future__ import annotations
import json, sys, importlib, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # ajusta: scripts/ml -> ml-engine -> repo root
OK = "[OK]"
WARN = "[WARN]"
ERR = "[ERR]"

def p(status, msg):
    print(f"{status} {msg}")

def must_exist(path: Path, critical=True):
    if path.exists():
        p(OK, f"Found: {path}")
        return True
    else:
        p(ERR if critical else WARN, f"Missing: {path}")
        return False

def main():
    try:
        repo = ROOT
        p(OK, f"Repo root = {repo}")

        # Paths esperados
        paths = {
            "vocab": repo/"ml-engine/src/ironcode2_ml/features/vocab_ast.json",
            "labels_py": repo/"ml-engine/src/ironcode2_ml/features/labels.py",
            "label_map": repo/"ml-engine/src/ironcode2_ml/features/label_map.json",
            "graph_builder": repo/"ml-engine/src/ironcode2_ml/features/graph_builder.py",
            "gnn_model": repo/"ml-engine/src/ironcode2_ml/models/gnn/gnn_model.py",
            "batch_processor": repo/"ml-engine/src/ironcode2_ml/inference/batch_processor.py",
            "repo_scanner": repo/"ml-engine/src/ironcode2_ml/inference/repo_scanner.py",
            "pipeline_loader": repo/"ml-engine/src/ironcode2_ml/inference/pipeline_loader.py",
            "scan_cli": repo/"ml-engine/src/ironcode2_ml/inference/scan_cli.py",
            "pipeline_yaml": repo/"ml-engine/configs/pipeline.mini.yaml",
            "samples_dir": repo/"samples/php",
        }

        for k, v in paths.items():
            must_exist(v, critical=(k not in {"samples_dir"}))

        # Parse YAML/JSON leves
        try:
            import yaml
            with open(paths["pipeline_yaml"], "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            p(OK, f"YAML parsed: {paths['pipeline_yaml']}")
        except Exception as e:
            p(ERR, f"YAML parse failed: {e}")

        try:
            with open(paths["vocab"], "r", encoding="utf-8") as f:
                vocab = json.load(f)
            assert "unknown" in vocab
            p(OK, f"vocab_ast.json OK (size={len(vocab)})")
        except Exception as e:
            p(ERR, f"vocab_ast.json invalid: {e}")

        try:
            with open(paths["label_map"], "r", encoding="utf-8") as f:
                lm = json.load(f)
            ids = [k for k in lm.keys() if k.isdigit()]
            assert set(ids) == set([str(i) for i in range(7)]), "label ids must be 0..6"
            p(OK, "label_map.json OK (0..6)")
        except Exception as e:
            p(ERR, f"label_map.json invalid: {e}")

        # Import smoke test
        sys.path.append(str(repo/"ml-engine/src"))
        try:
            import ironcode2_ml.features.labels as labels
            import ironcode2_ml.features.graph_builder as gb
            import ironcode2_ml.models.gnn.gnn_model as gnn_mod
            import ironcode2_ml.inference.batch_processor as bp
            import ironcode2_ml.inference.repo_scanner as rs
            import ironcode2_ml.inference.pipeline_loader as pl
            p(OK, "Imports OK (labels, graph_builder, gnn_model, batch_processor, repo_scanner, pipeline_loader)")
        except Exception as e:
            p(ERR, f"Import failed: {e}")
            traceback.print_exc()

        # Checagem de config mínima
        required_cfg_keys = ["labels", "graph", "encoder", "gnn", "fusion", "pipeline", "batch_processor", "detector"]
        missing = [k for k in required_cfg_keys if k not in cfg]
        if missing:
            p(ERR, f"Missing keys in pipeline.mini.yaml: {missing}")
        else:
            p(OK, "pipeline.mini.yaml has all required top-level keys")

        # Checkpoints (apenas aviso)
        enc_ckpt = Path(cfg.get("encoder", {}).get("checkpoint", ""))
        gnn_ckpt = Path(cfg.get("gnn", {}).get("checkpoint", ""))
        fus_mode = cfg.get("fusion", {}).get("mode", "weighted")
        fus_ckpt = Path(cfg.get("fusion", {}).get("mlp", {}).get("checkpoint", ""))

        for ck, path in [("encoder", enc_ckpt), ("gnn", gnn_ckpt), ("fusion-mlp", fus_ckpt)]:
            if path and path != Path(""):
                if (repo / path).exists():
                    p(OK, f"Checkpoint ready: {ck} -> {path}")
                else:
                    p(WARN, f"Checkpoint missing (MVP ainda roda sem): {ck} -> {path}")

        # Samples
        if paths["samples_dir"].exists():
            files = list(paths["samples_dir"].rglob("*.php"))
            p(OK if files else WARN, f"samples/php count={len(files)}")
        else:
            p(WARN, "samples/php missing (recomendado para demo)")

        p(OK, "MVP check finished.")
        return 0
    except Exception as e:
        p(ERR, f"Unexpected: {e}")
        traceback.print_exc()
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
