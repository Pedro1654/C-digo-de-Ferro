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
