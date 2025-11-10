import json, os, time
def audit_log(data):
    os.makedirs("po-agent/audit", exist_ok=True)
    with open("po-agent/audit/log.jsonl","a",encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), **data}, ensure_ascii=False)+"\n")
