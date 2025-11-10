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
