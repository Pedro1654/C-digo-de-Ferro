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
