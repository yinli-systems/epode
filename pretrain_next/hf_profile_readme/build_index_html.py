# Rebuild the static README Spaces' index.html (what the org/profile card actually shows) from README.md, pre-rendered to HTML
# (no CDN script), keep the original CSS; upload with a parent-commit check. .
import re, sys, hashlib
from markdown_it import MarkdownIt
from huggingface_hub import HfApi, hf_hub_download
md_r = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
for repo, tokf in (("epode-ai/README", "/opt/hf_home/token_epode_ai"), ("Epode/README", None)):
    a = HfApi(token=open(tokf).read().strip()) if tokf else HfApi()
    info = a.space_info(repo)
    d = f"/opt/tmp/idx_build_{repo.split('/')[0]}"
    readme = open(hf_hub_download(repo, "README.md", repo_type="space", local_dir=d, force_download=True, token=a.token)).read()
    old = open(hf_hub_download(repo, "index.html", repo_type="space", local_dir=d, force_download=True, token=a.token)).read()
    body = re.sub(r"^---\n.*?\n---\n", "", readme, count=1, flags=re.S)
    head = old[:old.index("<body>")]
    html = (head + '<body><base target="_blank"><main id="c">\n' + md_r.render(body) + "</main></body></html>\n")
    assert "Language modelling on held-out text" in html and "<table>" in html and "marked" not in html.split("<body>")[1]
    out = f"{d}/index_new.html"; open(out, "w").write(html)
    c = a.upload_file(path_or_fileobj=out, path_in_repo="index.html", repo_id=repo, repo_type="space", parent_commit=info.sha,
                      commit_message="Card: pre-render README.md into index.html (current content, no CDN script)")
    back = open(hf_hub_download(repo, "index.html", repo_type="space", local_dir=d + "_chk", force_download=True, token=a.token)).read()
    print(repo, "PUBLISHED", c.commit_url, "bytes", len(html), "verify", back == html)
