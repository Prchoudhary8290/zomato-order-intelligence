import re
from pathlib import Path

api_src = Path("api/main.py").read_text()
assert "DummyClassifier" not in api_src, "DummyClassifier fallback found"
assert "DummyRegressor" not in api_src, "DummyRegressor fallback found"
assert "eval(" not in api_src, "Unsafe eval() call found"

secret_patterns = [
    r"AKIA[0-9A-Z]{16}",
    r"ghp_[A-Za-z0-9]{36}",
    r"-----BEGIN (RSA|EC|OPENSSH) PRIVATE KEY-----",
    r"sk-[A-Za-z0-9]{32,}"
]
for p in Path(".").rglob("*.py"):
    if ".git" in p.parts or ".venv" in p.parts:
        continue
    txt = p.read_text(errors="ignore")
    for pat in secret_patterns:
        assert not re.search(pat, txt), f"Potential secret matched in {p}"

print("SECURITY_SECRET_AND_NO_FALLBACK_OK")
