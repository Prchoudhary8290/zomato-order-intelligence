import re
import subprocess
import sys
from pathlib import Path

SCAN_DIRS = ["api", "src", "mlops", "scripts", "tests", ".github"]
SECRET_PATTERNS = [
    (r"AKIA[0-9A-Z]{16}", "AWS Access Key"),
    (r"ghp_[A-Za-z0-9]{36}", "GitHub Personal Access Token"),
    (r"sk-[A-Za-z0-9]{32,}", "Secret API Key"),
    (r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----", "Private Key")
]

issues = []
api_src = Path("api/main.py").read_text()
for forbidden in ("DummyClassifier", "DummyRegressor", "eval(", "exec("):
    if forbidden in api_src:
        issues.append(f"Forbidden token in api/main.py: {forbidden}")

ci_yml = Path(".github/workflows/ci.yml").read_text()
if "actions/checkout@v" in ci_yml or "actions/setup-python@v" in ci_yml:
    issues.append("Floating major action tag found in .github/workflows/ci.yml; pin to 40-char SHA")

for folder in SCAN_DIRS:
    p = Path(folder)
    if not p.exists():
        continue
    for fpath in p.rglob("*"):
        if fpath.is_file() and fpath.suffix in {".py", ".yml", ".yaml", ".md", ".json"}:
            txt = fpath.read_text(errors="ignore")
            for pat, label in SECRET_PATTERNS:
                if re.search(pat, txt):
                    issues.append(f"Potential {label} detected in {fpath}")

pip_chk = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
if pip_chk.returncode != 0:
    issues.append(f"pip check failed: {pip_chk.stdout} {pip_chk.stderr}")

if issues:
    print("SECURITY_SCAN_FAILED:", issues)
    sys.exit(1)
print("SECURITY_SECRET_AND_DEPENDENCY_SCAN_PASSED")
