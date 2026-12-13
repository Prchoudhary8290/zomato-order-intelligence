from pathlib import Path
from mlops.release_gate import evaluate_release_gates

def run_release_audit():
    res = evaluate_release_gates()
    Path("reports/partE_release_audit.md").write_text(f"# Part E Release Audit\n- Passed: `{res.get('passed')}`\n- Missing artifacts: `{res.get('missing_artifacts', [])}`\n", encoding="utf-8")
    return res

if __name__ == "__main__":
    print(run_release_audit())
