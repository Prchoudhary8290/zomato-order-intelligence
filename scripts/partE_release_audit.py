import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mlops.release_gate import evaluate_release_gates

if __name__ == "__main__":
    res = evaluate_release_gates()
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        sys.exit(1)
