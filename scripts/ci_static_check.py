from pathlib import Path

api_src = Path("api/main.py").read_text()
assert "DummyClassifier" not in api_src, "DummyClassifier fallback found"
assert "DummyRegressor" not in api_src, "DummyRegressor fallback found"
assert "eval(" not in api_src, "Unsafe eval() call found"
print("SECURITY_AND_CONTRACT_OK")
