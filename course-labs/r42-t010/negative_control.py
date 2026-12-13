"""An intentionally incorrect expected label must fail."""
import json
from pathlib import Path
from pipeline import DEFAULT_CONFIG, predict
records = json.loads(Path(__file__).with_name("fixture.json").read_text(encoding="utf-8"))
actual = predict(records, DEFAULT_CONFIG)[-1]["label"]
expected = 0
print(f"record_id=t010-06 expected={expected} actual={actual}")
assert actual == expected, "deliberately incorrect expected label"

