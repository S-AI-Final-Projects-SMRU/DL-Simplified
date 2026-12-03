# R42-T002: Group-aware split manifest

This bounded example builds a deterministic train/validation/test manifest for six **synthetic 4×4 grayscale images**. Three all-zero images have label `0`; three images with a white (255) diagonal have label `1`. Each row contains `record_id`, `group_id`, `pixels`, and `label`.

`pipeline.py` keeps every `group_id` and any supplied `user_id` in one split, assigns each record exactly once, and validates that the manifest has no repeated, missing, or unknown IDs. If records include timestamps, it creates contiguous chronological splits and raises an error when group/user isolation makes a chronological split impossible. For this six-record fixture, equal split fractions put two records (one per label) into each split. The standard-library implementation uses a fixed default seed (`0`), so it runs offline on CPU. The checked-in `manifest.json` records the exact record IDs produced for this fixture.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r42-t002 -p "test_*.py"
```

These examples are synthetic pipeline verification data, not the real NEU steel surface defects dataset. They support no real-world performance or accuracy claim. No real data or optional data extension is included.
