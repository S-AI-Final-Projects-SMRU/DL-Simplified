# R42-T010: Saved image pipeline interface

This CPU-only teaching example saves a small pipeline configuration as JSON and reloads it before prediction. It validates the configuration schema version and 4×4 grayscale input contract before returning a score and binary label for each stable record ID. The fixture contains six synthetic images: three all-zero images labelled 0 and three white-diagonal images labelled 1. Each has a unique record ID and group ID.

The score is the pixel sum divided by 255 × 16. The saved threshold is 0.25; zeros score 0 and white diagonals score 0.25. Reloaded scores must match within 1e-12 and labels exactly.

Train, validation, and test IDs are explicit and disjoint (4/1/1). No model is trained, no training data or credentials are needed at inference, and this fixture is not Food-101. This verifies a small pipeline interface only; it is not evidence of real-world or clinical performance. Configuration is JSON and no pickle is loaded.

Run offline with Python's standard library:

```sh
python3 -m unittest discover -s course-labs/r42-t010 -p "test_*.py"
```

