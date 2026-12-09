# R42-T001: Fashion-MNIST image contract smoke fixture

Tested with Python 3.13.18. This example uses only the Python standard
library. It validates record IDs, group IDs, 4×4 grayscale pixel matrices
and binary labels. It reports each error with the record ID, field and
reason; it never silently drops an input record.

`fixture.json` contains six **synthetic** examples: three all-zero images
with label 0 and three white-diagonal images with label 1. The fixture
verifies input handling only. It is not Fashion-MNIST and says nothing about
model accuracy or real-world performance. Group IDs are included so a later
data split can keep related examples together. This validator does not split
records because its scope is input-contract checking. A downstream split
must keep each group intact; for example, assign group-a to train, group-b
to validation and group-c to test. That keeps all six records isolated by
group, although this fixture is not label-stratified across all three splits.

Run from this directory:

```sh
python3 -m unittest -v
```
