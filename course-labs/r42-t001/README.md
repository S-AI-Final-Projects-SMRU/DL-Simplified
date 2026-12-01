# R42-T001: Fashion-MNIST image contract smoke fixture

This standard-library-only example validates record IDs, group IDs, 4×4
grayscale pixel matrices and binary labels. It reports each error with the
record ID, field and reason; it never silently drops an input record.

`fixture.json` contains six **synthetic** examples: three all-zero images with
label 0 and three white-diagonal images with label 1. The fixture verifies
input handling only. It is not Fashion-MNIST and says nothing about model
accuracy or real-world performance. Group IDs are included so a later data
split can keep related examples together.

Run from this directory:

```sh
python3 -m unittest -v
```
