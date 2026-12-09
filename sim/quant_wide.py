"""Rerun the gate with 12 extra configs per format."""
import itertools
import quant

quant.GRIDS["int8"] += list(itertools.product((1, 2), (1e-4, 3e-4), (10, 50, 100)))
quant.GRIDS["fp16"] += list(itertools.product((1e-2, 3e-2), (3e-5, 1e-4), (5, 20, 100)))
quant.main()
