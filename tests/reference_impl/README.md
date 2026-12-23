# Frozen NumPy reference implementation

`simulator.py` and `lithography.py` are byte-for-byte copies of `src/` from
this repository's `main` revision before the shared implementation:

```
3971ccfa8fa94195d920cbdd99bfa083a5a27ce3
```

They preserve the original NumPy/SciPy computation and command line. They do
not import the shared implementation in `src/`. Keep these files frozen:
backend additions and refactoring belong in `src/`, so the reference remains
an independent check. Any deliberate reference update should document its
source revision and reason here.

The original license and attribution comments are retained. The repository's
`LICENSE` and `NOTICE` also apply to these copies.

`tests/test_reference_impl.py` compares the shared NumPy, JAX eager/JIT, and PyTorch eager
implementations against this reference with `rtol=1e-14`, `atol=1e-15`.
It also checks the frozen implementation against `tests/reference.npz`, whose
images came from the older upstream model described in `docs/provenance.md`.
That fixture has not been regenerated from this copy.

From the repository root, run the original CLI directly:

```sh
python tests/reference_impl/lithography.py --self-test
python tests/reference_impl/lithography.py --size 64 --pixel-size-nm 8
```

Direct execution makes Python resolve `simulator` beside the reference CLI.
Tests import the model as `reference_impl.simulator`, so it can coexist with
the production `simulator` module without changing `sys.path` to select one.
