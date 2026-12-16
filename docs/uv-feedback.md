# Feedback on wheel variants in uv

Observed with uv 0.13.15 (tag commit `4beab086383cda16c11141168a697f9ef11197db`)
on macOS arm64. Nothing here has been reported upstream. The
[tracking issue](https://github.com/astral-sh/uv/issues/22043) says only the pip
interface is currently supported, so findings 1 and 2 may be known gaps.

Findings 1 to 3 are reproduced by [`reproduce.sh`](../experiments/stage0/reproduce.sh).

## 1. Script environments ignore a change of variant settings (P0)

`uv run` reuses a script's environment whenever the installed versions satisfy
its requirements, without considering which wheel would be selected now:

```sh
uv run probe.py                                                        # ordinary wheels
uv run --preview-features wheel-variants --index "$INDEX" probe.py     # still ordinary
uv run --preview-features wheel-variants --index "$INDEX" --reinstall probe.py  # variants
uv run probe.py                                                        # still variants
```

There is no message in either direction. `--refresh` does not help. The last
line matters most: a script that has no variant settings keeps running
experimental wheels. `uv pip install` also keeps the installed wheel in the same
situation.

- **Expected (design request):** replace the wheel, or at least say that the
  environment was reused with a different variant.
- **Workaround:** put the settings in the inline metadata of a separate script
  file, as `experiments/lithography_variants.py` does, or pass `--reinstall`.
- **Related:** draft [#22758](https://github.com/astral-sh/uv/pull/22758)
  rechecks installed variants, but says a compatible one is still kept, so it
  does not appear to cover this.

## 2. Scripts and projects with variant-only releases cannot be locked (P1)

`uv run` installs from inline metadata, but `uv lock --script` on the same file,
and `uv lock` on an equivalent project, fail with "only unsupported wheel
variants". The message does not say that locking is what is unsupported.
Workaround: do not lock.

## 3. NumPy's CPU provider is skipped, SciPy's is not (P0)

NumPy's `variants.json` names its provider entry point explicitly
(`x86_64_variant_provider.plugin:X8664Plugin`). SciPy's gives only the package.
uv matches the built-in x86-64 and AArch64 providers against the default entry
point, so it logs `Skipping unsupported wheel variant provider` for NumPy only.

**Likely consequence, not tested:** on an x86-64-v4 Linux machine uv would select
v4 + MKL for SciPy but OpenBLAS for NumPy. The skip was observed here; the
resulting selection needs a v4 host. Whether the wheel metadata or uv should
change is a question for both maintainers.

## 4. The MKL dependency is probably not installed (P1)

The wheels declare `mkl; "blas_lapack::provider::mkl" in variant_properties`.
uv 0.13.15 accepts this marker, but its source evaluates it as false, and the
v4 + MKL wheels do not bundle MKL. They would then install without their BLAS
library. This is from reading the source and has not been tested. The tracker
lists variant marker evaluation as unfinished.

## 5. Choosing a variant (P0)

uv 0.13.15 has no option to prefer, require or exclude a property, or to cap the
CPU level. A direct wheel URL was the only way to get NumPy's OpenBLAS build on
macOS. It does not exercise automatic selection.

[`--variants-target`](https://github.com/astral-sh/uv/pull/23527) has been merged
but is not in 0.13.15. As described, its file lists the supported properties in
order, which should cover BLAS selection and CPU caps. Still open: whether it
applies to `uv run`, and how it interacts with finding 1.

## Smaller points

- An unknown schema is only reported at debug level when the metadata parses.
- `uv run` picked Python 3.15 on this host, for which the channel has no macOS
  arm64 SciPy wheel. With an `explicit` index there is no fallback to PyPI, so
  `lithography_variants.py` is limited to Python 3.14 and older.
