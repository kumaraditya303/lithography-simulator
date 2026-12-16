# Feedback on wheel variants in uv

First observed with uv 0.13.15 (tag commit
`4beab086383cda16c11141168a697f9ef11197db`) on macOS arm64. Findings 1 to 3
reproduce identically on x86-64-v3 Linux with uv 0.13.15 and 0.13.16. Findings
1, 3, 4 and 5 were then checked with `--variants-target`, new in 0.13.16. A
target file stands in for CPU detection, so the v4 + MKL wheels could be
installed on a host without AVX-512.

Nothing here has been reported upstream. The
[tracking issue](https://github.com/astral-sh/uv/issues/22043) says only the pip
interface is currently supported, so findings 1 and 2 may be known gaps. A
[draft comment](uv-issue-22043-comment.md) for that issue has been prepared from
this page.

| Script | Findings | Transcripts |
|---|---|---|
| [`reproduce.sh`](../experiments/stage0/reproduce.sh) | 1 to 3 | [macOS, 0.13.15](../experiments/stage0/results/uv-0.13.15-macos-arm64.txt), [Linux, 0.13.15](../experiments/stage0/results/uv-0.13.15-linux-x86_64.txt), [Linux, 0.13.16](../experiments/stage0/results/uv-0.13.16-linux-x86_64.txt) |
| [`variants-target.sh`](../experiments/stage0/variants-target.sh) | 1, 3, 4, 5 | [Linux, 0.13.16](../experiments/stage0/results/uv-0.13.16-variants-target-linux-x86_64.txt) |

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

The same happens when only the variant target changes. A script environment
created with an OpenBLAS target is reused, still with OpenBLAS, when
`UV_VARIANTS_TARGET` names a v4 + MKL target (uv 0.13.16).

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

On Linux x86-64 the same command fails with a different message, for both
`--python 3.12` and `--python 3.14`. The message contradicts its own hint:

```text
cause: Because numpy==2.5.4 has no wheels with a matching Python version tag
(e.g., `cp312`) and you require numpy==2.5.4, [...] unsatisfiable.
hint: Wheels are available for `numpy` (v2.5.4) with the following Python ABI
tags: `cp312`, `cp313`, `cp314`, `cp315`
```

## 3. NumPy's CPU provider is skipped, SciPy's is not (P0)

NumPy's `variants.json` names its provider entry point explicitly
(`x86_64_variant_provider.plugin:X8664Plugin`). SciPy's gives only the package.
uv matches the built-in x86-64 and AArch64 providers against the default entry
point, so it logs `Skipping unsupported wheel variant provider` for NumPy only.
The log is the same on x86-64 Linux, where the skipped provider is the one that
would decide NumPy's CPU level.

**Likely consequence, not tested:** on an x86-64-v4 Linux machine, automatic
detection would select v4 + MKL for SciPy but OpenBLAS for NumPy. Confirming
this still needs a v4 host. Whether the wheel metadata or uv should change is a
question for both maintainers.

**Not affected:** with a `--variants-target` file, both packages get
`x8664v4_mkl` and nothing is skipped. The file replaces the providers, so the
mismatch can only come from detection.

## 4. The MKL wheels install without MKL (P0)

The wheels declare `mkl; "blas_lapack::provider::mkl" in variant_properties`.
uv accepts this marker but evaluates it as false
([#23374](https://github.com/astral-sh/uv/pull/23374): evaluation is deferred),
and the v4 + MKL wheels do not bundle MKL.

Confirmed with uv 0.13.16 and a v4 + MKL target file. Only `numpy` and `scipy`
are installed. NumPy's `_umath_linalg` needs `libmkl_intel_ilp64.so.3`,
`libmkl_intel_thread.so.3`, `libmkl_core.so.3` and `libiomp5.so`, and SciPy's
`_flapack` needs `libmkl_rt.so.3`. None of them is found. With `uv run`,
importing NumPy fails:

```text
Original error was: libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

The import fails while the library is loading, before any AVX-512 code runs. A
real v4 host would therefore fail the same way. This was P1 while it was only
inferred from the source. It is P0 now that the environment is known to be
broken, and nothing warns at install time.

- **Expected:** install `mkl`, or until markers are evaluated, do not select a
  variant whose dependencies depend on its own properties, or warn.
- **Tracker item:** "Evaluate variant markers against the selected wheel".
- **Workaround:** install `mkl==2026.*` from PyPI yourself, with `uv pip` or as
  an inline script dependency. The wheels' `RUNPATH` finds it in the
  environment's `lib/`. The libraries were verified to resolve and load, but
  NumPy could not be run without AVX-512. It adds about 956 MB, and cannot be
  limited to hosts that get the MKL variant. Or avoid MKL with a target file.
  See [mkl-not-installed.md](mkl-not-installed.md).

## 5. Choosing a variant (P0 in 0.13.15, mostly addressed in 0.13.16)

uv 0.13.15 had no option to prefer, require or exclude a property, or to cap the
CPU level. A direct wheel URL was the only way to get NumPy's OpenBLAS build on
macOS. It does not exercise automatic selection.

[`--variants-target`](https://github.com/astral-sh/uv/pull/23527)
(`UV_VARIANTS_TARGET`) is in uv 0.13.16, and it covers this. Its TOML file lists
the supported properties for each namespace and feature, in order of preference:

```toml
[x86_64]
level = ["v3", "v2", "v1"]

[blas_lapack]
provider = ["openblas"]
```

Tried on Linux x86-64:

| Target | `uv pip install` | `uv run` |
|---|---|---|
| v4 levels, `mkl` then `openblas` | v4 + MKL for both | v4 + MKL for both, then finding 4 |
| v3 levels, `openblas` | OpenBLAS for both | OpenBLAS for both |
| `blas_lapack` only, `mkl` then `openblas` | OpenBLAS for both | not tried |

Remaining points:

- The option is missing from `uv pip install --help` and `uv run --help`.
- A namespace left out of the file counts as unsupported, as the PR documents.
  That is easy to get wrong. In the last row, MKL was preferred but OpenBLAS was
  chosen without any message, because the MKL wheels also need `x86_64::level`.
  A hint naming the unmatched namespace would help.
- Changing the target does not replace an existing environment (finding 1).
- The file format is specific to uv. The PR expects a standard format later.

## Smaller points

- An unknown schema is only reported at debug level when the metadata parses.
- uv does not log the detected `x86_64::level` or other provider output, even
  with `-vv`, so a selection cannot be explained from the log.
- `uv run` picked Python 3.15 on this host, for which the channel has no macOS
  arm64 SciPy wheel. With an `explicit` index there is no fallback to PyPI, so
  `lithography_variants.py` is limited to Python 3.14 and older.
