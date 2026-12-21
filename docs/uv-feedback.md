# Feedback on wheel variants in uv

This page lists what got in the way while running
[`src/lithography.py`](../src/lithography.py) with the settings in
[`uv.toml`](../uv.toml): NumPy 2.5.4 and SciPy 1.18.1 from the WheelNext variant
index, selected by `uv run`.

| | Finding | Effect here | Seen with |
|---|---|---|---|
| 1 | A script environment is reused after the variant settings change | The benchmark compares the wrong wheels unless `--reinstall` is passed | A |
| 2 | A first run with the default interpreter fails | Every README command needs `--python 3.13` | A |
| 3 | The "not at the requested version" hint is wrong | Four different failures point at the same wrong cause | A, C |
| 4 | `uv lock --script` fails | The script cannot be locked | A, B |
| 5 | NumPy's CPU provider is skipped, SciPy's is not | NumPy's x86-64-v3 variant cannot be installed | A, C |
| 6 | Nothing in the output or the help mentions variants | The script has to report the variant itself | A |
| 7 | A variant installs without its own dependency | Importing NumPy fails | B, C |
| 8 | A rejected variant is not named | The cause of finding 5 was only visible with `-v` | C |

The three setups:

| | uv | Host | Date | Wheels |
|---|---|---|---|---|
| A | 0.14.0 | macOS arm64 | 18 December 2026 | Variant index |
| B | 0.13.16 | Linux x86-64 | 18 December 2026 | Variant index |
| C | 0.14.0 | Linux x86-64 | 19 December 2026 | `x8664v3_openblas64` wheels built for the [benchmark](variant-benchmark.md#3-benchmark-one-shared-openblas), from a local index |

Finding 7 is reported as
[#23931](https://github.com/astral-sh/uv/issues/23931). The others have not been
reported upstream. The
[tracking issue](https://github.com/astral-sh/uv/issues/22043) says only the pip
interface is supported so far, so findings 1 and 4 may be known gaps.

## 1. A script environment is reused after the variant settings change

`uv run` keeps a script's environment when the installed versions satisfy the
requirements. It does not check which wheel it would select now.

```console
$ uv run --python 3.13 src/lithography.py                         # variant: accelerate
$ uv run --python 3.13 --no-config src/lithography.py             # still the variant
$ uv run --python 3.13 --no-config --reinstall src/lithography.py # ordinary wheel
$ uv run --python 3.13 src/lithography.py                         # still the ordinary wheel
```

There is no message in either direction. The second and fourth commands are the
ones a benchmark comparison uses, so without `--reinstall` both columns of a
comparison between variant and PyPI wheels would measure the same wheels.

- **Request:** replace the wheels when the selection would differ, or print a
  line saying that the environment was reused with a different variant.
- **Workaround:** `--reinstall` on the first run after any change. The script
  prints the variant of each package so that a stale environment is visible.

The same settings also apply to other commands run in this directory. The test
command in the README, `uv run --no-project --with numpy==2.5.4 ...`, installs
the variant wheels because of `uv.toml`, again without saying so.

## 2. A first run with the default interpreter fails

On this host uv's default interpreter is CPython 3.15. The index has no macOS
arm64 SciPy wheel for 3.15, so a first `uv run src/lithography.py` fails:

```text
error: No solution found when resolving script dependencies
  cause: Because scipy==1.18.1 has no wheels with a matching platform tag
  (e.g., `macosx_27_0_arm64`) and you require scipy==1.18.1, [...] unsatisfiable.
hint: Wheels are available for `scipy` (v1.18.1) on the following platforms:
  `linux_x86_64`, `macosx_15_0_x86_64`
```

CPython 3.13 is installed and satisfies `requires-python`, and the index has
wheels for it. uv does not try it. A free-threaded interpreter fails in the same
way, with an accurate hint naming the available ABI tags.

Once an environment exists, `uv run src/lithography.py` without `--python`
works, because uv reuses the environment and its interpreter. So whether the
bare command works depends on what was run before.

- **Request:** when the chosen interpreter has no compatible wheel and another
  installed interpreter in `requires-python` has, either use it or name it in
  the hint.
- **Workaround:** `--python 3.13` on every command.

## 3. The "not at the requested version" hint is wrong

Each of these failures also prints this hint:

```text
hint: `numpy` was found on https://wheelnext.github.io/variants-index/v0.2.0/,
but not at the requested version (numpy==2.5.4). A compatible version may be
available on a subsequent index (e.g., https://pypi.org/simple). [...] use
`--index-strategy unsafe-best-match` [...]
```

The index does have 2.5.4. What is missing is a wheel for the interpreter or
platform. The hint appears for:

- CPython 3.15 on macOS arm64 (no platform wheel);
- free-threaded CPython 3.14 (no `cp314t` wheel);
- `uv lock --script` (finding 4);
- a local index whose only NumPy 2.5.4.post1 wheel was rejected for its variant
  (finding 5), where the hint says the version is not on that index.

**Request:** say that the version exists on the first index but has no
compatible wheel there.

A related limit: `uv.toml` has no way to tie a package to an index, so the
variant index comes first for every package it hosts. Inline `[tool.uv.sources]`
with an `explicit` index does that, but it puts the experimental settings in the
script itself, and then `--no-config` no longer switches back to PyPI.

## 4. `uv lock --script` fails

```console
$ uv lock --script src/lithography.py --python 3.13
error: No solution found when resolving dependencies
  cause: Because numpy==2.5.4 has only unsupported wheel variants and you
  require numpy==2.5.4, we can conclude that your requirements are unsatisfiable.
```

`uv run` resolves and installs the same requirements. The message does not say
that locking variant wheels is what is unsupported, and it is followed by the
hint from finding 3. In setup B the cause was different and
contradicted its own hint ("no wheels with a matching Python version tag (e.g.,
`cp312`)", then a list of tags that included `cp312`).

- **Request:** one message saying that variant wheels cannot be locked yet.
- **Workaround:** none. The script is run unlocked, with both versions pinned.

## 5. NumPy's CPU provider is skipped, SciPy's is not

The two packages describe the same providers differently in `variants.json`:

```json
"x86_64": {"plugin-api": "x86_64_variant_provider.plugin:X8664Plugin", "requires": ["x86_64-variant-provider"]}
"x86_64": {"requires": ["x86_64-variant-provider"]}
```

The first is NumPy's and the second is SciPy's. `aarch64` differs in the same
way. With `-v`, uv 0.14.0 still logs:

```text
DEBUG Skipping unsupported wheel variant provider `aarch64_variant_provider.plugin:AArch64Plugin` for namespace `aarch64`
DEBUG Skipping unsupported wheel variant provider `x86_64_variant_provider.plugin:X8664Plugin` for namespace `x86_64`
```

Only NumPy's metadata names that entry point, so the skipped provider is
NumPy's. It makes no difference on this Mac or on the benchmark host, where the
only variants that apply are `accelerate` and `openblas`.

**In setup C** a NumPy wheel with the properties
`x86_64 :: level :: v3` and `blas_lapack :: provider :: openblas64` was refused
on an AVX2 host, while the SciPy wheel with the same properties installed:

```text
error: No solution found when resolving dependencies
  cause: Because numpy==2.5.4.post1 has only unsupported wheel variants and you
  require numpy==2.5.4.post1, we can conclude that your requirements are unsatisfiable.
```

Removing the two `plugin-api` lines from NumPy's `pyproject.toml` and
rebuilding was enough: the wheel then installed. So the skipped provider makes
its whole namespace unsupported, and no NumPy variant with a CPU level can be
installed by uv as the fork stands.

**Not tested:** on an x86-64-v4 Linux host, automatic detection would
presumably select `x8664v4_mkl` for SciPy and `openblas` for NumPy. No such host
was available. With a `--variants-target` file both packages got `x8664v4_mkl`
on 0.13.16, so only detection is affected.

**Question:** should uv accept the explicit entry point for the providers it
builds in, or should NumPy's metadata drop it?

## 6. Nothing in the output or the help mentions variants

- A normal `uv run` prints `Installed 2 packages` and nothing about which
  variant was chosen. This is why `lithography.py` reads `variant.json` from the
  installed distributions and prints it.
- With `-v`, uv logs the skipped providers but not the properties it detected or
  the variant it ranked first, so a selection cannot be explained from the log.
- `--variants-target` is accepted by `uv run`, but the word "variant" does not
  appear in `uv run --help`, `uv help run` or `uv help pip install`.
- Two schemas are reported as unknown, at debug level only, though both parse:
  `v0.2.0.json` for the index's `variants.json` and `v0.0.3.json` for the
  wheels' `variant.json`.

**Request:** show the selected variant label next to the package on install
(for example `+ numpy==2.5.4 (accelerate)`), and log provider output at debug
level.

## 7. A variant installs without its own dependency

**MKL, setup B.** The index's v4 wheels declare `mkl; "blas_lapack::provider::mkl" in variant_properties`.
uv accepts the marker but evaluates it as false
([#23374](https://github.com/astral-sh/uv/pull/23374) defers evaluation), and
the wheels do not bundle MKL. With a target file naming v4 and MKL, only `numpy`
and `scipy` were installed and the import failed:

```text
Original error was: libmkl_intel_ilp64.so.3: cannot open shared object file: No such file or directory
```

The failure happens while the library loads, before any AVX-512 code runs, so a
real v4 host would fail in the same way. Nothing warns at install time.
Reported as [#23931](https://github.com/astral-sh/uv/issues/23931).

**OpenBLAS, setup C.** The same happens with the wheels built for the
benchmark, which declare
`scipy-openblas64; "blas_lapack::provider::openblas64" in variant_properties`.
uv installs `numpy` and `scipy` only, and the import fails with
`libscipy_openblas64_.so: cannot open shared object file`. Naming
`scipy-openblas64` in the install command is the workaround, and it is 9 MB
instead of MKL's 956 MB.

- **Request:** evaluate variant markers against the selected wheel. Until then,
  do not select a variant whose dependencies depend on its own properties, or
  warn.
- **Workaround for MKL:** add `mkl==2026.*` as an ordinary dependency, about
  956 MB on every host, or exclude MKL with a target file.

## 8. A rejected variant is not named

The error in finding 5 says "only unsupported wheel variants". It does not name
the wheel, the property that failed (`x86_64 :: level :: v3`) or the reason
(the provider was skipped). The reason is only in the `-v` log, as a line about
the provider and not about the wheel, and the hint that follows is the wrong
one from finding 3.

**Request:** name the variant label and the first unsupported property, for
example ``numpy-2.5.4.post1 (x8664v3_openblas64): no provider for `x86_64` ``.

## Other notes

- **One shared BLAS needs findings 5 and 7 fixed.** NumPy and SciPy each bundle
  an OpenBLAS and each start a pool of 64 threads. Wheels which share
  the OpenBLAS of `scipy-openblas64` have one pool, and the eigensolves of the
  focus sweep took 132 ms instead of 1173 ms at the default thread settings
  (one run, see the [README](../README.md#one-shared-openblas)). The shared
  library is a dependency that depends on the variant, so uv does not install
  it (finding 7), and uv has to select the same variant for both packages,
  which NumPy's metadata prevented (finding 5).
- **A local directory works as a variant index.** An `[[index]]` in a
  `uv.toml` whose `url` is a relative path, with one `index.html` and one
  `<name>-<version>-variants.json` per package, was read by
  `uv pip install --config-file` (0.14.0). The path is taken relative to the
  configuration file.
- **`--variants-target` worked** for choosing OpenBLAS over MKL and for capping
  the CPU level (0.13.16). A namespace left out of the file counts as
  unsupported. A file with only `[blas_lapack] provider = ["mkl", "openblas"]`
  therefore selects OpenBLAS without a message, because the MKL wheels also need
  `x86_64::level`. A hint naming the unmatched namespace would help.

## Reproducing

Findings 1 to 6, on macOS arm64:

```sh
uv run --python 3.13 src/lithography.py                           # 1
uv run --python 3.13 --no-config src/lithography.py               # 1
uv run --python 3.13 --no-config --reinstall src/lithography.py   # 1
uv run --python 3.15 src/lithography.py                           # 2, 3
uv run --python 3.14t src/lithography.py                          # 3
uv lock --script src/lithography.py --python 3.13                 # 4
uv run -v --python 3.13 --reinstall src/lithography.py --self-test 2>&1 |
  grep -iE 'variant|provider'                                     # 5, 6
```

Finish with `uv run --python 3.13 --reinstall src/lithography.py` to put the
variant wheels back.

Finding 7 needs a Linux x86-64 host and a `--variants-target` file naming v4
and MKL. Finding 8, and the Linux part of findings 5 and 7, need the
`x8664v3_openblas64` wheels, which are not published.
