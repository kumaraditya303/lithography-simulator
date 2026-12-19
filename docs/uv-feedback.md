# Feedback on wheel variants in uv

This page lists what got in the way while running
[`src/lithography.py`](../src/lithography.py) with the settings in
[`uv.toml`](../uv.toml): NumPy 2.5.4 and SciPy 1.18.1 from the WheelNext variant
index, selected by `uv run`.

Findings 1 to 6 were run on 18 December 2026 with uv 0.14.0 on macOS arm64.
Finding 7 and the notes after it were last run with uv 0.13.16 on Linux x86-64
and have not been repeated on 0.14.0. Finding 7 is reported as
[#23931](https://github.com/astral-sh/uv/issues/23931); the others have not been
reported upstream.
The [tracking issue](https://github.com/astral-sh/uv/issues/22043) says only the
pip interface is supported so far, so findings 1 and 4 may be known gaps.

| | Finding | Effect here |
|---|---|---|
| 1 | A script environment is reused after the variant settings change | The benchmark compares the wrong wheels unless `--reinstall` is passed |
| 2 | A first run with the default interpreter fails | Every README command needs `--python 3.13` |
| 3 | The "not at the requested version" hint is wrong | Three different failures point at the same wrong cause |
| 4 | `uv lock --script` fails | The script cannot be locked |
| 5 | NumPy's CPU provider is skipped, SciPy's is not | The two packages may get different variants on a v4 host |
| 6 | Nothing in the output or the help mentions variants | The script has to report the variant itself |
| 7 | The MKL variant installs without MKL | Importing NumPy fails |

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
ones a benchmark comparison uses, so without `--reinstall` both columns of the
[README table](../README.md#benchmark) would measure the same wheels.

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
- `uv lock --script` (finding 4).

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
hint from finding 3. On Linux x86-64 with 0.13.16 the cause was different and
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

## 7. The MKL variant installs without MKL (uv 0.13.16, Linux)

The v4 wheels declare `mkl; "blas_lapack::provider::mkl" in variant_properties`.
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

- **Request:** evaluate variant markers against the selected wheel. Until then,
  do not select a variant whose dependencies depend on its own properties, or
  warn.
- **Workaround:** add `mkl==2026.*` as an ordinary dependency, about 956 MB on
  every host, or exclude MKL with a target file.

## What the benchmark adds

The [benchmark](../README.md#benchmark) found no speed difference between the
variant and PyPI wheels on an AVX2 host. Two of its causes concern uv:

- **One shared BLAS needs marker evaluation.** NumPy and SciPy each bundle an
  OpenBLAS and each start a pool of 64 threads. At the default thread settings
  the eigensolves of the focus sweep take about eight times longer than with
  `OPENBLAS_NUM_THREADS=32`. A shared OpenBLAS package would remove the second
  pool. It would be a dependency that depends on the variant, as in finding 7,
  and uv would have to select the same variant for both packages, as in
  finding 5.
- **`--variants-target` worked** for choosing OpenBLAS over MKL and for capping
  the CPU level (0.13.16). A namespace left out of the file counts as
  unsupported. A file with only `[blas_lapack] provider = ["mkl", "openblas"]`
  therefore selects OpenBLAS without a message, because the MKL wheels also need
  `x86_64::level`. A hint naming the unmatched namespace would help.

## Reproducing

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
