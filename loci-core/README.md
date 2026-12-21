# loci-core

High-performance native primitives for the LOCI-DB spatiotemporal vector
database. The crate ships Hilbert encoding, temporal epoch sharding, spatial
utilities, novelty scoring, and batch WorldState preparation, exposed to
Python as the `loci_core` extension module.

## Install

Prebuilt wheels are published for:

- Linux `x86_64` and `aarch64` (manylinux)
- macOS `arm64`
- CPython 3.10, 3.11, and 3.12

```bash
pip install loci-core
```

Wheels bundle the compiled extension, so a Rust toolchain is not required.
NumPy is installed as a runtime dependency.

On platforms without a matching wheel, pip builds from the sdist and needs
Rust 1.83 or newer plus a CPython development install.

## Local development

```bash
# From the repository root
pip install maturin numpy
cd loci-core
maturin develop --release
python -c "import loci_core; print(loci_core.encode_hilbert_3d(0.1, 0.2, 0.3, 8))"
```

Build a wheel without installing it:

```bash
cd loci-core
maturin build --release --out dist
pip install dist/loci_core-*.whl
```

Pure-Rust unit and integration tests (no Python linkage):

```bash
cd loci-core
cargo test --release --no-default-features
```

`--no-default-features` drops the optional PyO3 `python` feature. That
feature is built with PyO3's `extension-module` flag, which leaves Python
symbols unresolved and cannot link a standalone test binary.

## Using the extension from loci-stdb

`loci-stdb` uses `loci_core` automatically when the package is importable
and otherwise falls back to the pure-Python implementations. From a clone:

```bash
uv sync --group native
# or
pip install -e ./loci-core
```

See [`PERFORMANCE.md`](PERFORMANCE.md) for Criterion timings.

## Publishing

`.github/workflows/loci-core-wheels.yml` builds the wheels and sdist on
pushes and pull requests that touch `loci-core/`. Upload to PyPI uses the
same trusted-publishing setup as `loci-stdb` (`pypi` / `testpypi`
environments, OIDC, `pypa/gh-action-pypi-publish`).

`loci-core` is versioned independently of `loci-stdb`. A GitHub release or
tag publishes `loci-core` only when the tag matches this crate's version
(`v0.3.0` or `loci-core-v0.3.0` for version `0.3.0`). Maintainers can also
run the workflow manually and choose TestPyPI or PyPI.

The PyPI project `loci-core` needs a trusted publisher for this repository
and workflow before the first upload.
