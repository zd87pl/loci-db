"""Install-time smoke check: import loci_core and run a couple of kernels."""

from __future__ import annotations

import loci_core
import numpy as np


def main() -> None:
    hilbert = loci_core.encode_hilbert_3d(0.1, 0.2, 0.3, 8)
    if not isinstance(hilbert, int):
        raise SystemExit(f"encode_hilbert_3d returned {type(hilbert)!r}, expected int")

    coords = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)
    batch = loci_core.batch_encode_hilbert_3d(coords, 8)
    if getattr(batch, "shape", None) != (1,):
        raise SystemExit(f"batch_encode_hilbert_3d shape {getattr(batch, 'shape', None)!r}")
    if int(batch[0]) != hilbert:
        raise SystemExit(f"batch encode {int(batch[0])} != scalar encode {hilbert}")

    epoch = loci_core.compute_epoch_id(1_700_000_000_000, 3_600_000)
    if not isinstance(epoch, int):
        raise SystemExit(f"compute_epoch_id returned {type(epoch)!r}, expected int")

    print(f"loci_core smoke ok ({loci_core.__file__})")


if __name__ == "__main__":
    main()
