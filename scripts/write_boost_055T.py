#!/usr/bin/env python
"""Build the 0.55T BOOST carotid sequence, run timing checks, report B1+rms, write .seq.

Usage
-----
    python scripts/write_boost_055T.py [--out boost_055T.seq]

Runs from the repo root with the project venv active (see README_pypulseq.md).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pypulseq as pp
from pyboost import build_boost_sequence, BoostParams, scanner_055T
from pyboost.safety import b1_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="boost_055T.seq", help="output .seq path")
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=120)
    ap.add_argument("--inversion", choices=["adiabatic", "block"],
                    default="adiabatic",
                    help="inversion pulse: adiabatic (B1-robust, for the scanner) "
                         "or block (for MRzero validation)")
    args = ap.parse_args()

    system = scanner_055T()
    params = BoostParams(nx=args.nx, ny=args.ny, inversion_kind=args.inversion)
    seq = build_boost_sequence(params, system)

    # 1. Timing --------------------------------------------------------------
    ok, errors = seq.check_timing()
    print(f"[timing]  check_timing: {'OK' if ok else f'{len(errors)} ERRORS'}")
    if not ok:
        for e in errors[:10]:
            print("   ", e)
        return 1

    # 2. Test report (TE/TR, flip angles, k-space, duration) -----------------
    print("\n[report]")
    print(seq.test_report())

    # 3. B1 (no es SAR) ----------------------------------------------------
    b1 = b1_report(seq)
    print(f"[B1]      B1+rms {b1['b1rms']:.3f} uT (peor 10 s {b1['b1rms_window']:.3f} uT), "
          f"B1 max {b1['b1_peak']:.2f} uT")
    print("[SAR]     NO COMPROBADO: usar la supervision del escaner")

    # 4. Write ---------------------------------------------------------------
    dur, n_blocks, _ = seq.duration()
    print(f"\n[write]   {n_blocks} blocks, {dur:.2f} s total "
          f"({dur / params.rr:.1f} RR intervals)")
    seq.write(args.out)
    print(f"[write]   wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
