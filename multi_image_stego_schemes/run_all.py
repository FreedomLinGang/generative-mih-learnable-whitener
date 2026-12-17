"""Run Scheme A / B / C demos sequentially."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scheme_a_noise_payload.run_demo import main as main_a
from scheme_b_midas_inn.run_demo import main as main_b
from scheme_c_dual_flow.run_demo import main as main_c


if __name__ == "__main__":
    print("=" * 60)
    print("Running Scheme A: Noise Payload")
    print("=" * 60)
    main_a()
    print()
    print("=" * 60)
    print("Running Scheme B: MIDAS-style Residual / INN")
    print("=" * 60)
    main_b()
    print()
    print("=" * 60)
    print("Running Scheme C: Dual Flow Pack (N=48)")
    print("=" * 60)
    main_c()
    print()
    print("All done. See outputs/scheme_a, scheme_b, scheme_c")
