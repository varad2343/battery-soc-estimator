"""Inject deliberate bugs one at a time and confirm the test suite fails.

Usage:  python tools/mutation_check.py

Each mutation replaces one exact source fragment, runs ``pytest -x``, records
which test failed first, and restores the original file (also on error).
Not collected by pytest (lives outside tests/).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MUTATIONS = [
    ("RC branch input gain uses a instead of (1 - a)",
     "soc_est/cell.py", "params.r1 * (1.0 - a) * current[k]", "params.r1 * a * current[k]"),
    ("Coulomb counter integrates with the wrong sign",
     "soc_est/estimators.py", "z[1:] = z0 - gain * np.cumsum", "z[1:] = z0 + gain * np.cumsum"),
    ("EKF measurement Jacobian has wrong sign on v1",
     "soc_est/estimators.py", "row = [float(self.p.ocv.slope(x[0])), -1.0]",
     "row = [float(self.p.ocv.slope(x[0])), 1.0]"),
    ("OCV slope drops the chain-rule factor c",
     "soc_est/ocv.py", "self.b * self.c * np.exp(-self.c * z)", "self.b * np.exp(-self.c * z)"),
    ("Joseph covariance update loses the K R K^T term",
     "soc_est/estimators.py", " + self.R * np.outer(K, K)", ""),
    ("bias column of the state Jacobian has the wrong sign",
     "soc_est/estimators.py", "[[1.0, 0.0, self.gain],", "[[1.0, 0.0, -self.gain],"),
]


def run_pytest() -> tuple[bool, str]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                          cwd=ROOT, capture_output=True, text=True)
    failed = [ln for ln in proc.stdout.splitlines() if ln.startswith("FAILED")]
    return proc.returncode == 0, failed[0] if failed else proc.stdout.strip().splitlines()[-1]


def main() -> int:
    caught = 0
    for desc, rel, old, new in MUTATIONS:
        path = ROOT / rel
        original = path.read_bytes()
        text = original.decode("utf-8")
        if text.count(old) != 1:
            print(f"[skip] {desc}: fragment not found exactly once in {rel}")
            continue
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            passed, info = run_pytest()
        finally:
            path.write_bytes(original)
        status = "SURVIVED" if passed else "caught"
        caught += not passed
        print(f"[{status}] {desc}\n          {info}")
    print(f"{caught}/{len(MUTATIONS)} mutations caught")
    return 0 if caught == len(MUTATIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
