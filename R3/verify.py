"""Run the R3 release checks using only NumPy and the Python standard library."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Also rescore all 1,122 posterior files from the three release ZIPs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for check in ("verify_synthetic.py", "exp_b/verify.py", "benchmarks/verify.py",
                  "verification/verify.py"):
        print("\nRunning", check, flush=True)
        cmd = [sys.executable, "-B", str(root / check)]
        if check == "verify_synthetic.py" and args.archives:
            cmd.extend(["--archives", str(args.archives.resolve())])
        subprocess.run(cmd, cwd=root.parent, check=True)
    print("\nAll R3 synthetic release checks passed.")


if __name__ == "__main__":
    main()
