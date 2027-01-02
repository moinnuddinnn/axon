"""Run POSIX Conv2D parity checks and wall-clock timings."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true", help="Linux sanitizer checks only")
    args = parser.parse_args()
    cc = shlex.split(os.environ.get("CC", "gcc"))
    cc += ["-I.", "-std=c17", "-Wall", "-Wextra", "-Werror", "-pthread", "-DAXON_PTHREADS"]
    if args.sanitize:
        cc += ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
               "-fno-omit-frame-pointer", "-no-pie"]
    else:
        cc += ["-O3"]
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "threads"
        subprocess.run(cc + ["tensor.c", "verification/conv_threads.c", "-o", exe],
                       cwd=Path(__file__).resolve().parents[1], check=True)
        subprocess.run([exe, "--check"] if args.sanitize else [exe], check=True)


if __name__ == "__main__":
    main()
