"""Compare the native Conv2D dispatch with a separately compiled scalar build."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="skip timings")
    parser.add_argument("--sanitize", action="store_true", help="Linux ASan and UBSan checks")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cc = shlex.split(os.environ.get("CC", "gcc"))
    cc += ["-I.", "-std=c17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
    if args.sanitize:
        cc += ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
               "-fno-omit-frame-pointer", "-fno-pie"]
    else:
        cc += ["-O3"]
    rename = [f"-Dax_conv2d_{name}=ref_{name}"
              for name in ("forward", "backward", "shape", "simd_columns")]
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "scalar.o"
        exe = Path(tmp) / "compare"
        subprocess.run(cc + ["-DAXON_SCALAR", *rename, "-c", "conv2d.c", "-o", obj],
                       cwd=root, check=True)
        link = ["-no-pie"] if args.sanitize else []
        subprocess.run(cc + link + ["tensor.c", "conv2d.c", "verification/conv_simd.c",
                                    obj, "-o", exe], cwd=root, check=True)
        subprocess.run([exe, "--check"] if args.check or args.sanitize else [exe], check=True)


if __name__ == "__main__":
    main()
