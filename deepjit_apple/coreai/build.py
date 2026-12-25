"""Build the DeepJIT native bridge and this interpreter's optional graph binding."""
import argparse
import os
from pathlib import Path
import subprocess
import sysconfig


def build(directory, checkout):
    """Keep all generated headers and libraries together outside both source trees."""
    root = Path(checkout).resolve()
    native = root / "csrc/coreai/build.sh"
    if not native.is_file() or not (root / "include/deep_jit/backend/coreai/backend.hpp").is_file():
        raise ValueError(f"DEEPJIT_ROOT needs a DeepJIT checkout with the native Core AI backend: {root}")

    import pybind11
    out = Path(directory).resolve()
    source = Path(__file__).with_name("csrc") / "coreai.cpp"
    extension = out / ("_deepjit_apple_coreai" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([native, "--native", out], check=True)
    subprocess.run([
        os.environ.get("CXX", "clang++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
        "-fvisibility=hidden", "-fPIC", "-mmacosx-version-min=27.0",
        "-I", root / "include", "-I", out, "-I", sysconfig.get_path("include"), "-I", pybind11.get_include(),
        "-bundle", "-Wl,-undefined,dynamic_lookup", "-Wl,-rpath,@loader_path", source,
        "-L", out, "-ldeep_jit_coreai", "-o", extension,
    ], check=True)
    return extension


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output directory to put on PYTHONPATH")
    args = parser.parse_args()
    if not os.environ.get("DEEPJIT_ROOT"):
        parser.error("set DEEPJIT_ROOT to a DeepJIT checkout with the native Core AI backend")
    print(build(args.directory, os.environ["DEEPJIT_ROOT"]))
