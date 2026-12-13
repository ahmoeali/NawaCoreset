"""
Cross-Platform C++ Build Script for NawaCoreset V2.1 Engine (fast_compressor_core)
Works on:
  - Windows (Pre-built Python 3.13 binary, MinGW-w64 g++, or MSVC via setup.py)
  - Google Colab / Kaggle / Ubuntu / Debian / Fedora / Arch
"""
import argparse
import os
import subprocess
import sys
import sysconfig

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def sources_newer_than_binary(src_files, out_file):
    if not os.path.isfile(out_file):
        return True
    bin_mtime = os.path.getmtime(out_file)
    for sf in src_files:
        if os.path.isfile(sf) and os.path.getmtime(sf) > bin_mtime + 0.5:
            return True
    return False


def test_import_subprocess(root_dir):
    """Run import test in a child process so Windows never locks the .pyd file."""
    probe = (
        "import os, sys; "
        f"root = {root_dir!r}; "
        "sys.path.insert(0, root); "
        "[(os.add_dll_directory(d) if os.name == 'nt' and os.path.isdir(d) else None) "
        "for d in (root, r'C:\\msys64\\mingw64\\bin')]; "
        "import fast_compressor_core as fcc; "
        "ok = hasattr(fcc.FastCompressor, 'compute_boundary_scales_ex') "
        "and hasattr(fcc.FastCompressor, 'compress_detailed'); "
        "sys.exit(0 if ok else 2)"
    )
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    return res.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Build NawaCoreset V2.1 C++ extension")
    parser.add_argument("--force", action="store_true", help="Force recompilation even if up to date")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.abspath(__file__))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
    src_dir = os.path.join(root_dir, "src")
    header = os.path.join(src_dir, "compressor.hpp")
    bindings = os.path.join(src_dir, "bindings.cpp")
    compressor = os.path.join(src_dir, "compressor.cpp")
    out_file = os.path.join(root_dir, f"fast_compressor_core{ext_suffix}")

    print("=" * 65)
    print("🔨 Checking / Compiling NawaCoreset V2.1 C++ Engine (fast_compressor_core)...")
    print(f"   • OS:       {sys.platform} ({os.name})")
    print(f"   • Python:   {sys.version.split()[0]}")

    stale = sources_newer_than_binary([header, bindings, compressor], out_file)
    if not args.force and not stale and test_import_subprocess(root_dir):
        print("✅ Pre-compiled NawaCoreset V2.1 C++ binary is up-to-date and working!")
        print("=" * 65)
        return

    # Ensure pybind11 is installed
    try:
        import pybind11
    except ImportError:
        print("📦 Installing pybind11 via pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pybind11"])
        import pybind11

    pb11_inc = pybind11.get_include()
    py_inc = sysconfig.get_path("include")

    if not os.path.isfile(bindings) or not os.path.isfile(compressor):
        print(f"❌ Error: C++ source files not found in {src_dir}")
        sys.exit(1)

    print(f"   • PyBind11 Inc: {pb11_inc}")
    print(f"   • Python Inc:   {py_inc}")
    print(f"   • Output File:  {out_file}")

    if sys.platform == "win32":
        py_ver_nodot = f"{sys.version_info.major}{sys.version_info.minor}"
        py_libs_dir = os.path.join(os.path.dirname(py_inc), "libs")
        gpp_bin = "g++"
        if os.path.isfile(r"C:\msys64\mingw64\bin\g++.exe"):
            gpp_bin = r"C:\msys64\mingw64\bin\g++.exe"
        env = os.environ.copy()
        if os.path.isdir(r"C:\msys64\mingw64\bin"):
            env["PATH"] = r"C:\msys64\mingw64\bin" + os.pathsep + env.get("PATH", "")
        cmd = [
            gpp_bin, "-O3", "-shared", "-std=c++17", "-fopenmp",
            f"-I{pb11_inc}", f"-I{py_inc}",
            bindings, compressor,
            f"-L{py_libs_dir}", f"-lpython{py_ver_nodot}", "-lgomp",
            "-o", out_file
        ]
    else:
        env = os.environ.copy()
        cmd = [
            "g++", "-O3", "-shared", "-std=c++17", "-fPIC", "-fopenmp",
            f"-I{pb11_inc}", f"-I{py_inc}",
            bindings, compressor,
            "-o", out_file
        ]

    print(f"🚀 Trying g++ build: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, env=env)
        rc = result.returncode
    except FileNotFoundError:
        rc = 1

    if rc != 0 and os.path.isfile(os.path.join(root_dir, "setup.py")):
        print("🔄 Falling back to setuptools (MSVC / system compiler) via setup.py...")
        res2 = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=root_dir)
        rc = res2.returncode

    if rc == 0 and test_import_subprocess(root_dir):
        print("=" * 65)
        print("✅ COMPILATION & ABI VERIFICATION SUCCESSFUL!")
        print(f"📁 Module ready: {out_file}")
        print("=" * 65)
    else:
        print("=" * 65)
        print("❌ Compilation or import verification failed!")
        print("💡 Tips:")
        print("   • Windows: Use Python 3.13 (pre-compiled .pyd included!) or install MinGW-w64 / Visual Studio C++ Build Tools.")
        print("   • Linux/Colab: sudo apt update && sudo apt install -y build-essential libomp-dev")
        print("=" * 65)
        sys.exit(rc if rc != 0 else 1)


if __name__ == "__main__":
    main()
