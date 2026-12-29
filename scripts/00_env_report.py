"""Record hardware + software versions.  Paste results/env_report.json into the manuscript's
'Computational environment' paragraph (reviewers 2, 3, 4 and 6 all asked for it)."""
import json
import os
import platform
import sys
from importlib import metadata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import ensure_results, banner


def pkg(name):
    try:
        return metadata.version(name)
    except Exception:
        return None


def ram_gb():
    try:
        import psutil  # optional
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    try:  # Windows fallback without psutil
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMSTAT()
        st.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullTotalPhys / 2**30, 1)
    except Exception:
        return None


def main():
    res = ensure_results()
    info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": ram_gb(),
        "python": sys.version.split()[0],
        "packages": {p: pkg(p) for p in
                     ["numpy", "scipy", "pandas", "matplotlib", "networkx", "qiskit", "qiskit-aer", "psutil"]},
    }
    banner("Computational environment")
    print(json.dumps(info, indent=2))
    with open(res / "env_report.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("\nwritten:", res / "env_report.json")


if __name__ == "__main__":
    main()
