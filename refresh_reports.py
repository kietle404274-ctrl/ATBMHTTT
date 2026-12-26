"""Refresh snapshots when completed runs change. Stop when training exits."""
import argparse
import hashlib
from pathlib import Path
import time
import os
import ctypes

from build_notebook import generate


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest() if path.exists() else None


def watch(folder, pid):
    if os.name != "nt":
        raise RuntimeError("The training process monitor requires Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    handle = ctypes.c_void_p(handle)
    notebook = Path("notebooks/dt049_final_report.ipynb")
    expected = digest(notebook)
    last = None
    try:
        while True:
            current = digest(folder/"runs.csv")
            if current is not None and current != last:
                if digest(notebook) != expected:
                    print("Notebook edited externally. Preserving changes.", flush=True)
                    return
                generate(folder)
                expected = digest(notebook)
                last = current
                print(time.ctime(), "Updated report", flush=True)
            status = kernel.WaitForSingleObject(handle, 60000)
            if status == 0:
                if last != digest(folder/"runs.csv") and digest(notebook) == expected:
                    generate(folder)
                break
            if status != 258:
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    watch(args.folder, args.pid)
