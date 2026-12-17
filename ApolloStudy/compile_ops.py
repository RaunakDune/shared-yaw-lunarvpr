"""Compile the previous 70 degree kernels and the nominal 49 degree variants."""

from pathlib import Path
import subprocess

for k in ["attitude", "ridge"]:
    for ext in ["", "49"]:
        src = Path(k + ".cpp").read_text(encoding="utf-8-sig")
        if ext:
            src = (
                src.replace("140", "98").replace("138", "96").replace("69.5f", "48.5f")
            )
        subprocess.run(
            [
                "g++",
                "-x",
                "c++",
                "-O3",
                "-march=native",
                "-ffast-math",
                "-fopenmp",
                "-shared",
                "-fPIC",
                "-",
                "-o",
                k + ext + ".so",
            ],
            input=src.encode(),
            check=True,
        )
