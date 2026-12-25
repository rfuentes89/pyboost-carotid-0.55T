"""Reconstruye las secuencias BOOST y MRA, revisa timing y compara con seq/.

No modifica seq/. Sale con código 1 si algo falla.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import pypulseq as pp

ROOT = Path(__file__).resolve().parents[3]
failed = False

with tempfile.TemporaryDirectory() as tmp:
    for name in ("boost", "mra"):
        new = Path(tmp) / f"{name}.seq"
        run = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / f"write_{name}_055T.py"), "--out", str(new)],
            capture_output=True,
            text=True,
        )
        if run.returncode != 0 or not new.exists():
            print(f"[{name}] FALLA al construir\n{run.stdout[-1500:]}{run.stderr[-1500:]}")
            failed = True
            continue

        seq = pp.Sequence()
        seq.read(str(new))
        print(f"[{name}] timing OK, duración {seq.duration()[0]:.2f} s")

        saved = ROOT / "seq" / f"{name}_carotid_055T.seq"
        same = saved.exists() and saved.read_bytes() == new.read_bytes()
        print(f"[{name}] {'igual a' if same else 'DISTINTA de'} seq/{saved.name}")
        failed = failed or not same

        for line in run.stdout.splitlines():
            if line.startswith(("[B1]", "[SAR]")):
                print(f"[{name}] {line}")

print("PNS NO COMPROBADO (falta el archivo .asc del gradiente del escáner)")
sys.exit(1 if failed else 0)
