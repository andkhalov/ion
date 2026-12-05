"""lock.py — сборка requirements.lock (точные версии всех пакетов и хеши sha256) и его проверка для всех систем.

  python tools/lock.py resolve  чистое окружение .tools/resolve на Python 3.11 этого компьютера: torch (CPU-сборка),
                                затем requirements.in с ограничениями tools/constraints.txt → tools/resolved.txt
                                (полный список пакетов с версиями)
  python tools/lock.py lock     tools/resolved.txt → requirements.lock: для каждой версии — хеши всех её файлов на
                                PyPI (колёса всех систем); torch — прямые ссылки на колёса CPU-сборки под каждую
                                систему (Linux x86_64 и aarch64, Windows x64, macOS arm64) с хешами
  python tools/lock.py verify   для Windows x64, macOS arm64 и Linux aarch64 скачать по lock все колёса этой системы
                                (pip download --platform … --only-binary :all:) — хеши сверяет pip; на Linux x86_64
                                lock проверяется самой установкой (install.sh)
Нужны только стандартная библиотека и pip. Сеть — PyPI и download.pytorch.org.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

from pip._vendor.packaging.markers import Marker

HERE = Path(__file__).resolve().parent.parent
TOOLS = HERE / ".tools"
CACHE = TOOLS / "pip-cache"
RESOLVED = HERE / "tools/resolved.txt"
LOCK = HERE / "requirements.lock"
TORCH_VER = "2.14.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_WHEELS = {
    'sys_platform == "linux" and platform_machine == "x86_64"': f"torch-{TORCH_VER}+cpu-cp311-cp311-manylinux_2_28_x86_64.whl",
    'sys_platform == "linux" and platform_machine == "aarch64"': f"torch-{TORCH_VER}+cpu-cp311-cp311-manylinux_2_28_aarch64.whl",
    'sys_platform == "win32" and platform_machine == "AMD64"': f"torch-{TORCH_VER}+cpu-cp311-cp311-win_amd64.whl",
    'sys_platform == "darwin" and platform_machine == "arm64"': f"torch-{TORCH_VER}-cp311-cp311-macosx_14_0_arm64.whl",
}
PLATFORMS = {   # имя → (теги pip download --platform, переменные маркеров PEP 508)
    "windows-x86_64": (["win_amd64"], {"sys_platform": "win32", "platform_machine": "AMD64",
                                       "platform_system": "Windows", "os_name": "nt"}),
    "macos-arm64": ([f"macosx_{v}_0_arm64" for v in (14, 13, 12, 11)] + ["macosx_10_9_universal2", "macosx_10_13_universal2"],
                    {"sys_platform": "darwin", "platform_machine": "arm64", "platform_system": "Darwin", "os_name": "posix"}),
    "linux-aarch64": (["manylinux_2_28_aarch64", "manylinux_2_17_aarch64", "manylinux2014_aarch64"],
                      {"sys_platform": "linux", "platform_machine": "aarch64", "platform_system": "Linux", "os_name": "posix"}),
}
HEADER = """# requirements.lock — точные версии всех пакетов локальной версии и хеши sha256 их файлов. СОБРАНО tools/lock.py
# из requirements.in (версии сервиса scilibai.ru/ion) — вручную не править. Ставится только так (install.sh, install.cmd):
#   python -m pip install --require-hashes --no-deps --only-binary :all: -r requirements.lock
# --no-deps: ставится ровно этот список; --require-hashes: файл с другим содержимым не установится.
# torch — CPU-сборка 2.14.0: прямая ссылка на колесо своей системы (Linux x86_64/aarch64, Windows x64, macOS arm64 ≥ 14).
"""


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ion-standalone-lock"}), timeout=60) as r:
        return r.read()


def run(cmd, env, capture=False) -> str:
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], env=env, check=True, text=True, capture_output=capture)
    return r.stdout if capture else ""


def pip_env() -> dict:
    return dict(os.environ, PIP_CACHE_DIR=str(CACHE), PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONNOUSERSITE="1")


def resolve():
    if sys.version_info[:2] != (3, 11):
        sys.exit("нужен Python 3.11 (тот же, что у сервиса и в lock)")
    root = TOOLS / "resolve"
    if root.exists():
        shutil.rmtree(root)
    venv.EnvBuilder(with_pip=True).create(root)
    py = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = pip_env()
    run([py, "-m", "pip", "install", "--no-deps", "--index-url", TORCH_INDEX, f"torch=={TORCH_VER}+cpu"], env)
    run([py, "-m", "pip", "install", "-r", HERE / "requirements.in", "-c", HERE / "tools/constraints.txt"], env)
    freeze = run([py, "-m", "pip", "freeze", "--all"], env, capture=True)
    keep = sorted((ln for ln in freeze.splitlines() if "==" in ln and norm(ln.split("==")[0]) not in ("pip", "wheel")),
                  key=lambda s: norm(s.split("==")[0]))
    RESOLVED.write_text("# Полный список пакетов, разрешённый tools/lock.py resolve (Linux x86_64, Python "
                        f"{sys.version.split()[0]}); из него собирается requirements.lock.\n" + "\n".join(keep) + "\n",
                        encoding="utf-8")
    print(f"→ {RESOLVED} ({len(keep)} пакетов)")


def pypi_hashes(name: str, version: str) -> list[str]:
    d = json.loads(get(f"https://pypi.org/pypi/{name}/{version}/json"))
    files = [(u["filename"], u["digests"]["sha256"]) for u in d["urls"]]
    if not any(f.endswith(".whl") for f, _ in files):
        sys.exit(f"у {name}=={version} нет колёс на PyPI — установка без сборки из исходников невозможна")
    return sorted(h for _, h in files)


def torch_lines() -> list[str]:
    page = get(f"{TORCH_INDEX}/torch/").decode()
    out = []
    for marker, fname in TORCH_WHEELS.items():
        q = re.escape(fname.replace("+", "%2B"))
        m = re.search(rf'href="([^"#]*{q})#sha256=([0-9a-f]{{64}})"', page)
        if not m:
            sys.exit(f"нет колеса {fname} в {TORCH_INDEX}")
        url = m.group(1) if m.group(1).startswith("http") else "https://download.pytorch.org" + m.group(1)
        out.append(f"torch @ {url} ; {marker} \\\n    --hash=sha256:{m.group(2)}")
    return out


def lock():
    pins = []
    for ln in RESOLVED.read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            name, ver = ln.split("==")
            pins.append((norm(name), ver.strip()))
    body = []
    for name, ver in pins:
        if name == "torch":
            continue
        hs = pypi_hashes(name, ver)
        body.append(f"{name}=={ver} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in hs))
        print(f"  {name}=={ver}: файлов {len(hs)}", flush=True)
    LOCK.write_text(HEADER + "\n".join(torch_lines() + body) + "\n", encoding="utf-8")
    print(f"→ {LOCK}: torch под {len(TORCH_WHEELS)} системы + {len(body)} пакетов")


def requirements_for(env_vars: dict) -> list[str]:
    """Строки lock, применимые к системе env_vars (маркеры PEP 508 вычисляются для неё, а не для этой машины)."""
    text = LOCK.read_text(encoding="utf-8")
    reqs = [r.strip() for r in re.split(r"\n(?=\S)", re.sub(r"^#.*\n", "", text, flags=re.M)) if r.strip()]
    out = []
    for r in reqs:
        head = r.split("\\")[0]
        if ";" in head:
            req, marker = head.split(";", 1)
            if not Marker(marker.strip()).evaluate(env_vars):
                continue
            r = req.strip() + " " + r[len(head):].lstrip("\\").strip()
        out.append(r)
    return out


def verify(names=None):
    bad = []
    for plat, (tags, env_vars) in PLATFORMS.items():
        if names and plat not in names:
            continue
        reqs = requirements_for(env_vars)
        dst = TOOLS / "verify" / plat
        dst.mkdir(parents=True, exist_ok=True)
        req = dst / "requirements.txt"
        req.write_text("\n".join(reqs) + "\n", encoding="utf-8")
        cmd = [sys.executable, "-m", "pip", "download", "--require-hashes", "--no-deps", "--only-binary", ":all:",
               "--python-version", "3.11", "--implementation", "cp", "--abi", "cp311", "-d", dst, "-r", req]
        for t in tags:
            cmd[4:4] = ["--platform", t]          # после «download»
        try:
            run(cmd, pip_env())
            n = len(list(dst.glob("*.whl")))
            print(f"  {plat}: колёс {n} из {len(reqs)} строк lock — хеши сошлись", flush=True)
            if n != len(reqs):
                bad.append(plat)
        except subprocess.CalledProcessError:
            bad.append(plat)
    print("проверка:", "все системы — да" if not bad else f"НЕ СОШЛОСЬ: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "lock"
    if cmd == "resolve":
        resolve()
    elif cmd == "lock":
        lock()
    elif cmd == "verify":
        sys.exit(verify(sys.argv[2:] or None))
    else:
        sys.exit(__doc__)
