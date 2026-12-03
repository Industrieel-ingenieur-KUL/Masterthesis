"""
Snelle, parallelle, hervatbare sweep over C2 (5pF -> 100nF) om pulsing bij een RF-zender te onderzoeken.
Hierbij is C2 de condensator aan het knooppunt Net-_C4-Pad1_ (tussen R2 en R1).
Enkel C2 wordt afgerond op E12 (en bij veel runs ook E24) binnen zijn SI-schaal; alle andere waarden blijven exact.
Mislukte runs worden niet als resultaat opgeslagen; hun log komt in <circuit_id>/failed/.

GEHEUGEN- EN SNELHEIDSOPTIMALISATIES
- ngspice bewaart enkel de 4 nodige signalen (.save) en schrijft ze STREAMEND naar een binair
    raw-bestand op schijf, in plaats van alles in het RAM te houden.
- Via TSTART (start_frac / start_time_s) schrijft ngspice de opstartfase niet weg naar schijf.
- Met .ic (c2_ic_v, zonder uic) wordt C2 tijdens het DC-werkpunt voorgeladen op zijn werkpuntspanning
    zonder een t=0 spanningsstap te veroorzaken.
- Python leest het raw-bestand in blokken en reduceert het meteen tot een envelope (max/min per tijdvak)
    plus gemiddelden van de andere nodes. Het RAM-gebruik is daardoor onafhankelijk van de simulatielengte.
- Een live schijf-, RAM- en bestandsbewaker voorkomt dat parallelle runs het geheugen of de schijf overbelasten.
"""
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

try:                                   # optioneel: RAM-bewaking
    import psutil
except ImportError:                    # pragma: no cover
    psutil = None

DEFAULT_TMAX = 1500e-12
DEFAULT_SAVE_STEP = 1500e-12
DEFAULT_NODES = ("/OUT", "/Collector", "/Base", "Net-_C4-Pad1_")
DEFAULT_CIRCUITS_DIR = "circuits"
DEFAULT_C2_MIN = 5e-12
DEFAULT_C2_MAX = 100e-9
DEFAULT_E24_THRESHOLD = 24

DEFAULT_START_FRAC = 0.5               # sla eerste 50% van de simulatie over bij wegschrijven (TSTART)
DEFAULT_C2_IC_V = 0.85                 # voorlaadspanning op C2 (Net-_C4-Pad1_) in Volt; None = geen .ic

DEFAULT_MAX_POINTS = 70_000_000        # harde grens op het aantal tijdstappen per simulatie
DEFAULT_ENV_BLOCK_S = 15e-9            # minimale envelope-bin (wordt groter bij lange simulaties)
MAX_ENV_POINTS = 300_000               # maximaal aantal envelope-bins in data.npz
RAW_CHUNK_ROWS = 1_500_000             # rijen per leesblok uit het raw-bestand
DATA_FORMAT = 4                        # verhoogt de cache-sleutel als het opslagformaat verandert

_UNSET = object()

_SI_SCALES = (
    (1.0, "F"),
    (1e-3, "mF"),
    (1e-6, "uF"),
    (1e-9, "nF"),
    (1e-12, "pF"),
    (1e-15, "fF"),
)

E12_SERIES = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
E24_SERIES = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)

# Windows-crashcodes die op een ngspice-crash (vaak door te weinig geheugen) wijzen
_CRASH_RCS = {3221225477, -1073741819, 3221225725, -1073741571, 3221226505, -1073740791, -11, -9, 137}
_MEMORY_PATTERNS = ("out of memory", "cannot allocate", "memory allocation", "alloc", "bad_alloc",
                    "not enough memory", "spice crashed", "segmentation", "fatal error")


class SimulationError(RuntimeError):
    """ngspice faalde; `memory_related` wijst op geheugengebrek, `fatal` slaat retries over."""

    def __init__(self, msg, memory_related=False, fatal=False):
        super().__init__(msg)
        self.memory_related = memory_related
        self.fatal = fatal


def _safe_remove(path: str, retries: int = 12, delay: float = 0.5) -> bool:
    """Verwijder een bestand met retries tegen Windows file-locks (WinError 32 / antivirus)."""
    for attempt in range(retries):
        try:
            if not os.path.exists(path):
                return True
            os.remove(path)
            return True
        except OSError:
            if attempt + 1 < retries:
                time.sleep(delay)
    return not os.path.exists(path)


def _snap_to_series(val, series=E12_SERIES) -> float:
    """Rond af op de dichtstbijzijnde standaardwaarde (E12/E24) binnen dezelfde decade."""
    x = float(val)
    if x == 0.0 or not np.isfinite(x):
        return x
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    exp10 = int(np.floor(np.log10(ax)))
    decade = 10.0 ** exp10
    mant = ax / decade

    candidates = [(abs(mant - m), m * decade) for m in series]
    candidates.append((abs(mant - 10.0), 10.0 * decade))      # mantisse net onder 10 -> volgende decade

    _, best = min(candidates, key=lambda item: item[0])
    return sign * float(f"{best:.6e}")


def _c2_label(c2) -> str:
    """Leesbaar label voor mapnamen, bv. 10pF, 4.7nF of 100nF."""
    c = float(f"{float(c2):.6e}")
    if c == 0.0:
        return "0F"
    ac = abs(c)
    sign = "-" if c < 0 else ""
    for scale, unit in _SI_SCALES:
        if ac >= scale * (1.0 - 1e-9):
            v = round(ac / scale, 2)
            return f"{sign}{v:g}{unit}"
    v = round(ac / 1e-15, 2)
    return f"{sign}{v:g}fF"


def _fmt_dur(s) -> str:
    if s is None or not np.isfinite(s):
        return "?"
    s = int(round(s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _fmt_t(s) -> str:
    if s is None or not np.isfinite(s):
        return "-"
    if s >= 1:
        return f"{s:.3g} s"
    if s >= 1e-3:
        return f"{s*1e3:.3g} ms"
    return f"{s*1e6:.3g} us"


def _fmt_hz(f) -> str:
    if not np.isfinite(f):
        return "      -   "
    if f >= 1e6:
        return f"{f/1e6:7.2f} MHz"
    if f >= 1e3:
        return f"{f/1e3:7.2f} kHz"
    return f"{f:7.2f} Hz "


def build_c2_sweep(n_runs=2, c2_min=DEFAULT_C2_MIN, c2_max=DEFAULT_C2_MAX,
                   e24_threshold=DEFAULT_E24_THRESHOLD) -> list:
    """
    Bouw een brede, unieke sweep van c2_min tot c2_max:
    - Eerst verdeeld over E12-waarden over het volledige bereik.
    - Bij veel runs (>= e24_threshold) worden eerst de unieke E12-stappen genomen
      en daarna aangevuld met unieke E24-waarden.
    """
    lo = float(c2_min)
    hi = float(c2_max)
    if hi <= lo or n_runs <= 1:
        return [_snap_to_series(lo, E12_SERIES)]

    oversample = max(n_runs * 6, 120)
    grid = np.geomspace(lo, hi, oversample)

    e12_unique = []
    seen = set()
    for x in grid:
        v = _snap_to_series(x, E12_SERIES)
        if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9) and v not in seen:
            seen.add(v)
            e12_unique.append(v)

    if n_runs < e24_threshold:
        if len(e12_unique) <= n_runs:
            return e12_unique
        idx = np.unique(np.round(np.linspace(0, len(e12_unique) - 1, n_runs)).astype(int))
        return [e12_unique[i] for i in idx]

    e24_extra = []
    for x in grid:
        v = _snap_to_series(x, E24_SERIES)
        if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9) and v not in seen:
            seen.add(v)
            e24_extra.append(v)

    target_e12 = min(len(e12_unique), max(1, (n_runs + 1) // 2))
    idx12 = np.unique(np.round(np.linspace(0, len(e12_unique) - 1, target_e12)).astype(int))
    chosen = [e12_unique[i] for i in idx12]

    rem = n_runs - len(chosen)
    if rem > 0 and e24_extra:
        idx24 = np.unique(np.round(np.linspace(0, len(e24_extra) - 1, min(rem, len(e24_extra)))).astype(int))
        chosen.extend(e24_extra[i] for i in idx24)

    if len(chosen) < n_runs:
        for v in e12_unique + e24_extra:
            if v not in chosen:
                chosen.append(v)
                if len(chosen) >= n_runs:
                    break

    return sorted(chosen)


# ----------------------------------------------------------------------
# Raw-bestand lezen en reduceren (blokgewijs, constant RAM-gebruik)
# ----------------------------------------------------------------------
def read_raw_header(path):
    """Lees de header van een ngspice binair raw-bestand. Geeft (namen, n_vars, offset, n_rows)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line or len(header) > 100000:
                raise SimulationError("Ongeldig raw-bestand: geen 'Binary:'-marker "
                                      "(simulatie afgebroken of crash?)", memory_related=True)
            header.append(line)
            if line.strip() == b"Binary:":
                break
        offset = f.tell()
    text = b"".join(header).decode("latin-1")

    flags = re.search(r"Flags:\s*(.*)", text)
    if flags and "complex" in flags.group(1).lower():
        raise SimulationError("Complexe raw-data wordt niet ondersteund.", fatal=True)
    m = re.search(r"No\.\s*Variables:\s*(\d+)", text)
    if not m:
        raise SimulationError("Raw-header mist 'No. Variables'.", fatal=True)
    n_vars = int(m.group(1))

    names, in_vars = [], False
    for line in text.splitlines():
        if line.startswith("Binary:"):
            break
        if line.startswith("Variables:"):
            in_vars = True
            rest = line[len("Variables:"):].split()
            if len(rest) >= 2 and rest[0].isdigit():
                names.append(rest[1].lower())
            continue
        if in_vars:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                names.append(parts[1].lower())

    n_rows = (os.path.getsize(path) - offset) // (8 * n_vars)
    return names, n_vars, offset, int(n_rows)


def iter_raw_chunks(path, n_vars, offset, n_rows, chunk_rows=RAW_CHUNK_ROWS):
    """Genereer blokken (rijen x n_vars) uit het raw-bestand zonder alles in het RAM te laden."""
    with open(path, "rb") as f:
        f.seek(offset)
        left = n_rows
        while left > 0:
            k = min(chunk_rows, left)
            buf = f.read(k * n_vars * 8)
            arr = np.frombuffer(buf, dtype="<f8")
            arr = arr[: (arr.size // n_vars) * n_vars]
            if arr.size == 0:
                break
            yield arr.reshape(-1, n_vars)
            left -= k


def reduce_chunks(chunks, cols, out_name, start_time_s, end_time_s, block_s):
    """
    Reduceer blokken (kolom 0 = tijd) tot envelope-bins:
    - out_name: max en min per bin  -> "<out>_max", "<out>_min"
    - andere nodes: gemiddelde per bin
    De binbreedte is minstens `block_s` en groeit mee met het opgeslagen tijdsvenster (max MAX_ENV_POINTS bins).
    """
    span_s = max(1e-12, float(end_time_s) - float(start_time_s))
    block = max(float(block_s), span_s / MAX_ENV_POINTS)
    others = [n for n in cols if n != out_name]
    used_cols = [0] + [cols[n] for n in cols]
    t0 = None
    ids, vmax, vmin, cnt = [], [], [], []
    sums = {n: [] for n in others}
    n_rows = 0

    for ch in chunks:
        if ch.shape[0] == 0:
            continue
        sub = ch[:, used_cols]
        if not np.all(np.isfinite(sub)) or np.max(np.abs(sub[:, 1:])) > 1e6:
            raise SimulationError("Numerieke instabiliteit (NaN/Inf of >1e6 V) in ngspice-output.")
        t = ch[:, 0]
        if t0 is None:
            t0 = float(t[0])
        if np.any(t < t0 - 1e-12) or np.max(t - t0) > max(10.0, span_s * 100.0):
            raise SimulationError("Ongeldige tijdstempels in ngspice raw-bestand.")
        n_rows += len(t)
        bid = np.floor((t - t0) / block).astype(np.int64)
        starts = np.flatnonzero(np.concatenate(([True], bid[1:] != bid[:-1])))
        v = ch[:, cols[out_name]]
        ids.append(bid[starts])
        vmax.append(np.maximum.reduceat(v, starts))
        vmin.append(np.minimum.reduceat(v, starts))
        cnt.append(np.diff(np.append(starts, len(t))))
        for n in others:
            sums[n].append(np.add.reduceat(ch[:, cols[n]], starts))

    if n_rows < 2 or t0 is None:
        raise SimulationError("Te weinig simulatiepunten ontvangen van ngspice.")

    ids = np.concatenate(ids)
    first = np.flatnonzero(np.concatenate(([True], ids[1:] != ids[:-1])))   # bins die over bloknaden lopen samenvoegen
    uid = ids[first]
    counts = np.add.reduceat(np.concatenate(cnt), first)

    out = {
        "time": t0 + (uid + 0.5) * block,
        f"{out_name}_max": np.maximum.reduceat(np.concatenate(vmax), first).astype(np.float32),
        f"{out_name}_min": np.minimum.reduceat(np.concatenate(vmin), first).astype(np.float32),
    }
    for n in others:
        out[n] = (np.add.reduceat(np.concatenate(sums[n]), first) / counts).astype(np.float32)
    return out, n_rows, block


class RFTransmitterCircuit:
    AUTO_N_TAU = 30
    AUTO_MIN_TOTAL = 500e-6
    AUTO_MAX_TOTAL = 50e-3
    _COMPONENT_ORDER = ("R3", "C4", "R2", "L1", "C5", "L2", "Rs2",
                        "C2", "C3", "Lm1", "Cm1", "Rs1", "C1", "R1")

    def __init__(
        self,
        title="KiCad schematic",
        lib_path=r"rfnpn.lib",
        ngspice_exe=r"bin\ngspice.exe",
        temperature=25,
        nominal_temperature=25,
        verbose=True,
        max_workers=None,
        results_root="sim_results",
        circuits_dir=DEFAULT_CIRCUITS_DIR,
        use_cache=True,
        make_plots=True,
        detail=True,
        output_mode="raw",
        max_points=DEFAULT_MAX_POINTS,
        min_free_ram_gb=2.5,
        min_free_disk_gb=2.0,
        max_raw_gb=12.0,
        retries=2,
        retry_delay_s=20,
        start_frac=DEFAULT_START_FRAC,
        c2_ic_v=DEFAULT_C2_IC_V,
    ):
        self.title = title
        self.lib_path = lib_path
        self.ngspice_exe = ngspice_exe
        self.temperature = temperature
        self.nominal_temperature = nominal_temperature
        self.verbose = verbose
        self.results_root = results_root
        self.circuits_dir = circuits_dir
        self.use_cache = use_cache
        self.make_plots = make_plots
        self.detail = detail
        if output_mode not in ("raw", "wrdata"):
            raise ValueError("output_mode moet 'raw' (aanbevolen) of 'wrdata' zijn")
        self.output_mode = output_mode
        self.max_points = int(max_points)
        self.min_free_ram_gb = min_free_ram_gb
        self.min_free_disk_gb = float(min_free_disk_gb)
        self.max_raw_gb = float(max_raw_gb)
        self.retries = int(retries)
        self.retry_delay_s = retry_delay_s
        self.start_frac = float(start_frac)
        self.c2_ic_v = None if c2_ic_v is None else float(c2_ic_v)
        self.max_workers = max_workers or max(1, (os.cpu_count() or 2) // 2)

        self._log_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._ram_lock = threading.Lock()
        self._reserved_ram_bytes = 0
        self._procs = set()
        self._lib_cache = {}
        self._abort = threading.Event()     # gezet bij Ctrl+C: geen nieuwe sims meer starten

        # C2 = condensator aan Net-_C4-Pad1_ (tussen R2 en R1) -> wordt als enige op E-reeks afgerond
        # Alle andere componentwaarden blijven exact zoals opgegeven
        self.params = {
            "vcc_dc": 3.0,
            "R3": 0.0,
            "C2": _snap_to_series(580e-9, E12_SERIES),
            "R2": 200e3,
            "L1": 200e-9,
            "C5": 2e-12,
            "L2": 298e-9,
            "Rs2": 25.0,
            "C4": 5e-12,
            "C3": 6e-12,
            "Lm1": 54e-6,
            "Cm1": 22.22e-15,
            "Rs1": 50.0,
            "C1": 3e-12,
            "R1": 50e3,
        }

        self.topology = {
            "V1": ("/Vcc", "0"),
            "R3": ("/Vcc", "/Vcc"),
            "C2": ("Net-_C4-Pad1_", "0"),
            "R2": ("Net-_C4-Pad1_", "/Vcc"),
            "L1": ("/Vcc", "/OUT"),
            "C5": ("/OUT", "Net-_C5-Pad2_"),
            "L2": ("/OUT", "/Collector"),
            "Rs2": ("0", "Net-_C5-Pad2_"),
            "XQ1": ("/Base", "0", "/Collector", "BFR181W"),
            "C4": ("/Base", "0"),
            "C3": ("/OUT", "/Collector"),
            "Lm1": ("/Base", "Net-_Cm1-Pad1_"),
            "Cm1": ("Net-_Cm1-Pad1_", "Net-_Cm1-Pad2_"),
            "Rs1": ("Net-_Cm1-Pad2_", "/Collector"),
            "C1": ("/Collector", "/Base"),
            "R1": ("Net-_C4-Pad1_", "/Base"),
        }

        os.makedirs(self.circuits_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Circuitbeheer (<circuits_dir>/<naam>.json)
    # ------------------------------------------------------------------
    def _circuit_file(self, name: str) -> str:
        clean = name[:-5] if name.endswith(".json") else name
        return os.path.join(self.circuits_dir, f"{clean}.json")

    def save_circuit(self, name: str) -> str:
        os.makedirs(self.circuits_dir, exist_ok=True)
        path = self._circuit_file(name)
        params_out = dict(self.params)
        params_out["C2"] = _snap_to_series(params_out["C2"], E12_SERIES)
        payload = {
            "name": os.path.splitext(os.path.basename(path))[0],
            "title": self.title,
            "circuit_id": self.circuit_id(),
            "lib_path": self.lib_path,
            "temperature": self.temperature,
            "nominal_temperature": self.nominal_temperature,
            "params": params_out,
            "topology": {k: list(v) for k, v in self.topology.items()},
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        self._write_json(path, payload)
        return path

    def load_circuit(self, name: str):
        path = self._circuit_file(name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Circuitbestand niet gevonden: {path}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.title = data.get("title", self.title)
        if "lib_path" in data:
            self.lib_path = data["lib_path"]
        if "temperature" in data:
            self.temperature = data["temperature"]
        if "nominal_temperature" in data:
            self.nominal_temperature = data["nominal_temperature"]
        if "params" in data:
            for k, v in data["params"].items():
                self.params[k] = _snap_to_series(v, E12_SERIES) if k == "C2" else float(v)
        if "topology" in data:
            self.topology = {k: tuple(v) for k, v in data["topology"].items()}
        return self

    def set_values(self, updates):
        for k, v in updates.items():
            if k not in self.params:
                raise KeyError(f"Unknown parameter '{k}'.")
            self.params[k] = _snap_to_series(v, E12_SERIES) if k == "C2" else float(v)
        return self

    def build_netlist(self, params=None, resolve_lib=False) -> str:
        p = dict(params or self.params)
        lines = [f".title {self.title}"]
        if self.lib_path:
            lib = self.lib_path
            if resolve_lib and os.path.isfile(lib):
                lib = os.path.abspath(lib).replace("\\", "/")
            lines.append(f'.include "{lib}"')
        n1, n2 = self.topology["V1"]
        lines.append(f"V1 {n1} {n2} DC {p['vcc_dc']}")
        extra = [k for k in self.topology if k not in self._COMPONENT_ORDER and k not in ("V1", "XQ1")]
        for comp in list(self._COMPONENT_ORDER) + extra:
            if comp not in self.topology:
                continue
            if comp not in p:
                raise KeyError(f"Component '{comp}' staat in de topologie maar heeft geen waarde in params.")
            na, nb = self.topology[comp]
            lines.append(f"{comp} {na} {nb} {p[comp]}")
        nb_q, ne_q, nc_q, model_q = self.topology["XQ1"]
        lines.append(f"XQ1 {nb_q} {ne_q} {nc_q} {model_q}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Circuit-ID, mappen en logging
    # ------------------------------------------------------------------
    def _lib_hash(self) -> str:
        if not self.lib_path:
            return "nolib"
        if not os.path.isfile(self.lib_path):
            return "missing"
        st = os.stat(self.lib_path)
        ck = (self.lib_path, st.st_mtime_ns, st.st_size)
        if ck not in self._lib_cache:
            h = hashlib.sha1()
            with open(self.lib_path, "rb") as f:
                h.update(f.read())
            self._lib_cache[ck] = h.hexdigest()
        return self._lib_cache[ck]

    def circuit_id(self) -> str:
        template = self.build_netlist({**self.params, "C2": 0.0})
        blob = "\n".join([template, f"temp={self.temperature}",
                          f"tnom={self.nominal_temperature}", f"lib={self._lib_hash()}"])
        return hashlib.sha1(blob.encode()).hexdigest()[:8]

    def circuit_dir(self) -> str:
        d = os.path.join(self.results_root, self.circuit_id())
        os.makedirs(os.path.join(d, "runs"), exist_ok=True)
        info = os.path.join(d, "circuit.json")
        if not os.path.isfile(info):
            params = {k: float(v) for k, v in self.params.items() if k != "C2"}
            self._write_json(info, {
                "circuit_id": os.path.basename(d),
                "created": datetime.now().isoformat(timespec="seconds"),
                "netlist_template_C2=0": self.build_netlist({**self.params, "C2": 0.0}),
                "params_without_C2": params,
                "temperature": self.temperature,
                "nominal_temperature": self.nominal_temperature,
                "lib_sha1": self._lib_hash(),
            })
        return d

    def circuit_dir_cached(self) -> str:
        return os.path.join(self.results_root, self.circuit_id())

    def _effective_sim_opts(self, use_initial_condition=None, start_frac=None, c2_ic_v=_UNSET):
        ic_v = self.c2_ic_v if c2_ic_v is _UNSET else (None if c2_ic_v is None else float(c2_ic_v))
        s_frac = self.start_frac if start_frac is None else float(start_frac)
        uic = False if use_initial_condition is None else bool(use_initial_condition)
        return uic, s_frac, ic_v

    def settings_key(self, time_scale, tmax_s, save_step_s, uic=None,
                     nodes=DEFAULT_NODES, analysis_start_s=None,
                     env_block_s=DEFAULT_ENV_BLOCK_S, max_points=None,
                     start_time_s=None, start_frac=None, c2_ic_v=_UNSET) -> str:
        eff_uic, eff_sfrac, eff_ic = self._effective_sim_opts(uic, start_frac, c2_ic_v)
        blob = json.dumps([
            time_scale, tmax_s, save_step_s, eff_uic, list(nodes), analysis_start_s,
            start_time_s, eff_sfrac, eff_ic,
            self.AUTO_N_TAU, self.AUTO_MIN_TOTAL, self.AUTO_MAX_TOTAL,
            env_block_s, int(max_points or self.max_points), DATA_FORMAT,
        ])
        return hashlib.sha1(blob.encode()).hexdigest()[:6]

    def _run_dir(self, cdir, c2, skey) -> str:
        return os.path.join(cdir, "runs", f"C2_{_c2_label(c2)}_{skey}")

    def _cleanup_stale_raw(self) -> int:
        """Ruim achtergebleven data*.raw / wrdata*.txt in alle circuitmappen op."""
        reclaimed = 0
        for pattern in ("data*.raw", "wrdata*.txt", "_ngspice_out*.txt"):
            for p in glob.glob(os.path.join(self.results_root, "*", "runs", "*", pattern)):
                try:
                    sz = os.path.getsize(p)
                    if _safe_remove(p, retries=4, delay=0.25):
                        reclaimed += sz
                except OSError:
                    pass
        if reclaimed > 1e6:
            self._log(f"Opgeschoond: {reclaimed/1e9:.2f} GB aan oude tussenbestanden verwijderd.")
        return reclaimed

    @staticmethod
    def _write_json(path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=float)
        os.replace(tmp, path)

    def _log(self, msg, run_dir=None, console=True):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        with self._log_lock:
            if console and self.verbose:
                print(line, flush=True)
            try:
                with open(os.path.join(self.circuit_dir_cached(), "session.log"), "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                if run_dir and os.path.isdir(run_dir):
                    with open(os.path.join(run_dir, "run.log"), "a", encoding="utf-8") as f:
                        f.write(line + "\n")
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Opslag per run en samenvatting
    # ------------------------------------------------------------------
    @staticmethod
    def _has_run(rdir) -> bool:
        return (
            os.path.isfile(os.path.join(rdir, "data.npz"))
            and os.path.isfile(os.path.join(rdir, "meta.json"))
            and os.path.isfile(os.path.join(rdir, "result.json"))
        )

    def _save_run(self, rdir, data, meta):
        os.makedirs(rdir, exist_ok=True)
        arrays = {k: (np.asarray(v, dtype=np.float64) if k == "time" else np.asarray(v, dtype=np.float32))
                  for k, v in data.items()}
        tmp = os.path.join(rdir, "data.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, os.path.join(rdir, "data.npz"))
        self._write_json(os.path.join(rdir, "meta.json"), meta)

    def _load_run(self, rdir):
        if not self._has_run(rdir):
            return None
        try:
            with np.load(os.path.join(rdir, "data.npz")) as z:
                data = {k: z[k] for k in z.files}
            with open(os.path.join(rdir, "meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
            if "/OUT_max" not in data:
                return None
            return data, meta
        except Exception:
            return None

    def _save_failure(self, cdir, rdir, c2, err):
        """Bewaar log en netlist van een mislukte run in <circuit>/failed/ voor diagnose."""
        try:
            dest = os.path.join(cdir, "failed", f"C2_{_c2_label(c2)}_{datetime.now():%Y%m%d_%H%M%S}")
            os.makedirs(dest, exist_ok=True)
            for name in ("ngspice.log", "sim.cir", "run.log"):
                src = os.path.join(rdir, name)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(dest, name))
            with open(os.path.join(dest, "error.txt"), "w", encoding="utf-8") as f:
                f.write(str(err))
        except Exception:
            pass

    def load_results(self):
        cdir = self.circuit_dir()
        out = []
        for rdir in sorted(glob.glob(os.path.join(cdir, "runs", "C2_*"))):
            if not self._has_run(rdir):
                continue
            rp = os.path.join(rdir, "result.json")
            try:
                with open(rp, encoding="utf-8") as f:
                    r = json.load(f)
                r["folder"] = rdir
                out.append(r)
            except Exception:
                pass
        return sorted(out, key=lambda r: (r.get("settings_key", ""), r.get("C2", 0)))

    def export_summary(self, path=None) -> str:
        cdir = self.circuit_dir()
        path = path or os.path.join(cdir, "summary.csv")
        rows = self.load_results()
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            tmp = path + ".tmp"
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, path)
        return path

    def export_overview(self, path=None) -> str:
        cdir = self.circuit_dir()
        path = path or os.path.join(cdir, "overview.html")
        rows = sorted(self.load_results(), key=lambda r: r.get("C2", 0))
        col = {"PULSING": "#c0392b", "CONTINUOUS": "#27ae60", "DEAD": "#7f8c8d", "UNSTEADY": "#e67e22"}
        parts = [
            f"<html><head><meta charset='utf-8'><title>Circuit {os.path.basename(cdir)}</title>"
            "<style>body{font-family:sans-serif} .c{display:inline-block;margin:8px;padding:8px;"
            "border:1px solid #ccc;vertical-align:top;max-width:620px} img{width:600px}</style></head><body>",
            f"<h2>Circuit {os.path.basename(cdir)} - {len(rows)} runs</h2>",
        ]
        for r in rows:
            img = os.path.join(r["folder"], "plot.png")
            rel = os.path.relpath(img, cdir).replace("\\", "/")
            pf = r.get("pulse_freq_hz", float("nan"))
            parts.append(
                f"<div class='c'><b>C2 = {_c2_label(r['C2'])}</b> "
                f"<span style='color:{col.get(r['state'], '#000')}'><b>{r['state']}</b></span><br>"
                f"diepte {r['depth']:.2f} | cycli {r['cycles']} | f = {pf:.4g} Hz | duty {r['duty']:.2f}<br>"
                f"<small>{r.get('reason', '')}</small><br>"
                + (f"<img src='{rel}'>" if os.path.isfile(img) else "<i>geen plot</i>") + "</div>"
            )
        parts.append("</body></html>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(parts))
        return path

    # ------------------------------------------------------------------
    # Tijdsschatting, bronbewaking en ngspice-uitvoering
    # ------------------------------------------------------------------
    def _speed_history(self):
        speeds = []
        for mp in glob.glob(os.path.join(self.circuit_dir(), "runs", "C2_*", "meta.json")):
            if not self._has_run(os.path.dirname(mp)):
                continue
            try:
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("last_run_seconds", 0) > 1 and m.get("steps_est", 0) > 0:
                    speeds.append(m["steps_est"] / m["last_run_seconds"])
            except Exception:
                pass
        return speeds

    def estimate_sim_seconds(self, c2, time_scale, tmax_s, speeds=None, max_points=None):
        speeds = self._speed_history() if speeds is None else speeds
        if not speeds:
            return None
        end = self._planned_end(float(c2), time_scale, tmax_s, max_points)
        return (end / tmax_s) / float(np.median(speeds))

    @staticmethod
    def _estimate_peak_ram_bytes(start_time_s, end_time_s, tmax_s, n_vars) -> int:
        """Schat piek-RAM van ngspice: adaptieve stappen zijn ~3.5x fijner dan tmax_s."""
        saved_span = max(0.0, float(end_time_s) - float(start_time_s))
        est_internal_rows = (saved_span / max(float(tmax_s), 1e-12)) * 3.5
        est_bytes = est_internal_rows * n_vars * 8 * 1.4 + 250_000_000
        return int(min(est_bytes, 7.5e9))

    def _acquire_ram_slot(self, est_ram_bytes: int, run_dir=None, max_wait_s=7200) -> int:
        """
        Voorkomt dat meerdere grote sims tegelijk starten en samen het RAM uitputten (pagefile-thrashing).
        Geeft het gereserveerde aantal bytes terug (vrij te geven via _release_ram_slot).
        """
        if psutil is None or not self.min_free_ram_gb:
            return 0
        min_free_bytes = int(self.min_free_ram_gb * 1e9)
        t0, warned = time.time(), False
        while True:
            if self._abort.is_set():
                raise RuntimeError("afgebroken door gebruiker")
            with self._ram_lock:
                avail = psutil.virtual_memory().available
                # Reservering dekt vooral de opbouwfase; al lopende sims zitten al deels in `avail`
                effective_avail = avail - int(0.65 * self._reserved_ram_bytes)
                if effective_avail >= min_free_bytes + est_ram_bytes or self._reserved_ram_bytes == 0:
                    self._reserved_ram_bytes += est_ram_bytes
                    time.sleep(1.5)  # korte spreiding zodat opvolgende workers realistischer RAM zien
                    return est_ram_bytes
            if time.time() - t0 > max_wait_s:
                with self._ram_lock:
                    self._reserved_ram_bytes += est_ram_bytes
                return est_ram_bytes
            if not warned:
                self._log(
                    f"RAM-bescherming: vrij RAM {psutil.virtual_memory().available/1e9:.1f} GB "
                    f"(nodig ~{(min_free_bytes + est_ram_bytes)/1e9:.1f} GB): wacht tot andere sim klaar is...",
                    run_dir,
                )
                warned = True
            time.sleep(5)

    def _release_ram_slot(self, reserved_bytes: int):
        if reserved_bytes > 0:
            with self._ram_lock:
                self._reserved_ram_bytes = max(0, self._reserved_ram_bytes - reserved_bytes)

    def _check_disk(self, workdir, start_time_s, end_time_s, save_step_s, tmax_s, n_vars, run_dir=None):
        """Controleer vooraf of er genoeg schijfruimte vrij is voor deze specifieke run."""
        try:
            free = shutil.disk_usage(workdir).free
        except OSError:
            return
        eff_dt = min(float(save_step_s), float(tmax_s))
        saved_span = max(0.0, float(end_time_s) - float(start_time_s))
        need = (saved_span / eff_dt) * n_vars * 8 * 2.5
        min_free = self.min_free_disk_gb * 1e9
        if free < need + min_free:
            raise SimulationError(
                f"Te weinig schijfruimte: ~{need/1e9:.2f} GB nodig + {self.min_free_disk_gb:.1f} GB marge, "
                f"maar slechts {free/1e9:.1f} GB vrij.",
                fatal=True,
            )

    def _run_ngspice(self, workdir, cir_name, data_name, out_log_name, timeout_s):
        cmd = [os.path.abspath(self.ngspice_exe), "-b", cir_name]
        out_log = os.path.join(workdir, out_log_name)
        data_file = os.path.join(workdir, data_name)
        max_bytes = int(self.max_raw_gb * 1e9)
        min_free_bytes = int(self.min_free_disk_gb * 1e9)

        creationflags = 0
        startupinfo = None
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = getattr(subprocess, "SW_HIDE", 0)

        t0 = time.perf_counter()
        abort_reason = None
        with open(out_log, "w", encoding="utf-8", errors="replace") as f_out:
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                stdout=f_out,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
                startupinfo=startupinfo,
            )
            with self._proc_lock:
                self._procs.add(proc)
            try:
                while proc.poll() is None:
                    if self._abort.is_set():
                        proc.kill()
                        proc.wait()
                        raise RuntimeError("afgebroken door gebruiker")
                    if timeout_s is not None and (time.perf_counter() - t0) > timeout_s:
                        proc.kill()
                        proc.wait()
                        raise subprocess.TimeoutExpired(cmd, timeout_s)
                    try:
                        if os.path.isfile(data_file) and os.path.getsize(data_file) > max_bytes:
                            abort_reason = (f"Tussenbestand overschrijdt limiet van {self.max_raw_gb:.1f} GB "
                                            "(te veel interne tijdstappen in ngspice).")
                            proc.kill()
                            proc.wait()
                            break
                        if shutil.disk_usage(workdir).free < min_free_bytes:
                            abort_reason = (f"Vrije schijfruimte onder {self.min_free_disk_gb:.1f} GB gezakt; "
                                            "simulatie gestopt om volle schijf te voorkomen.")
                            proc.kill()
                            proc.wait()
                            break
                    except OSError:
                        pass
                    time.sleep(0.5)
            finally:
                with self._proc_lock:
                    self._procs.discard(proc)

        try:
            with open(out_log, encoding="utf-8", errors="replace") as f:
                combined_out = f.read()
        except OSError:
            combined_out = ""
        finally:
            _safe_remove(out_log, retries=6, delay=0.25)

        if abort_reason:
            raise SimulationError(abort_reason, memory_related=True)
        return combined_out, "", proc.returncode

    def _kill_all(self):
        with self._proc_lock:
            procs = list(self._procs)
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass

    @classmethod
    def auto_times(cls, p, time_scale=1.0):
        tau = p["R2"] * p["C2"]
        total = float(np.clip(cls.AUTO_N_TAU * tau, cls.AUTO_MIN_TOTAL, cls.AUTO_MAX_TOTAL)) * time_scale
        return total, 0.0

    def _planned_end(self, c2, time_scale, tmax_s, max_points=None):
        """Geplande eindtijd: automatische duur, begrensd door max_points tijdstappen."""
        total, _ = self.auto_times({**self.params, "C2": float(c2)}, time_scale)
        return min(total, int(max_points or self.max_points) * tmax_s)

    def _resolve_start_time(self, end_time_s, start_time_s=None, start_frac=None, analysis_start_s=None) -> float:
        """Bepaal TSTART zodat de opstartfase wel gesimuleerd maar niet weggeschreven wordt."""
        end_s = float(end_time_s)
        if start_time_s is not None:
            t_start = float(start_time_s)
        elif analysis_start_s is not None:
            t_start = float(analysis_start_s)
        else:
            frac = self.start_frac if start_frac is None else float(start_frac)
            t_start = frac * end_s
        return float(np.clip(t_start, 0.0, max(0.0, 0.9 * end_s)))

    def _build_deck(self, p, end_time_s, start_time_s, save_step_s, tmax_s, nodes, uic, raw_mode,
                    data_name, c2_ic_v=None):
        vectors = " ".join(f"v({n})" for n in nodes)
        tran = f"tran {save_step_s} {end_time_s} {start_time_s} {tmax_s}{' uic' if uic else ''}"
        lines = [
            self.build_netlist(p, resolve_lib=True),
            f".option temp={self.temperature} tnom={self.nominal_temperature}",
        ]
        if c2_ic_v is not None:
            lines.append(f".ic v(Net-_C4-Pad1_)={float(c2_ic_v)}")
        lines.append(f".save {vectors}")
        if raw_mode:
            lines += [
                ".control",
                "set filetype=binary",
                tran,
                f"write {data_name} {vectors}",
                "quit",
                ".endc",
                ".end",
            ]
        else:
            lines += [
                ".control",
                "set wr_singlescale",
                tran,
                f"wrdata {data_name} {vectors}",
                "quit",
                ".endc",
                ".end",
            ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _memory_related(text, rc):
        low = (text or "").lower()
        return rc in _CRASH_RCS or any(pat in low for pat in _MEMORY_PATTERNS)

    def run_transient(
        self,
        overrides=None,
        end_time_s=None,
        start_time_s=None,
        start_frac=None,
        analysis_start_s=None,
        c2_ic_v=_UNSET,
        time_scale=1.0,
        save_step_s=DEFAULT_SAVE_STEP,
        tmax_s=DEFAULT_TMAX,
        nodes=DEFAULT_NODES,
        use_initial_condition=None,
        timeout_s=None,
        run_dir=None,
        env_block_s=DEFAULT_ENV_BLOCK_S,
        max_points=None,
    ):
        """Draai 1 transient. Geeft (gereduceerde data, info) terug."""
        if not os.path.isfile(self.ngspice_exe):
            raise FileNotFoundError(f"ngspice niet gevonden op: {self.ngspice_exe}")

        uic, eff_sfrac, eff_ic = self._effective_sim_opts(use_initial_condition, start_frac, c2_ic_v)
        max_points = int(max_points or self.max_points)
        p = {**self.params, **(overrides or {})}
        auto_end, _ = self.auto_times(p, time_scale)
        end_time_s = auto_end if end_time_s is None else end_time_s
        cap_end = max_points * tmax_s
        if end_time_s > cap_end:
            self._log(f"WAARSCHUWING C2={p['C2']:.3e}: simulatie ingekort van {_fmt_t(end_time_s)} naar "
                      f"{_fmt_t(cap_end)} (max_points={max_points:,}). Verhoog tmax of max_points voor langer.",
                      run_dir)
            end_time_s = cap_end

        start_time_s = self._resolve_start_time(end_time_s, start_time_s, eff_sfrac, analysis_start_s)

        nodes = list(nodes)
        raw_mode = self.output_mode == "raw"

        # Unieke bestandsnaam per poging voorkomt WinError 32 als Windows Defender een vorig bestand nog scant
        tag = f"{os.getpid()}_{threading.get_ident()}_{time.monotonic_ns()}"
        data_name = f"data_{tag}.raw" if raw_mode else f"wrdata_{tag}.txt"
        out_log_name = f"_ngspice_out_{tag}.txt"
        deck = self._build_deck(p, end_time_s, start_time_s, save_step_s, tmax_s, nodes,
                                uic, raw_mode, data_name=data_name, c2_ic_v=eff_ic)

        tmpctx = None
        if run_dir is None:
            tmpctx = tempfile.TemporaryDirectory()
            workdir = tmpctx.name
        else:
            workdir = run_dir
            os.makedirs(workdir, exist_ok=True)

        data_path = os.path.join(workdir, data_name)
        reserved_ram = 0
        try:
            with open(os.path.join(workdir, "sim.cir"), "w", encoding="utf-8") as f:
                f.write(deck)

            # Probeer eventuele oudere achtergebleven tussenbestanden rustig op te ruimen zonder te crashen
            for old_pat in ("data*.raw", "wrdata*.txt"):
                for old_p in glob.glob(os.path.join(workdir, old_pat)):
                    if os.path.abspath(old_p) != os.path.abspath(data_path):
                        _safe_remove(old_p, retries=3, delay=0.2)

            n_vars = len(nodes) + 1
            self._check_disk(workdir, start_time_s, end_time_s, save_step_s, tmax_s, n_vars, run_dir)
            est_ram = self._estimate_peak_ram_bytes(start_time_s, end_time_s, tmax_s, n_vars)
            reserved_ram = self._acquire_ram_slot(est_ram, run_dir)

            stdout, stderr, rc = self._run_ngspice(workdir, "sim.cir", data_name, out_log_name, timeout_s)
            if run_dir is not None:
                with open(os.path.join(workdir, "ngspice.log"), "a", encoding="utf-8") as f:
                    f.write(f"===== {datetime.now().isoformat(timespec='seconds')} "
                            f"tstart={start_time_s:.4g}s end={end_time_s:.4g}s tmax={tmax_s:.3g}s "
                            f"ic={eff_ic} uic={uic} mode={self.output_mode} rc={rc} =====\n")
                    f.write(stdout + "\n" + stderr + "\n")

            if rc != 0 or not os.path.isfile(data_path):
                tail = (stdout[-1500:] + "\n" + stderr[-1500:]).strip()
                raise SimulationError(f"Simulatie mislukt (rc={rc}).\n{tail}",
                                      memory_related=self._memory_related(stdout + stderr, rc))

            if raw_mode:
                names, n_vars_raw, offset, n_rows = read_raw_header(data_path)
                cols = {"time": 0}
                for n in nodes:
                    key = f"v({n})".lower()
                    if key not in names:
                        raise SimulationError(f"Vector {key} ontbreekt in raw-bestand. Aanwezig: {names}", fatal=True)
                    cols[n] = names.index(key)
                chunks = iter_raw_chunks(data_path, n_vars_raw, offset, n_rows)
            else:
                chunks, cols = self._wrdata_chunks(data_path, nodes)

            data, n_rows, block = reduce_chunks(chunks, {n: cols[n] for n in nodes}, nodes[0],
                                                start_time_s, end_time_s, env_block_s)
        finally:
            self._release_ram_slot(reserved_ram)
            _safe_remove(data_path, retries=12, delay=0.5)
            if tmpctx:
                try:
                    tmpctx.cleanup()
                except OSError:
                    pass

        return data, {
            "n_points": int(n_rows),
            "start_time_s": float(start_time_s),
            "end_time_s": float(end_time_s),
            "block_s": float(block),
        }

    def _wrdata_chunks(self, path, nodes):
        """Fallback-modus: leest de (grote) tekstdump volledig; gebruik 'raw' voor lange simulaties."""
        try:
            import pandas as pd
            arr = pd.read_csv(path, sep=r"\s+", header=None, engine="c").to_numpy(dtype=float)
        except ImportError:
            arr = np.loadtxt(path)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        single = arr.shape[1] == 1 + len(nodes)
        cols = {"time": 0}
        for i, n in enumerate(nodes):
            cols[n] = 1 + i if single else 1 + 2 * i
            if cols[n] >= arr.shape[1]:
                raise SimulationError(f"Ontbrekende kolom voor node '{n}' in simulatie-output.", fatal=True)
        chunks = (arr[i:i + RAW_CHUNK_ROWS] for i in range(0, arr.shape[0], RAW_CHUNK_ROWS))
        return chunks, cols

    def _run_with_retry(self, c2, rdir, scale, tmax_s, save_step_s, uic, env_block_s, max_points,
                        start_time_s, start_frac, analysis_start_s, c2_ic_v):
        last = None
        for attempt in range(self.retries + 1):
            if self._abort.is_set():
                raise RuntimeError("afgebroken door gebruiker")
            try:
                return self.run_transient(
                    {"C2": c2}, start_time_s=start_time_s, start_frac=start_frac,
                    analysis_start_s=analysis_start_s, c2_ic_v=c2_ic_v,
                    time_scale=scale, tmax_s=tmax_s, save_step_s=save_step_s,
                    use_initial_condition=uic, run_dir=rdir,
                    env_block_s=env_block_s, max_points=max_points,
                )
            except (SimulationError, PermissionError) as e:
                last = e
                fatal = getattr(e, "fatal", False)
                mem_rel = getattr(e, "memory_related", isinstance(e, PermissionError))
                if fatal or attempt >= self.retries or self._abort.is_set():
                    break
                wait_s = self.retry_delay_s * (attempt + 1)
                kind = "geheugen/crash" if mem_rel else "fout"
                first_line = str(e).splitlines()[0][:140]
                self._log(f"C2={_c2_label(c2)}: simulatie mislukt ({kind}: {first_line}); "
                          f"nieuwe poging {attempt + 2}/{self.retries + 1} over {wait_s}s", rdir)
                for _ in range(int(wait_s)):
                    if self._abort.is_set():
                        break
                    time.sleep(1)
        raise last

    # ------------------------------------------------------------------
    # Envelope en pulsing-detectie (op de gereduceerde data)
    # ------------------------------------------------------------------
    @staticmethod
    def _env_all(data):
        return 0.5 * (np.asarray(data["/OUT_max"], dtype=float) - np.asarray(data["/OUT_min"], dtype=float))

    @staticmethod
    def _slice_after_startup(data, analysis_start_s=None):
        t = np.asarray(data["time"], dtype=float)
        t0 = float(t[0]) if len(t) else 0.0
        t1 = float(t[-1]) if len(t) else 0.0
        if analysis_start_s is None:
            cut_s = t0 if t0 > 1e-12 else 0.5 * (t0 + t1)
        else:
            cut_s = float(np.clip(analysis_start_s, t0, t1))
        mask = t >= cut_s
        if np.count_nonzero(mask) < 20:
            mask = np.ones_like(t, dtype=bool)
            cut_s = t0
        return t, mask, cut_s

    @classmethod
    def envelope(cls, data, analysis_start_s=None):
        t, mask, _ = cls._slice_after_startup(data, analysis_start_s)
        return t[mask], cls._env_all(data)[mask]

    @classmethod
    def analyse(cls, data, min_amp_v=0.05, depth_thr=0.4, min_cycles=3,
                analysis_start_s=None, pct=(1, 99)) -> dict:
        t, mask, cut_s = cls._slice_after_startup(data, analysis_start_s)
        tb = t[mask]
        env = cls._env_all(data)[mask]
        if len(env) < 10:
            raise ValueError("Te weinig envelope-punten voor analyse.")

        lo, hi = np.percentile(env, list(pct))
        amp = float(hi)
        bias_node = "Net-_C4-Pad1_" if "Net-_C4-Pad1_" in data else ("Net-_C2-Pad1_" if "Net-_C2-Pad1_" in data else None)
        c2_arr = np.asarray(data[bias_node], dtype=float)[mask] if bias_node else None
        c2_ripple = float(np.ptp(c2_arr)) if c2_arr is not None and len(c2_arr) else float("nan")
        out = {
            "amp_v": amp, "depth": 0.0, "cycles": 0, "duty": float("nan"),
            "pulse_freq_hz": float("nan"), "pulse_period_s": float("nan"),
            "c2_ripple_v": c2_ripple, "env_lo": float("nan"), "env_hi": float("nan"),
            "env_mid": float("nan"), "depth_thr": depth_thr, "min_cycles": min_cycles,
            "min_amp_v": min_amp_v, "analysis_start_s": cut_s, "reason": "",
        }

        if amp < min_amp_v:
            out["state"] = "DEAD"
            out["reason"] = f"RF-amplitude {amp:.3f} V < {min_amp_v} V (geen oscillatie na {cut_s*1e6:.1f} us)"
            return out

        depth = float((hi - lo) / hi) if hi > 0 else 0.0
        mid, band = 0.5 * (hi + lo), 0.1 * (hi - lo)
        on = env[0] > mid
        rising = []
        for i, e in enumerate(env):
            if on and e < mid - band:
                on = False
            elif (not on) and e > mid + band:
                on = True
                rising.append(float(tb[i]))
        cycles = len(rising)
        out["depth"] = depth
        out["cycles"] = cycles
        out["duty"] = float(np.mean(env > mid))
        out["env_lo"], out["env_hi"], out["env_mid"] = float(lo), float(hi), float(mid)
        if cycles >= 2:
            out["pulse_freq_hz"] = float(1.0 / np.mean(np.diff(rising)))
            out["pulse_period_s"] = float(np.mean(np.diff(rising)))

        if depth > depth_thr and cycles >= min_cycles:
            out["state"] = "PULSING"
            out["reason"] = (f"modulatiediepte {depth:.2f} > {depth_thr} en {cycles} cycli >= {min_cycles} "
                             f"(vanaf {cut_s*1e6:.1f} us)")
        elif depth > depth_thr:
            out["state"] = "UNSTEADY"
            out["reason"] = (f"modulatiediepte {depth:.2f} > {depth_thr}, maar slechts {cycles} cycli "
                             f"(< {min_cycles}) na {cut_s*1e6:.1f} us: langere simulatie nodig")
        else:
            out["state"] = "CONTINUOUS"
            out["reason"] = f"modulatiediepte {depth:.2f} <= {depth_thr}: envelope is vlak (vanaf {cut_s*1e6:.1f} us)"
            out["cycles"] = 0
            out["duty"] = float("nan")
            out["pulse_freq_hz"] = float("nan")
            out["pulse_period_s"] = float("nan")
        return out

    # ------------------------------------------------------------------
    # Evaluatie en parallelle batch
    # ------------------------------------------------------------------
    def evaluate(self, c2, time_scale=1.0, tmax_s=DEFAULT_TMAX, save_step_s=DEFAULT_SAVE_STEP,
                 use_initial_condition=None, analysis_start_s=None, max_extensions=2,
                 force=False, env_block_s=DEFAULT_ENV_BLOCK_S, max_points=None,
                 start_time_s=None, start_frac=None, c2_ic_v=_UNSET, **analysis_kw) -> dict:
        max_points = int(max_points or self.max_points)
        uic, eff_sfrac, eff_ic = self._effective_sim_opts(use_initial_condition, start_frac, c2_ic_v)
        c2 = float(f"{float(c2):.6e}")
        t_call = time.perf_counter()
        cdir = self.circuit_dir()
        skey = self.settings_key(time_scale, tmax_s, save_step_s, uic=uic,
                                 analysis_start_s=analysis_start_s, env_block_s=env_block_s,
                                 max_points=max_points, start_time_s=start_time_s,
                                 start_frac=eff_sfrac, c2_ic_v=eff_ic)
        rdir = self._run_dir(cdir, c2, skey)

        data, scale, ext, sim_seconds, last_run_s = None, time_scale, 0, 0.0, 0.0
        sim_start_s, sim_end_s, n_points, block_s = 0.0, 0.0, 0, env_block_s
        from_cache = False
        if self.use_cache and not force:
            loaded = self._load_run(rdir)
            if loaded:
                data, meta = loaded
                scale, ext = meta["time_scale_used"], meta["extensions"]
                sim_seconds, last_run_s = meta["sim_seconds"], meta.get("last_run_seconds", 0.0)
                sim_start_s = meta.get("sim_start_s", 0.0)
                sim_end_s, n_points = meta.get("sim_end_s", 0.0), meta.get("n_points", 0)
                block_s = meta.get("env_block_eff_s", env_block_s)
                from_cache = True
                self._log(f"C2={c2:.4e}: data uit cache geladen", rdir, console=False)
        had_good_cache = from_cache

        os.makedirs(rdir, exist_ok=True)
        try:
            note = ""
            while True:
                if data is None:
                    if self._abort.is_set():
                        raise RuntimeError("afgebroken door gebruiker")
                    self._log(f"C2={c2:.4e}: start simulatie (time_scale={scale:g}, start_frac={eff_sfrac:g}, "
                              f"c2_ic={eff_ic}, uic={uic}, tmax={tmax_s:.3g}s, save_step={save_step_s:.3g}s, "
                              f"modus={self.output_mode}, verlenging {ext})", rdir, console=False)
                    t0 = time.perf_counter()
                    data, info = self._run_with_retry(
                        c2, rdir, scale, tmax_s, save_step_s, uic, env_block_s, max_points,
                        start_time_s, eff_sfrac, analysis_start_s, eff_ic,
                    )
                    last_run_s = time.perf_counter() - t0
                    sim_seconds += last_run_s
                    sim_start_s = info["start_time_s"]
                    sim_end_s, n_points, block_s = info["end_time_s"], info["n_points"], info["block_s"]
                    from_cache = False
                    self._log(f"C2={c2:.4e}: simulatie klaar in {_fmt_dur(last_run_s)} "
                              f"(TSTART={_fmt_t(sim_start_s)}..{_fmt_t(sim_end_s)}, {n_points:,} opgeslagen punten "
                              f"-> {len(data['time']):,} envelope-punten)",
                              rdir, console=False)
                res = self.analyse(data, analysis_start_s=analysis_start_s, **analysis_kw)
                self._log(f"C2={c2:.4e}: analyse -> {res['state']} depth={res['depth']:.2f} "
                          f"cycli={res['cycles']} f={res['pulse_freq_hz']:.4g} Hz", rdir, console=False)
                if res["state"] != "UNSTEADY" or ext >= max_extensions:
                    break
                cur_plan = self._planned_end(c2, scale, tmax_s, max_points)
                next_plan = self._planned_end(c2, scale * 2, tmax_s, max_points)
                if next_plan <= cur_plan * 1.05:
                    note = f" [verlengen niet mogelijk: max_points={max_points:,} bereikt]"
                    break
                scale *= 2
                ext += 1
                data = None
            res["reason"] += note

            self._save_run(rdir, data, {
                "C2": c2, "circuit_id": os.path.basename(cdir), "settings_key": skey,
                "time_scale_requested": time_scale, "time_scale_used": scale, "extensions": ext,
                "tmax_s": tmax_s, "save_step_s": save_step_s, "uic": uic,
                "c2_ic_v": eff_ic, "start_frac": eff_sfrac,
                "analysis_start_s": analysis_start_s, "env_block_eff_s": block_s,
                "sim_start_s": float(sim_start_s), "sim_end_s": float(sim_end_s),
                "n_points": int(n_points), "steps_est": float(sim_end_s / tmax_s),
                "last_run_seconds": last_run_s, "sim_seconds": sim_seconds,
                "output_mode": self.output_mode,
                "finished": datetime.now().isoformat(timespec="seconds"),
            })

            plot_path = os.path.join(rdir, "plot.png")
            if self.make_plots and (not from_cache or not os.path.isfile(plot_path)):
                try:
                    self._save_run_plot(rdir, data, res, c2)
                except Exception as e:
                    self._log(f"C2={c2:.4e}: plot maken mislukt: {e}", rdir, console=False)
            res.update(plot_path=os.path.abspath(plot_path) if os.path.isfile(plot_path) else None,
                       run_dir=os.path.abspath(rdir))
            res.update(C2=c2, settings_key=skey, time_scale_used=scale, extensions=ext,
                       sim_start_s=float(sim_start_s), sim_end_s=float(sim_end_s),
                       c2_ic_v=eff_ic, uic=uic, n_points=int(n_points),
                       sim_seconds=sim_seconds, last_run_seconds=last_run_s, from_cache=from_cache,
                       elapsed_s=time.perf_counter() - t_call)
            self._write_json(os.path.join(rdir, "result.json"), res)
            return res
        except Exception as e:
            if not self._abort.is_set():
                self._log(f"C2={c2:.4e}: FOUT: {str(e)[:200]}", rdir, console=False)
                self._save_failure(cdir, rdir, c2, e)
            if not had_good_cache:
                shutil.rmtree(rdir, ignore_errors=True)
            raise

    def run_batch(self, c2_values, workers=None, heartbeat_s=30, **kw):
        workers = workers or self.max_workers
        vals = sorted({float(f"{float(c):.6e}") for c in c2_values})
        ts = kw.get("time_scale", 1.0)
        tm = kw.get("tmax_s", DEFAULT_TMAX)
        ss = kw.get("save_step_s", DEFAULT_SAVE_STEP)
        uic, eff_sfrac, eff_ic = self._effective_sim_opts(
            kw.get("use_initial_condition", None),
            kw.get("start_frac", None),
            kw.get("c2_ic_v", _UNSET),
        )
        a_start = kw.get("analysis_start_s", None)
        s_time = kw.get("start_time_s", None)
        ebs = kw.get("env_block_s", DEFAULT_ENV_BLOCK_S)
        mp = int(kw.get("max_points") or self.max_points)
        cdir = self.circuit_dir()
        self._cleanup_stale_raw()
        skey = self.settings_key(ts, tm, ss, uic=uic, analysis_start_s=a_start, env_block_s=ebs,
                                 max_points=mp, start_time_s=s_time, start_frac=eff_sfrac, c2_ic_v=eff_ic)

        cached = [c for c in vals if self.use_cache and self._has_run(self._run_dir(cdir, c, skey))]
        todo = [c for c in vals if c not in cached]
        free_gb = shutil.disk_usage(cdir).free / 1e9
        self._log(f"Circuit-ID {os.path.basename(cdir)} | map: {cdir} | vrij op schijf: {free_gb:.1f} GB")
        self._log(f"Batch: {len(vals)} waarden ({len(cached)} al in cache, {len(todo)} te simuleren) "
                  f"| {workers} parallelle workers | modus: {self.output_mode} "
                  f"| TSTART={eff_sfrac*100:.0f}% | C2_ic={eff_ic}V (uic={uic})")
        if psutil is None:
            self._log("Tip: 'pip install psutil' activeert RAM-bewaking (wacht met starten bij weinig vrij RAM).")

        speeds = self._speed_history()
        if todo:
            ests = [self.estimate_sim_seconds(c, ts, tm, speeds, mp) for c in todo]
            if speeds and all(e is not None for e in ests):
                wall = max(sum(ests) / workers, max(ests))
                self._log(f"Schatting o.b.v. {len(speeds)} eerdere runs: ~{_fmt_dur(np.median(ests))} per sim "
                          f"(min {_fmt_dur(min(ests))}, max {_fmt_dur(max(ests))}); "
                          f"hele batch ~{_fmt_dur(wall)}")
            else:
                self._log("Nog geen tijdreferentie voor dit circuit; schatting volgt na de eerste voltooide sim.")

        self._abort.clear()
        running, rlock = {}, threading.Lock()
        stop = threading.Event()

        def job(c2):
            with rlock:
                running[c2] = time.perf_counter()
            try:
                return self.evaluate(c2, **kw)
            finally:
                with rlock:
                    running.pop(c2, None)

        results, failed = [], []
        done, computed, computed_time = 0, 0, 0.0
        t_batch = time.perf_counter()

        def _progress_txt() -> str:
            pct_all = (100.0 * done / len(vals)) if vals else 100.0
            sim_part = f", {computed}/{len(todo)} nieuwe sims" if todo else ""
            fail_part = f", {len(failed)} mislukt" if failed else ""
            return f"Voortgang: {done}/{len(vals)} totaal ({pct_all:.0f}%){sim_part}{fail_part}"

        def heartbeat():
            while not stop.wait(heartbeat_s):
                with rlock:
                    items = [(c, time.perf_counter() - t0) for c, t0 in running.items()]
                ram = f" | vrij RAM {psutil.virtual_memory().available/1e9:.1f} GB" if psutil else ""
                disk = f" | vrij schijf {shutil.disk_usage(cdir).free/1e9:.1f} GB"
                if items:
                    txt = ", ".join(f"{_c2_label(c)} ({_fmt_dur(e)})" for c, e in sorted(items))
                    self._log(f"... bezig ({_progress_txt()}): {txt}{ram}{disk}")
                else:
                    self._log(f"... bezig ({_progress_txt()}){ram}{disk}")

        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()

        ex = ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {ex.submit(job, c): c for c in todo + cached}
            pending = set(futs)
            while pending:
                finished, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                for fut in finished:
                    c = futs[fut]
                    done += 1
                    try:
                        r = fut.result()
                    except Exception as e:
                        failed.append(c)
                        self._log(f"[{done:3d}/{len(vals)}] FOUT bij C2={_c2_label(c)} "
                                  f"({_progress_txt()}): {str(e)[:300]}")
                        continue
                    results.append(r)
                    if not r["from_cache"]:
                        computed += 1
                        computed_time += r["last_run_seconds"]
                    eta_txt = ""
                    if computed and computed < len(todo):
                        eta = (len(todo) - computed) * (computed_time / computed) / workers
                        eta_txt = f" | gem. {_fmt_dur(computed_time/computed)}/sim, ETA ~{_fmt_dur(eta)}"
                    src = "cache" if r["from_cache"] else f"sim {_fmt_dur(r['last_run_seconds'])}"
                    ext = f" ext={r['extensions']}" if r["extensions"] else ""
                    self._log(f"[{done:3d}/{len(vals)}] C2={_c2_label(r['C2']):>10s}  {r['state']:10s} "
                              f"depth={r['depth']:.2f} cycli={r['cycles']:3d} f={_fmt_hz(r['pulse_freq_hz'])}"
                              f" ({src}{ext}) [{_progress_txt()}]{eta_txt}")
                    if self.detail:
                        self._print_block(self._stats_lines(r, done, len(vals)))
        except KeyboardInterrupt:
            self._log(f"ONDERBROKEN ({_progress_txt()}): lopende simulaties worden gestopt. "
                      "Voltooide runs blijven bewaard; start opnieuw om verder te gaan.")
            self._abort.set()
            ex.shutdown(wait=False, cancel_futures=True)
            self._kill_all()
            raise
        finally:
            stop.set()
            ex.shutdown(wait=True)
            try:
                self.export_summary()
                self.export_overview()
            except Exception:
                pass

        self._log(f"Batch klaar in {_fmt_dur(time.perf_counter()-t_batch)} — {_progress_txt()}"
                  + (f" (logs in {os.path.join(cdir, 'failed')}; bij herstart opnieuw geprobeerd)" if failed else ""))
        ov = os.path.join(cdir, "overview.html")
        if os.path.isfile(ov):
            self._log(f"Overzicht met alle plots: {Path(os.path.abspath(ov)).as_uri()}")
        return sorted(results, key=lambda r: r["C2"])

    def run_n(self, n_runs=2, c2_min=DEFAULT_C2_MIN, c2_max=DEFAULT_C2_MAX,
              c2_values=None, e24_threshold=DEFAULT_E24_THRESHOLD, **kw):
        if c2_values is None:
            c2_values = build_c2_sweep(n_runs, c2_min, c2_max, e24_threshold=e24_threshold)
        else:
            c2_values = [_snap_to_series(c, E12_SERIES) for c in c2_values]
        return self.run_batch(c2_values, **kw)

    # ------------------------------------------------------------------
    # Plot en console-statistiek
    # ------------------------------------------------------------------
    def _save_run_plot(self, rdir, data, res, c2):
        fig = Figure(figsize=(10, 6.8))
        FigureCanvasAgg(fig)
        ax1, ax2 = fig.subplots(2, 1, sharex=True)
        a_start = res.get("analysis_start_s", None)
        t = np.asarray(data["time"], dtype=float)
        env = self._env_all(data)
        ax1.plot(t * 1e6, env, lw=1.1, color="tab:blue", label="RF-envelope V(OUT)")
        if a_start is not None:
            ax1.axvline(a_start * 1e6, color="purple", ls="-.", lw=1.0, label="Start analyse")
        for key, ls, lab in (("env_hi", ":", "hoog (99%)"), ("env_mid", "--", "drempel"),
                             ("env_lo", ":", "laag (1%)")):
            if np.isfinite(res.get(key, np.nan)):
                ax1.axhline(res[key], color="gray", ls=ls, lw=0.8, label=lab)
        ax1.set_ylabel("RF-envelope V(OUT) [V]")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)

        if a_start is not None:
            ax2.axvline(a_start * 1e6, color="purple", ls="-.", lw=1.0, label="Start analyse")
        if "/Collector" in data:
            ax2.plot(t * 1e6, np.asarray(data["/Collector"]), color="tab:red", lw=0.9, label="V(/Collector) (gem.)")
        if "Net-_C4-Pad1_" in data:
            ax2.plot(t * 1e6, np.asarray(data["Net-_C4-Pad1_"]), color="tab:orange", lw=0.9, alpha=0.85,
                     label="V(Net-_C4-Pad1_) bias (gem.)")
        ax2.set_ylabel("Spanning [V]")
        ax2.set_xlabel("Tijd vanaf start [us]")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right", fontsize=8)

        pf = res["pulse_freq_hz"]
        fig.suptitle(f"C2 = {_c2_label(c2)}  ->  {res['state']}   |   diepte {res['depth']:.2f}, "
                     f"{res['cycles']} cycli, f_puls = {pf:.4g} Hz, duty {res['duty']:.2f}\n{res['reason']}",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(rdir, "plot.png"), dpi=110)

    def _print_block(self, lines):
        text = "\n".join(lines)
        with self._log_lock:
            if self.verbose:
                print(text, flush=True)
            try:
                with open(os.path.join(self.circuit_dir_cached(), "session.log"), "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError:
                pass

    def _stats_lines(self, r, idx, total):
        pf = r["pulse_freq_hz"]
        a_start = r.get("analysis_start_s", float("nan"))
        sim_start = r.get("sim_start_s", 0.0)
        bar = "+" + "-" * 70
        L = [
            bar,
            f"| [{idx}/{total}] C2 = {_c2_label(r['C2'])}   ->   {r['state']}",
            f"|  Reden             : {r.get('reason', '')}",
            f"|  Analysevenster    : vanaf {_fmt_t(a_start)} (TSTART = {_fmt_t(sim_start)})",
            f"|  Envelope-diepte   : {r['depth']:.3f}   (drempel {r.get('depth_thr', '?')}; "
            f"lo/hi = {r.get('env_lo', float('nan')):.3f} / {r.get('env_hi', float('nan')):.3f} V)",
            f"|  Pulscycli         : {r['cycles']}   (minimaal {r.get('min_cycles', '?')})",
            f"|  Pulsfrequentie    : {pf:.4g} Hz   (periode {_fmt_t(r.get('pulse_period_s'))})"
            if np.isfinite(pf) else "|  Pulsfrequentie    : - (niet bepaalbaar)",
            f"|  Duty cycle        : {r['duty']:.2f}" if np.isfinite(r["duty"]) else "|  Duty cycle        : -",
            f"|  RF-amplitude      : {r['amp_v']:.3f} V",
            f"|  Bias-rimpel       : {r['c2_ripple_v']:.3f} Vpp",
            f"|  Simulatie         : " + ("uit cache" if r["from_cache"] else f"{_fmt_dur(r['last_run_seconds'])} rekentijd")
            + f" | {_fmt_t(sim_start)}..{_fmt_t(r['sim_end_s'])} opgeslagen | {r.get('n_points', 0):,} punten"
            + (f" | {r['extensions']}x verlengd" if r["extensions"] else ""),
        ]
        if r.get("plot_path"):
            L.append(f"|  Plot (pad)        : {r['plot_path']}")
            L.append(f"|  Plot (link)       : {Path(r['plot_path']).as_uri()}")
        L.append(f"|  Map               : {r.get('run_dir', '')}")
        L.append(bar)
        return L


if __name__ == "__main__":
    # ======================= INSTELLINGEN =======================
    CIRCUITS_DIR = "circuits"
    CIRCUIT_NAME = None      # bv. "default" om uit `circuits/` te laden; None = hieronder instellen
    SAVE_AS = "default"      # bewaar het actieve circuit in `circuits/<SAVE_AS>.json`; None = niet opslaan

    N_RUNS = 100               # aantal simulaties; bij >= E24_THRESHOLD wordt eerst E12 en daarna E24 gekozen
    C2_MIN = DEFAULT_C2_MIN  # 5pF
    C2_MAX = DEFAULT_C2_MAX  # 100nF
    E24_THRESHOLD = DEFAULT_E24_THRESHOLD
    C2_LIST = None           # vaste lijst, bv. [10e-12, 100e-9]; overschrijft N_RUNS/C2_MIN/C2_MAX

    LIB_PATH = r"rfnpn.lib"
    NGSPICE_EXE = r"Spice64\bin\ngspice.exe"
    RESULTS_ROOT = "sim_results"
    MAX_WORKERS = 6          # 6 voorkomt RAM-uitputting/pagefile-thrashing bij grote C2-waarden
    TIME_SCALE = None        # None = standaard; 2 = dubbele simulatieduur
    TMAX = DEFAULT_TMAX
    SAVE_STEP = DEFAULT_SAVE_STEP

    # --- TSTART & voorladen van C2 (.ic zonder uic) ---
    START_FRAC = DEFAULT_START_FRAC  # 0.5 = eerste 50% van de simulatie niet wegschrijven (TSTART)
    C2_IC_V = DEFAULT_C2_IC_V        # 0.85 V voorlaadspanning op C2 (Net-_C4-Pad1_); None = uit
    USE_UIC = False                  # False = behoud DC-werkpunt (.ic werkt zonder uic, voorkomt t=0 schok)
    ANALYSIS_START_S = None          # None = start direct vanaf TSTART; of expliciet tijdstip in s

    # --- Geheugen & schijfbeveiliging ---
    OUTPUT_MODE = "raw"      # "raw" = streamen naar schijf (aanbevolen); "wrdata" = oude tekstdump (veel RAM)
    MAX_POINTS = DEFAULT_MAX_POINTS   # max. tijdstappen per sim (70M ~ 105 ms bij TMAX=1.5ns)
    MIN_FREE_RAM_GB = 2.5    # wacht met starten tot zoveel RAM + geschatte sim-RAM vrij is (vereist psutil)
    MIN_FREE_DISK_GB = 2.0   # stop simulatie als vrije schijfruimte onder deze grens zakt
    MAX_RAW_GB = 12.0        # max. grootte van 1 tijdelijk data.raw bestand (grote C2's halen 3-6 GB)
    RETRIES = 2              # extra pogingen als ngspice crasht/faalt
    OVERRIDES = {}           # bv. {"R1": 50e3, "C4": 5e-12} (geeft nieuw circuit-ID)
    # =============================================================

    circuit = RFTransmitterCircuit(
        lib_path=LIB_PATH,
        ngspice_exe=NGSPICE_EXE,
        results_root=RESULTS_ROOT,
        circuits_dir=CIRCUITS_DIR,
        max_workers=MAX_WORKERS,
        output_mode=OUTPUT_MODE,
        max_points=MAX_POINTS,
        min_free_ram_gb=MIN_FREE_RAM_GB,
        min_free_disk_gb=MIN_FREE_DISK_GB,
        max_raw_gb=MAX_RAW_GB,
        retries=RETRIES,
        start_frac=START_FRAC,
        c2_ic_v=C2_IC_V,
    )

    if CIRCUIT_NAME:
        circuit.load_circuit(CIRCUIT_NAME)

    circuit.set_values(OVERRIDES)

    if not any(Path(CIRCUITS_DIR).glob("*.json")):
        circuit.save_circuit("default")
    if SAVE_AS:
        circuit.save_circuit(SAVE_AS)

    print(
        f"Circuit-ID: {circuit.circuit_id()}  (resultaten in {os.path.abspath(RESULTS_ROOT)}"
        f"{os.sep}{circuit.circuit_id()} | circuits in {os.path.abspath(CIRCUITS_DIR)})"
    )

    kw = {
        "tmax_s": TMAX,
        "save_step_s": SAVE_STEP,
        "use_initial_condition": USE_UIC,
        "analysis_start_s": ANALYSIS_START_S,
        "e24_threshold": E24_THRESHOLD,
        "start_frac": START_FRAC,
        "c2_ic_v": C2_IC_V,
    }
    if TIME_SCALE is not None:
        kw["time_scale"] = TIME_SCALE

    try:
        circuit.run_n(N_RUNS, C2_MIN, C2_MAX, c2_values=C2_LIST, **kw)
    except KeyboardInterrupt:
        print("\nGestopt. Voltooide runs zijn bewaard; start opnieuw om verder te gaan.")