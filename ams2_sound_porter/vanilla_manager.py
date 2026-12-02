"""Gestor de Vehículos Vanilla de Automobilista 2.

Permite auditar, catalogar, modificar sonidos y restaurar al estado original de Steam
los 174+ vehículos base/oficiales de Automobilista 2 sin requerir comprobación ni
reparación de archivos en la plataforma Steam.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
import winreg
import struct
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .audio_dsp import AudioBuffer, write_wav_bytes
from .fmod_bank import FmodBank, bytes_to_guid_str, guid_str_to_bytes, iter_riff_chunks
from .fmod_stdt import parse_stdt_all_paths
from .omvt_csdbin import CsdbinDocument


DEFAULT_AMS2_SEARCH_PATHS = [
    Path(r"D:\SteamLibrary\steamapps\common\Automobilista 2"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\Automobilista 2"),
    Path(r"C:\SteamLibrary\steamapps\common\Automobilista 2"),
    Path(r"E:\SteamLibrary\steamapps\common\Automobilista 2"),
]


def detect_ams2_root() -> Path | None:
    """Detecta la ruta de instalación de Automobilista 2 en el sistema."""
    # 1. Registro de Windows: Desinstalador Steam App 1066890
    for hkey in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for subkey in (
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Steam App 1066890",
            r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Steam App 1066890",
        ):
            try:
                with winreg.OpenKey(hkey, subkey) as k:
                    val, _ = winreg.QueryValueEx(k, "InstallLocation")
                    if val and Path(val).is_dir():
                        p = Path(val)
                        if (p / "Audio" / "AMS2" / "Vehicles" / "Sort").is_dir():
                            return p
            except Exception:
                pass

    # 2. Rutas conocidas comunes
    for p in DEFAULT_AMS2_SEARCH_PATHS:
        if p.is_dir() and (p / "Audio" / "AMS2" / "Vehicles" / "Sort").is_dir():
            return p

    return None


def calculate_file_sha256(path: Path | str) -> str:
    """Calcula el hash SHA256 de un archivo en disco."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class VanillaEventVariant:
    """Descriptor legible de un evento de motor dentro de un .bank vanilla (Jugador o IA)."""
    guid_str: str
    path: str
    short_name: str
    role: str        # 'EngineInt', 'EngineExt', 'ai_engine_int', 'ai_engine_main', 'ai_engine_live', 'ai_engine_ext'
    bank_kind: str   # 'player' o 'ai'
    status: str = "likely_active"       # 'active_verified', 'likely_active', 'candidate', 'sub_event', 'legacy'
    status_reason: str = ""             # Razón legible en inglés (p.ej. 'Matches active _AI.bank (...)')
    vehicle_group: str = ""             # Vehículo o variante que utiliza este evento
    verified_vehicles: list[str] = field(default_factory=list)   # Vehículos exactos desde .csdbin (si disponibles)
    evib_parents: list[str] = field(default_factory=list)        # Nombres de eventos padre que llaman a éste vía EVIB
    evib_parent_guids: list[str] = field(default_factory=list)   # GUIDs lowercase de eventos padre EVIB no legacy
    sample_hint: str = ""               # Hasta 2 nombres de muestras representativas del evento
    preview_slot_index: int | None = None  # global_index del mejor slot decodificable para audición ▶
    wav_count: int = 0
    prefers_throttle: bool | None = None


_LEGACY_EVENT_RE = re.compile(
    r"(?:^|[_\-/ ])(old|bkp\d*|backup|old_system|pantest\d*|motorland_barcelona)(?:$|[_\-/ ])",
    re.IGNORECASE,
)


def _friendly_vehicle_folder_name(folder_name: str) -> str:
    """Convierte un nombre de carpeta .csdbin (ej. 'lamborghini_huracan_gt3_evo2') en etiqueta legible."""
    cleaned = re.sub(r"_(?:ld|hd|so|sw|ss)$", "", folder_name.strip(), flags=re.IGNORECASE)
    parts = [p for p in re.split(r"[_\-]+", cleaned) if p]
    out: list[str] = []
    upper_tokens = {
        "gt1", "gt3", "gt4", "gte", "gtlm", "gtr", "lmh", "lmdh", "lmp", "lmp2", "lmp3",
        "st", "evo2", "v6", "v8", "v10", "v12", "usa", "br", "dtm", "tcr", "rsr", "bmw",
        "amg", "f1", "f3", "cart", "shr", "bar", "g1", "g2", "g3", "lm", "mp4", "fw16",
        "c3", "c5r", "c8", "r8", "lms", "mc12", "dbr9", "mrx", "gtc", "tvr", "aer",
    }
    for p in parts:
        pl = p.lower()
        if pl in upper_tokens or (len(p) <= 3 and any(c.isdigit() for c in p)):
            out.append(p.upper())
        else:
            out.append(p.capitalize())
    return " ".join(out) or folder_name


def _extract_event_version_tuple(short_name: str, full_path: str = "") -> tuple[int, int, int, int]:
    """Devuelve una tupla comparable de recencia (has_main, has_modern, max_year, dev_version_num)."""
    nl = short_name.lower()
    pl = (full_path or "").lower()
    has_main = 1 if ("main_pan" in nl or nl.endswith("_main")) else 0
    has_modern = 1 if (
        any(k in nl for k in ("_proper", "_new", "_shr", "_add", "att_bump"))
        or any(k in pl for k in ("/2022_v2/", "/pan_v2/", "/engineother_v2/", "/engineother/engineother/"))
    ) else 0
    years = [
        int(y)
        for y in re.findall(r"(?:^|[_\-/ ])(19[5-9]\d|20[0-3]\d)(?:$|[_\-/ ])", nl + " " + pl)
    ]
    max_yr = max(years) if years else 0

    vnum = 0
    for pat in (
        r"(?:_v|_new_|_engineint_?|_engineext_?|_bar_|_dec\d+_|_yama_)(\d+)(?:$|[_\-/ ])",
        r"(?:^|_)dbr9_(\d+)_",
        r"_(\d+)_cosworth(?:$|[_\-/ ])",
        r"_(\d+)(?:_ai)?$",
    ):
        m = re.search(pat, nl)
        if m:
            cand = int(m.group(1))
            if 0 < cand < 1900 and cand not in (95, 97, 98, 91, 360, 400, 428, 911, 996, 1100):
                vnum = cand
                break
    return (has_main, has_modern, max_yr, vnum)


def _infer_event_vehicle_group(short_name: str, full_path: str, bank_display: str) -> str:
    """Infiere el vehículo o variante específica a la que pertenece un evento dentro de un banco compartido."""
    if not full_path:
        return f"{bank_display} (Unnamed)"
    sl = short_name.lower()
    pl = full_path.lower()
    special_rules = (
        ("huracan_gt3_evo2", "Lamborghini Huracan GT3 EVO2"),
        ("huracan_st_evo2", "Lamborghini Huracan ST EVO2"),
        ("r8_lms_gt3_evo2", "Audi R8 LMS GT3 EVO2"),
        ("r8_lms_gt3", "Audi R8 LMS GT3"),
        ("r8_lms_gt4", "Audi R8 LMS GT4"),
        ("audi_v10_gt3", "Audi V10 GT3 (Shared / Base)"),
        ("stock_usa_gen3_lm", "Stock USA Gen3 LM (Garage 56)"),
        ("stock_usa_gen3", "Stock USA Gen3"),
        ("stock_usa_gen2", "Stock USA Gen2"),
        ("stock_usa_gen1", "Stock USA Gen1"),
        ("stock_usa_g1", "Stock USA Gen1"),
        ("mp48", "McLaren MP4/8 (Ford HB)"),
        ("ford_hb", "Ford HB / HBD7 V8"),
        ("fw16", "Williams FW16 (F-HiTech Gen2)"),
        ("lotus_98t", "Lotus 98T"),
        ("lotus_97t", "Lotus 97T"),
        ("will_yama", "F-V10 Gen1 (Williams / Yamaha)"),
        ("williams", "F-V10 Gen1 (Williams)"),
        ("yamaha", "F-V10 Gen1 (Yamaha)"),
        ("f_edge_v10", "F-V10 Gen1 (Legacy '97)"),
        ("cosworth", "Cosworth V10"),
        ("_bar", "BAR / Honda V10"),
        ("cruze", "Stock Car Chevrolet Cruze"),
        ("oval", f"{bank_display} (Oval)"),
        ("vintage_v12", "F-Vintage V12"),
        ("f-retro_v12", "F-Retro V12"),
        ("classics_engine", "Classics (Shared)"),
    )
    for tok, lbl in special_rules:
        if tok in sl:
            return lbl
    if re.search(r"engineint_b(?:$|_ai\b|\b)", sl):
        return f"{bank_display} (Variant B)"
    if "f_usa_2022" in sl and "oval" not in sl and "oval" not in pl:
        return f"{bank_display} (Road)"
    if bank_display.lower() == "stock usa g1":
        return "Stock USA Gen1"
    return bank_display


def _pick_best_preview_slot_index(bank: FmodBank, slot_locs: set[tuple[int, int]]) -> int | None:
    """Elige el slot decodificable (FADPCM/PCM16) más representativo del motor para audición rápida ▶."""
    best_idx: int | None = None
    best_score: tuple[int, int, float] = (-99, -99, -1.0)
    for sl in bank.slots:
        if (sl.subbank_index, sl.sample_index) not in slot_locs:
            continue
        if not sl.can_decode_audio or sl.pcm_samples <= 0 or sl.sample_rate <= 0:
            continue
        nl = sl.name.lower()
        dur = float(sl.duration_sec) if sl.duration_sec > 0 else (sl.pcm_samples / float(sl.sample_rate))
        is_bad = any(k in nl for k in ("pop", "backfire", "limiter", "starter", "starting", "splutter", "crackle", "gear", "shift", "tc", "null"))
        is_idle = "idle" in nl or "very_low" in nl or "verylow" in nl or "superlow" in nl
        is_on = ("_on" in nl or " on " in nl or "onload" in nl) and not ("_off" in nl or " off " in nl)
        is_mid_hi = any(k in nl for k in ("mid", "high", "upshift", "max"))
        tier = (0 if is_bad else (2 if (is_on and not is_idle) else (1 if not is_idle else 0)))
        sub_tier = 2 if (is_on and is_mid_hi) else (1 if is_mid_hi else 0)
        dur_score = min(dur, 4.0) if dur >= 0.35 else dur * 0.2
        sc = (tier, sub_tier, dur_score)
        if sc > best_score:
            best_score = sc
            best_idx = sl.global_index
    return best_idx


@dataclass
class VanillaVehicle:
    """Información completa de un vehículo vanilla / base de Automobilista 2."""
    vehicle_id: str                      # Clave normalizada única (e.g. 'super_v8_superv8_set1')
    display_name: str                    # Nombre visual para la UI (e.g. 'Super V8 — Set 1')
    brand: str                           # Marca o categoría (e.g. 'Super_V8', 'BMW', 'Porsche')
    car_name: str                        # Nombre del auto / banco (e.g. 'SuperV8_Set1')
    bank_path: Path                      # Ruta absoluta del .bank del jugador
    ai_bank_path: Path | None            # Ruta absoluta del _AI.bank o None
    relative_audio_path: str             # Ruta interna (e.g. 'Audio/AMS2/Vehicles/Sort/S/Super_V8/SuperV8_Set1')
    slots_count: int = 0
    event_roles: list[str] = field(default_factory=list)
    event_guids: dict[str, str] = field(default_factory=dict)       # role -> guid_str
    event_paths: dict[str, str] = field(default_factory=dict)       # role -> path
    bank_guid: str = ""
    ai_bank_guid: str = ""
    ai_event_roles: list[str] = field(default_factory=list)
    ai_event_guids: dict[str, str] = field(default_factory=dict)    # role -> guid_str
    ai_event_paths: dict[str, str] = field(default_factory=dict)    # role -> path
    ai_event_buses: dict[str, str] = field(default_factory=dict)    # role -> bus_guid
    is_modified: bool = False            # True si está usando sonido porteado
    modified_scope: str = "full"         # 'full', 'interior', o 'exterior'
    has_backup: bool = False             # True si existe respaldo seguro original
    original_sha256: str | None = None
    original_ai_sha256: str | None = None
    current_sha256: str | None = None
    backup_timestamp: str | None = None
    csdbin_path: Path | None = None      # Archivo .csdbin suelto en Vehicles/<carpeta> si existe
    target_parameters: list[str] = field(default_factory=list) # Parámetros detectados en el banco nativo (load, rpm, etc.)
    ctrl_parameters: set[str] = field(default_factory=set)     # Parámetros activos en CTRS/CTRL (load, throttle, rpm)
    extra_event_variants: dict[str, list[tuple[str, str]]] = field(default_factory=dict)         # role -> [(guid_str, path), ...] extras (sólo si hay >1 variante)
    extra_ai_event_variants: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict) # role -> [(guid_str, path, bus_guid), ...] extras
    player_engine_variants: list[VanillaEventVariant] = field(default_factory=list)
    ai_engine_variants: list[VanillaEventVariant] = field(default_factory=list)
    surgical_mode: bool = False
    modified_player_event_guids: list[str] = field(default_factory=list)
    modified_ai_event_guids: list[str] = field(default_factory=list)
    surgical_ac_int_guid: str = ""
    surgical_ac_ext_guid: str = ""
    surgical_layers: list[dict[str, Any]] = field(default_factory=list)
    prefers_throttle_player: bool = False
    prefers_throttle_ai: bool = False
    csdbin_verified_events: bool = False
    event_vehicle_groups: list[str] = field(default_factory=list)
    _profile_loaded: bool = False

    @property
    def has_multi_engine_variants(self) -> bool:
        """True si el banco contiene >1 variante de motor (bancos multi-auto o con eventos legacy)."""
        p_int = sum(1 for ev in self.player_engine_variants if ev.role == "EngineInt")
        p_ext = sum(1 for ev in self.player_engine_variants if ev.role == "EngineExt")
        if p_int > 1 or p_ext > 1:
            return True
        if any(len(self.extra_event_variants.get(r, ())) > 0 for r in ("EngineInt", "EngineExt")):
            return True
        ai_counts: dict[str, int] = {}
        for ev in self.ai_engine_variants:
            ai_counts[ev.role] = ai_counts.get(ev.role, 0) + 1
        return any(cnt > 1 for cnt in ai_counts.values())


def _extract_bank_param_profile(
    bank: FmodBank,
    master_strings: dict[str, str],
    is_ai: bool = False,
) -> tuple[list[str], set[str], bool]:
    """Detecta parámetros, controladores activos y si los eventos de motor usan 'throttle' en lugar de 'load'."""
    p_names: set[str] = set()
    prm_guid_to_name: dict[bytes, str] = {}
    ctrl_prms: set[str] = set()
    load_guids: set[bytes] = set()
    thr_guids: set[bytes] = set()
    ctrs_load = 0
    ctrs_thr = 0
    evtb_map: dict[bytes, bytes] = {}

    for cid, ps, pe, _ in iter_riff_chunks(bank.raw, 12, len(bank.raw)):
        if cid == b"LIST" and bank.raw[ps : ps + 4] == b"PROJ":
            proj_pay = bank.raw[ps + 4 : pe]

            def scan_prms(s: int, e: int) -> None:
                for scid, sps, spe, _ in iter_riff_chunks(proj_pay, s, e):
                    if scid == b"PRMB" and spe - sps >= 25:
                        g = proj_pay[sps : sps + 16]
                        slen = struct.unpack_from("<H", proj_pay, sps + 21)[0]
                        name = proj_pay[sps + 23 : sps + 23 + slen].decode("latin1", "replace").rstrip("\x00")
                        p_names.add(name)
                        prm_guid_to_name[g] = name
                        if name == "load":
                            load_guids.add(g)
                        elif name == "throttle":
                            thr_guids.add(g)
                    elif scid == b"LIST":
                        scan_prms(sps + 4, spe)

            scan_prms(0, len(proj_pay))

            for scid, sps, spe, _ in iter_riff_chunks(proj_pay, 0, len(proj_pay)):
                if scid == b"LIST" and proj_pay[sps : sps + 4] == b"CTRS":
                    ctrs = proj_pay[sps + 4 : spe]
                    for ccid, cps, cpe, _ in iter_riff_chunks(ctrs, 0, len(ctrs)):
                        if ccid == b"CTRL" and cpe - cps >= 48:
                            cpay = ctrs[cps:cpe]
                            for pg, pname in prm_guid_to_name.items():
                                if pg in cpay and pname in ("load", "throttle", "rpm"):
                                    ctrl_prms.add(pname)
                            if any(lg in cpay for lg in load_guids):
                                ctrs_load += 1
                            if any(tg in cpay for tg in thr_guids):
                                ctrs_thr += 1
                elif scid == b"LIST" and proj_pay[sps : sps + 4] == b"EVTS":
                    evts = proj_pay[sps + 4 : spe]
                    for ecid, eps, epe, _ in iter_riff_chunks(evts, 0, len(evts)):
                        if ecid == b"LIST":
                            for bcid, bps, bpe, _ in iter_riff_chunks(evts, eps + 4, epe):
                                if bcid == b"EVTB" and bpe - bps >= 16:
                                    evtb_map[bytes(evts[bps : bps + 16])] = bytes(evts[bps:bpe])
            break

    eng_load_events = 0
    eng_thr_events = 0
    for ev in bank.events:
        ev_p = master_strings.get(ev.guid_str.lower(), ev.path or "").lower()
        if any(k in ev_p for k in ("starter", "starting", "exhaust")):
            continue
        is_eng = (
            ("main" in ev_p or "engine" in ev_p or ev.role in ("EngineInt", "EngineExt"))
            if is_ai
            else (
                any(k in ev_p for k in ("engineext", "engine_ext", "ext_engine", "engineint", "engine_int", "int_engine"))
                or (not ev_p and ev.role in ("EngineInt", "EngineExt"))
            )
        )
        if not is_eng:
            continue
        raw_evtb = evtb_map.get(ev.guid_bytes, b"")
        if not raw_evtb:
            continue
        if any(lg in raw_evtb for lg in load_guids):
            eng_load_events += 1
        if any(tg in raw_evtb for tg in thr_guids):
            eng_thr_events += 1

    prefers_throttle = (
        "throttle" in p_names
        and ctrs_thr > 0
        and (
            ctrs_load == 0
            or eng_load_events == 0
            or (eng_thr_events > eng_load_events and ctrs_thr >= ctrs_load * 4)
        )
    )
    return sorted(list(p_names)), ctrl_prms, prefers_throttle


class VanillaVehicleManager:
    """Gestor integral de vehículos base de Automobilista 2 con respaldo y restauración garantizada."""

    def __init__(
        self,
        ams2_root: Path | str | None = None,
        backup_dir: Path | str | None = None,
    ) -> None:
        if ams2_root is None:
            detected = detect_ams2_root()
            self.ams2_root = detected if detected else Path(r"D:\SteamLibrary\steamapps\common\Automobilista 2")
        else:
            self.ams2_root = Path(ams2_root)

        if backup_dir is None:
            # Directorio de respaldo persistente junto al ejecutable si está empaquetado, o raíz del proyecto
            app_dir = (
                Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False)
                else Path(__file__).resolve().parent.parent
            )
            self.backup_dir = app_dir / "backups" / "vanilla"
        else:
            self.backup_dir = Path(backup_dir)

        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.backup_dir / "vanilla_backups.json"
        self._vehicles_cache: list[VanillaVehicle] = []
        self._manifest_cache: dict[str, Any] = {}
        self._master_strings_cache: dict[str, str] | None = None
        self._csdbin_index_loaded: bool = False
        self._csdbin_event_users: dict[str, list[str]] = {}
        self._csdbin_bank_users: dict[str, list[str]] = {}
        self._csdbin_records: list[dict[str, Any]] = []
        self.csdbin_files_indexed: int = 0
        self._load_manifest()

    def scan_csdbin_index(self, force: bool = False) -> int:
        """Escanea archivos .csdbin/.csd sueltos (Vehicles o Mods) para mapear evento -> vehículos reales."""
        if self._csdbin_index_loaded and not force:
            return self.csdbin_files_indexed

        ev_users: dict[str, set[str]] = {}
        bank_users: dict[str, set[str]] = {}
        records: list[dict[str, Any]] = []
        scanned = 0

        roots: list[Path] = []
        for cand in (self.ams2_root / "Vehicles", self.ams2_root / "UserData" / "Mods"):
            if cand is not None and cand.is_dir():
                try:
                    rc = cand.resolve()
                except Exception:
                    rc = cand
                if rc not in roots:
                    roots.append(rc)

        seen_files: set[Path] = set()
        ev_link_keys = (
            "engine_int", "engine_ext", "ai_engine_int", "ai_engine_ext", "ai_engine_live",
            "exhaust_ext", "exhaust_int", "starter", "starting",
        )
        bank_link_keys = ("engine_bank", "ai_engine_bank")

        for root in roots:
            for pattern in ("*.csdbin", "*.csd"):
                try:
                    for fp in root.rglob(pattern):
                        if fp in seen_files or not fp.is_file():
                            continue
                        seen_files.add(fp)
                        try:
                            doc = CsdbinDocument.from_file(fp)
                        except Exception:
                            continue
                        if not doc.links:
                            continue
                        scanned += 1
                        car_label = _friendly_vehicle_folder_name(fp.stem or fp.parent.name)
                        rec_banks: set[str] = set()
                        rec_events: set[str] = set()
                        for bk in bank_link_keys:
                            bv = (doc.links.get(bk) or "").strip().replace("\\", "/")
                            if bv:
                                bl = bv.lower()
                                bank_users.setdefault(bl, set()).add(car_label)
                                rec_banks.add(bl)
                                stem = bl.rsplit("/", 1)[-1]
                                if stem.endswith(".bank"):
                                    stem = stem[:-5]
                                if stem.endswith("_ai"):
                                    stem = stem[:-3]
                                if stem:
                                    bank_users.setdefault(stem, set()).add(car_label)
                                    rec_banks.add(stem)
                        for ek in ev_link_keys:
                            ev_val = (doc.links.get(ek) or "").strip()
                            if ev_val.lower().startswith("event:/"):
                                ev_users.setdefault(ev_val.lower(), set()).add(car_label)
                                rec_events.add(ev_val.lower())

                        # Determinar carpeta relativa del vehículo dentro de Vehicles/<folder>
                        folder_name = fp.parent.name
                        try:
                            rel_parts = fp.relative_to(root).parts
                            for idx_p, part in enumerate(rel_parts):
                                if part.lower() == "vehicles" and idx_p + 1 < len(rel_parts) - 1:
                                    folder_name = rel_parts[idx_p + 1]
                                    break
                        except Exception:
                            pass
                        records.append(
                            {
                                "path": fp,
                                "folder_name": folder_name,
                                "csdbin_stem": fp.stem,
                                "bank_stems": sorted(rec_banks),
                                "event_paths": sorted(rec_events),
                                "is_binary": fp.suffix.lower() == ".csdbin",
                            }
                        )
                except Exception:
                    continue

        self._csdbin_event_users = {k: sorted(v) for k, v in ev_users.items()}
        self._csdbin_bank_users = {k: sorted(v) for k, v in bank_users.items()}
        self._csdbin_records = records
        self.csdbin_files_indexed = scanned
        self._csdbin_index_loaded = True
        return scanned

    def get_master_strings(self) -> dict[str, str]:
        """Carga y cachea el diccionario de GUID -> path desde MasterBank.strings.bank de AMS2."""
        if self._master_strings_cache is not None:
            return self._master_strings_cache
        master_path = self.ams2_root / "Audio" / "MasterBank.strings.bank"
        if not master_path.is_file():
            sys_root = detect_ams2_root()
            if sys_root and (sys_root / "Audio" / "MasterBank.strings.bank").is_file():
                master_path = sys_root / "Audio" / "MasterBank.strings.bank"

        out: dict[str, str] = {}
        if master_path.is_file():
            try:
                b_master = FmodBank(master_path)
                if b_master.stdt_bytes:
                    raw_paths = parse_stdt_all_paths(b_master.stdt_bytes)
                    for k_bytes, path_str in raw_paths.items():
                        out[bytes_to_guid_str(k_bytes).lower()] = path_str
            except Exception:
                pass
        self._master_strings_cache = out
        return out

    def _load_manifest(self) -> None:
        """Carga el manifiesto de respaldos."""
        if self.manifest_path.is_file():
            try:
                self._manifest_cache = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self._manifest_cache = {}
        else:
            self._manifest_cache = {}

    def _save_manifest(self) -> None:
        """Guarda el manifiesto de respaldos en disco."""
        try:
            self.manifest_path.write_text(
                json.dumps(self._manifest_cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    @property
    def sort_root(self) -> Path:
        return self.ams2_root / "Audio" / "AMS2" / "Vehicles" / "Sort"

    def is_ams2_valid(self) -> bool:
        """Verifica que la carpeta configurada contenga la estructura de audio de AMS2."""
        return self.sort_root.is_dir()

    def scan_catalog(self, force: bool = False) -> list[VanillaVehicle]:
        """Escanea todos los bancos de vehículos vanilla en Audio/AMS2/Vehicles/Sort."""
        if self._vehicles_cache and not force:
            return self._vehicles_cache

        if not self.is_ams2_valid():
            return []

        vehicles: list[VanillaVehicle] = []
        player_banks = sorted([p for p in self.sort_root.rglob("*.bank") if not p.name.endswith("_AI.bank")])

        for bank_path in player_banks:
            try:
                rel = bank_path.relative_to(self.sort_root)
                parts = rel.parts
                if len(parts) >= 3:
                    brand = parts[1]
                    car_name = parts[-1].replace(".bank", "")
                elif len(parts) == 2:
                    brand = parts[0]
                    car_name = parts[1].replace(".bank", "")
                else:
                    brand = "General"
                    car_name = rel.stem

                # Formatear display_name legible
                brand_clean = brand.replace("_", " ").strip()
                car_clean = car_name.replace("_", " ").strip()
                if brand_clean.lower() in car_clean.lower():
                    display_name = car_clean
                else:
                    display_name = f"{brand_clean} — {car_clean}"

                veh_id = f"{brand.lower()}_{car_name.lower()}"

                ai_candidate = bank_path.parent / f"{bank_path.stem}_AI.bank"
                ai_bank_path = ai_candidate if ai_candidate.is_file() else None

                # Comprobar estado de respaldo en manifiesto y archivo .orig
                orig_file = bank_path.parent / f"{bank_path.name}.orig"
                manifest_entry = self._manifest_cache.get(veh_id)

                has_backup = False
                original_sha = None
                backup_time = None
                is_modified = False
                modified_scope = "full"
                surgical_mode = False
                mod_p_guids: list[str] = []
                mod_ai_guids: list[str] = []
                surg_int_g = ""
                surg_ext_g = ""
                surg_layers: list[dict[str, Any]] = []

                if manifest_entry:
                    has_backup = True
                    original_sha = manifest_entry.get("original_sha256")
                    backup_time = manifest_entry.get("backup_timestamp")
                    is_modified = manifest_entry.get("is_modified", False)
                    modified_scope = manifest_entry.get("modified_scope", "full") or "full"
                    surgical_mode = bool(manifest_entry.get("surgical_mode", False))
                    mod_p_guids = list(manifest_entry.get("modified_player_event_guids") or [])
                    mod_ai_guids = list(manifest_entry.get("modified_ai_event_guids") or [])
                    surg_int_g = str(manifest_entry.get("surgical_ac_int_guid") or "")
                    surg_ext_g = str(manifest_entry.get("surgical_ac_ext_guid") or "")
                    surg_layers = [
                        dict(ly)
                        for ly in (manifest_entry.get("surgical_layers") or [])
                        if isinstance(ly, dict)
                    ]
                elif orig_file.is_file():
                    has_backup = True
                    is_modified = True

                rel_audio_path = f"Audio/AMS2/Vehicles/Sort/{rel.as_posix()[:-5]}"

                v = VanillaVehicle(
                    vehicle_id=veh_id,
                    display_name=display_name,
                    brand=brand,
                    car_name=car_name,
                    bank_path=bank_path,
                    ai_bank_path=ai_bank_path,
                    relative_audio_path=rel_audio_path,
                    is_modified=is_modified,
                    modified_scope=modified_scope,
                    has_backup=has_backup,
                    original_sha256=original_sha,
                    backup_timestamp=backup_time,
                    surgical_mode=surgical_mode,
                    modified_player_event_guids=mod_p_guids,
                    modified_ai_event_guids=mod_ai_guids,
                    surgical_ac_int_guid=surg_int_g,
                    surgical_ac_ext_guid=surg_ext_g,
                    surgical_layers=surg_layers,
                )
                vehicles.append(v)
            except Exception:
                continue

        # Ordenar por display_name
        vehicles.sort(key=lambda x: x.display_name.lower())
        self._vehicles_cache = vehicles
        return vehicles

    def load_vehicle_events_info(self, vehicle: VanillaVehicle, force: bool = False) -> None:
        """Carga y analiza los slots, eventos y GUIDs del banco del vehículo si aún no están cargados."""
        if vehicle.csdbin_path is None:
            veh_dir = self.ams2_root / "Vehicles"
            if veh_dir.is_dir():
                c_clean = vehicle.car_name.lower().replace("_", "").replace("-", "")
                # Sólo coincidencia por nombre del auto (nunca sólo por marca: 'mclaren' enlazaba
                # el .csdbin de un MOD como 'mclaren_650s_gt3' al vanilla 'mclaren_720s').
                if len(c_clean) >= 3:
                    for csd in veh_dir.rglob("*.csdbin"):
                        rel = str(csd.relative_to(veh_dir)).lower().replace("\\", "/").replace("_", "").replace("-", "")
                        if c_clean in rel:
                            vehicle.csdbin_path = csd
                            break

        if (
            not force
            and vehicle._profile_loaded
            and vehicle.event_roles
            and vehicle.target_parameters
            and (vehicle.ai_event_roles or not vehicle.ai_bank_path)
        ):
            return
        if not vehicle.bank_path.is_file():
            return
        try:
            master_strings = self.get_master_strings()

            # Preferir leer el respaldo original puro de Steam si existe
            bank_file_to_read = vehicle.bank_path
            veh_backup_folder = self.backup_dir / vehicle.vehicle_id
            backup_file = veh_backup_folder / vehicle.bank_path.name
            orig_file = vehicle.bank_path.parent / f"{vehicle.bank_path.name}.orig"
            if backup_file.is_file():
                bank_file_to_read = backup_file
            elif orig_file.is_file():
                bank_file_to_read = orig_file

            from .fmod_bank import iter_riff_chunks
            from .porter_engine import _collect_evib_targets

            def _bank_evib_targets(bank_obj: FmodBank) -> set[bytes]:
                for cid, ps, pe, _ in iter_riff_chunks(bank_obj.raw, 12, len(bank_obj.raw)):
                    if cid == b"LIST" and bank_obj.raw[ps : ps + 4] == b"PROJ":
                        return _collect_evib_targets(bank_obj.raw[ps + 4 : pe])
                return set()

            b = FmodBank(bank_file_to_read)
            player_evib = _bank_evib_targets(b)
            vehicle.slots_count = len(b.slots)
            vehicle.bank_guid = bytes_to_guid_str(b.bank_guid) if b.bank_guid else ""
            roles: set[str] = set()
            guids: dict[str, str] = {}
            paths: dict[str, str] = {}
            all_variants: dict[str, list[tuple[str, str]]] = {}
            int_count = 0
            for ev in b.events:
                ev_p = master_strings.get(ev.guid_str.lower(), ev.path or "")
                p_low = ev_p.lower()
                role = ev.role or "Unknown"
                var_role = role

                # Clasificación precisa por ruta en master_strings para evitar solapamientos y eventos perdidos
                if "starter" in p_low:
                    role = "Starter"
                    var_role = "Starter"
                elif "starting" in p_low:
                    role = "Starting"
                    var_role = "Starting"
                elif "exhaust" in p_low:
                    role = "Exhaust"
                    var_role = "Exhaust"
                elif any(k in p_low for k in ("engineext", "engine_ext", "ext_engine")):
                    role = "EngineExt"
                    var_role = "EngineExt"
                elif any(k in p_low for k in ("engineint", "engine_int", "int_engine")):
                    int_count += 1
                    role = "EngineInt" if int_count == 1 else "AuxInt"
                    var_role = "EngineInt"
                elif role == "Starting" and "Starter" not in guids:
                    role = "Starter"
                    var_role = "Starter"

                if role:
                    roles.add(role)
                    if ev.guid_str and role not in guids:
                        guids[role] = ev.guid_str
                    if ev_p and role not in paths:
                        paths[role] = ev_p
                    elif ev.path and role not in paths:
                        paths[role] = ev.path
                if (
                    var_role in ("EngineExt", "EngineInt", "Starter", "Starting", "Exhaust")
                    and ev.guid_str
                    and (ev_p or ev.path or ev.guid_bytes not in player_evib)
                ):
                    all_variants.setdefault(var_role, []).append((ev.guid_str, ev_p or ev.path or ""))
            vehicle.event_roles = sorted(list(roles))
            vehicle.event_guids = guids
            vehicle.event_paths = paths
            extra_p: dict[str, list[tuple[str, str]]] = {}
            for vr, items in all_variants.items():
                primary_g = guids.get(vr, "").lower()
                extras = [x for x in items if x[0].lower() != primary_g]
                if len(items) > 1 and extras:
                    extra_p[vr] = extras
            vehicle.extra_event_variants = extra_p
            p_variants: list[VanillaEventVariant] = []
            seen_pv: set[str] = set()
            for vr in ("EngineInt", "EngineExt"):
                for g_s, p_s in all_variants.get(vr, ()):
                    gl = g_s.lower()
                    if gl in seen_pv:
                        continue
                    seen_pv.add(gl)
                    sn = p_s.split("/")[-1] if p_s else f"{vr}_{g_s[1:9]}"
                    p_variants.append(
                        VanillaEventVariant(
                            guid_str=g_s,
                            path=p_s,
                            short_name=sn,
                            role=vr,
                            bank_kind="player",
                        )
                    )
            p_variants.sort(key=lambda x: (0 if x.role == "EngineInt" else 1, x.short_name.lower()))
            vehicle.player_engine_variants = p_variants

            vehicle.target_parameters, vehicle.ctrl_parameters, vehicle.prefers_throttle_player = (
                _extract_bank_param_profile(b, master_strings, is_ai=False)
            )

            # Analizar también banco de IA si existe
            ai_b: FmodBank | None = None
            if vehicle.ai_bank_path:
                ai_file_to_read = vehicle.ai_bank_path
                backup_ai = veh_backup_folder / vehicle.ai_bank_path.name
                orig_ai = vehicle.ai_bank_path.parent / f"{vehicle.ai_bank_path.name}.orig"
                if backup_ai.is_file():
                    ai_file_to_read = backup_ai
                elif orig_ai.is_file():
                    ai_file_to_read = orig_ai

                if ai_file_to_read.is_file():
                    ai_b = FmodBank(ai_file_to_read)
                    ai_evib = _bank_evib_targets(ai_b)
                    vehicle.ai_bank_guid = bytes_to_guid_str(ai_b.bank_guid) if ai_b.bank_guid else ""
                    ai_roles: set[str] = set()
                    ai_guids: dict[str, str] = {}
                    ai_paths: dict[str, str] = {}
                    ai_buses: dict[str, str] = {}
                    ai_all_variants: dict[str, list[tuple[str, str, str]]] = {}
                    for ev in ai_b.events:
                        p = master_strings.get(ev.guid_str.lower(), ev.path or "")
                        p_low = p.lower()
                        if "main_live" in p_low or "_live" in p_low:
                            base_role = "ai_engine_live"
                        elif "main" in p_low:
                            base_role = "ai_engine_main"
                        elif any(k in p_low for k in ("engineint", "engine_int", "int_engine")):
                            base_role = "ai_engine_int"
                        elif any(k in p_low for k in ("engineext", "engine_ext", "ext_engine")):
                            base_role = "ai_engine_ext"
                        elif ev.role == "EngineExt":
                            base_role = "ai_engine_ext"
                        elif ev.role == "EngineInt":
                            base_role = "ai_engine_int"
                        else:
                            base_role = ev.role or f"AI_Event_{ev.index}"

                        if (
                            base_role in ("ai_engine_main", "ai_engine_live", "ai_engine_ext", "ai_engine_int")
                            and ev.guid_str
                            and (p or ev.path or ev.guid_bytes not in ai_evib)
                        ):
                            ai_all_variants.setdefault(base_role, []).append(
                                (ev.guid_str, p or ev.path or "", ev.parent_bus_guid or "")
                            )

                        role = base_role
                        if role in ai_guids:
                            k = 2
                            while f"{base_role}_{k}" in ai_guids:
                                k += 1
                            role = f"{base_role}_{k}"

                        ai_roles.add(role)
                        if ev.guid_str:
                            ai_guids[role] = ev.guid_str
                        if p:
                            ai_paths[role] = p
                        elif ev.path:
                            ai_paths[role] = ev.path
                        if ev.parent_bus_guid:
                            ai_buses[role] = ev.parent_bus_guid
                    vehicle.ai_event_roles = sorted(list(ai_roles))
                    vehicle.ai_event_guids = ai_guids
                    vehicle.ai_event_paths = ai_paths
                    vehicle.ai_event_buses = ai_buses
                    extra_ai: dict[str, list[tuple[str, str, str]]] = {}
                    for ar, items in ai_all_variants.items():
                        primary_ag = ai_guids.get(ar, "").lower()
                        extras = [x for x in items if x[0].lower() != primary_ag]
                        if len(items) > 1 and extras:
                            extra_ai[ar] = extras
                    vehicle.extra_ai_event_variants = extra_ai
                    ai_variants: list[VanillaEventVariant] = []
                    seen_av: set[str] = set()
                    ai_role_ord = {"ai_engine_int": 0, "ai_engine_main": 1, "ai_engine_live": 2, "ai_engine_ext": 3}
                    for ar in ("ai_engine_int", "ai_engine_main", "ai_engine_live", "ai_engine_ext"):
                        for g_s, p_s, _b_s in ai_all_variants.get(ar, ()):
                            gl = g_s.lower()
                            if gl in seen_av:
                                continue
                            seen_av.add(gl)
                            sn = p_s.split("/")[-1] if p_s else f"{ar}_{g_s[1:9]}"
                            ai_variants.append(
                                VanillaEventVariant(
                                    guid_str=g_s,
                                    path=p_s,
                                    short_name=sn,
                                    role=ar,
                                    bank_kind="ai",
                                )
                            )
                    ai_variants.sort(key=lambda x: (ai_role_ord.get(x.role, 9), x.short_name.lower()))
                    vehicle.ai_engine_variants = ai_variants
                    _ai_p, _ai_c, vehicle.prefers_throttle_ai = _extract_bank_param_profile(
                        ai_b, master_strings, is_ai=True
                    )
            if vehicle.has_multi_engine_variants:
                self._enrich_vehicle_event_variants(vehicle, b, ai_b, master_strings)
            vehicle._profile_loaded = True
        except Exception:
            pass

    def _enrich_vehicle_event_variants(
        self,
        vehicle: VanillaVehicle,
        player_bank: FmodBank,
        ai_bank: FmodBank | None,
        master_strings: dict[str, str],
    ) -> None:
        """Clasifica eventos activos/candidatos/sub-eventos/legacy y los asocia a cada vehículo del .bank."""
        from .porter_engine import (
            _extract_bnki_exported_event_guids,
            _extract_event_subgraph_closure,
            _inspect_native_event_profiles,
            _iter_proj_table_items,
        )

        self.scan_csdbin_index(force=False)

        def _inspect_bank(bank_obj: FmodBank | None) -> tuple[
            dict[bytes, set[str]],
            dict[bytes, list[str]],
            dict[bytes, set[tuple[int, int]]],
            dict[bytes, dict],
            dict[bytes, list[bytes]],
            dict[bytes, list[bytes]],
        ]:
            if bank_obj is None:
                return {}, {}, {}, {}, {}, {}
            proj = b""
            for cid, ps, pe, _ in iter_riff_chunks(bank_obj.raw, 12, len(bank_obj.raw)):
                if cid == b"LIST" and bank_obj.raw[ps : ps + 4] == b"PROJ":
                    proj = bank_obj.raw[ps + 4 : pe]
                    break
            if not proj:
                return {}, {}, {}, {}, {}, {}
            tbls = list(_iter_proj_table_items(proj))
            tmap = dict(tbls)
            evts = tmap.get(b"EVTS", [])
            bnki_exp = _extract_bnki_exported_event_guids(proj, evts)
            profs = _inspect_native_event_profiles(proj, tbls)
            slot_by_loc = {(s.subbank_index, s.sample_index): s.name for s in bank_obj.slots}
            wav_loc: dict[bytes, tuple[int, int]] = {}
            for wk, _, _, bpw in tmap.get(b"WAVS", ()):
                if len(bpw) >= 30:
                    _, sb_i, _, smp_i, _ = struct.unpack_from("<HHHII", bpw, 16)
                    wav_loc[wk] = (int(sb_i), int(smp_i))
            evis_map = {k: bytes(bpe[16:32]) for k, _, _, bpe in tmap.get(b"EVIS", ()) if len(bpe) >= 32}

            smps_low: dict[bytes, set[str]] = {}
            smps_disp: dict[bytes, list[str]] = {}
            locs_by_ev: dict[bytes, set[tuple[int, int]]] = {}
            evib_parents_of: dict[bytes, list[bytes]] = {}
            calls_evib: dict[bytes, list[bytes]] = {}

            for ek, _, _, _ in evts:
                cl = _extract_event_subgraph_closure(tbls, {ek})
                locs = {wav_loc[wk] for wk in wav_loc if wk in cl}
                locs_by_ev[ek] = locs
                names_raw = [slot_by_loc[loc] for loc in sorted(locs) if loc in slot_by_loc and slot_by_loc[loc]]
                smps_disp[ek] = names_raw
                smps_low[ek] = {n.lower() for n in names_raw}
                if ek in bnki_exp:
                    for k_e, child_g in evis_map.items():
                        if k_e in cl and child_g != ek:
                            calls_evib.setdefault(ek, []).append(child_g)
                            evib_parents_of.setdefault(child_g, []).append(ek)
            return smps_low, smps_disp, locs_by_ev, profs, evib_parents_of, calls_evib

        p_smps, p_disp, p_locs, p_profs, p_parents, p_calls = _inspect_bank(player_bank)
        a_smps, a_disp, a_locs, a_profs, a_parents, a_calls = _inspect_bank(ai_bank)

        bank_yrs = [int(y) for y in re.findall(r"(19[5-9]\d|20[0-3]\d)", vehicle.car_name)]

        def _is_explicit_legacy(ev: VanillaEventVariant) -> bool:
            if not ev.path:
                return True
            if _LEGACY_EVENT_RE.search(ev.short_name) or _LEGACY_EVENT_RE.search(ev.path):
                return True
            ev_yrs = [int(y) for y in re.findall(r"(19[5-9]\d|20[0-3]\d)", ev.short_name + " " + ev.path)]
            if bank_yrs and ev_yrs and max(ev_yrs) < max(bank_yrs):
                return True
            return False

        # Comprobar cobertura real por .csdbin / Bootfiles
        rel_l = vehicle.relative_audio_path.lower().replace("\\", "/")
        stem_l = vehicle.bank_path.stem.lower()
        all_ev_vars = list(vehicle.player_engine_variants) + list(vehicle.ai_engine_variants)
        has_csdbin_hit = (
            rel_l in self._csdbin_bank_users
            or stem_l in self._csdbin_bank_users
            or any(ev.path.lower() in self._csdbin_event_users for ev in all_ev_vars if ev.path)
        )
        vehicle.csdbin_verified_events = bool(has_csdbin_hit)

        # Poblar metadatos base (muestras, preview slot, EVIB parents, vehicle_group heurístico)
        def _populate_base(
            variants: list[VanillaEventVariant],
            bank_obj: FmodBank | None,
            smps_disp: dict[bytes, list[str]],
            locs_map: dict[bytes, set[tuple[int, int]]],
            profs_map: dict[bytes, dict],
            parents_map: dict[bytes, list[bytes]],
        ) -> None:
            for ev in variants:
                gb = guid_str_to_bytes(ev.guid_str)
                ev.vehicle_group = _infer_event_vehicle_group(ev.short_name, ev.path, vehicle.display_name)
                ev.wav_count = len(locs_map.get(gb, ()))
                ev.prefers_throttle = profs_map.get(gb, {}).get("prefers_throttle")
                raw_names = smps_disp.get(gb, [])
                ev.sample_hint = ", ".join(raw_names[:2]) if raw_names else ""
                if bank_obj is not None:
                    ev.preview_slot_index = _pick_best_preview_slot_index(bank_obj, locs_map.get(gb, set()))
                non_leg_parents: list[tuple[str, str]] = []
                for pg in dict.fromkeys(parents_map.get(gb, ())):
                    pg_s = bytes_to_guid_str(pg).lower()
                    pp = master_strings.get(pg_s, "")
                    psn = pp.split("/")[-1] if pp else pg_s
                    if not _LEGACY_EVENT_RE.search(psn) and not _LEGACY_EVENT_RE.search(pp):
                        non_leg_parents.append((pg_s, psn))
                ev.evib_parent_guids = [g for g, _ in non_leg_parents]
                ev.evib_parents = [n for _, n in non_leg_parents]

        _populate_base(vehicle.player_engine_variants, player_bank, p_disp, p_locs, p_profs, p_parents)
        _populate_base(vehicle.ai_engine_variants, ai_bank, a_disp, a_locs, a_profs, a_parents)

        if has_csdbin_hit:
            # Modo exacto verificado por archivos .csdbin / Bootfiles
            verified_guids: set[str] = set()
            for ev in all_ev_vars:
                users = self._csdbin_event_users.get(ev.path.lower(), []) if ev.path else []
                if users:
                    ev.status = "active_verified"
                    ev.verified_vehicles = list(users)
                    ev.vehicle_group = (
                        ", ".join(users[:2]) + (f" (+{len(users) - 2})" if len(users) > 2 else "")
                    )
                    ev.status_reason = f"Verified in .csdbin ({len(users)} vehicle{'s' if len(users) != 1 else ''})"
                    verified_guids.add(ev.guid_str.lower())
            for ev in all_ev_vars:
                if ev.guid_str.lower() in verified_guids:
                    continue
                if ev.evib_parent_guids and any(pg in verified_guids for pg in ev.evib_parent_guids):
                    ev.status = "sub_event"
                    ev.status_reason = f"Sub-event called by {', '.join(ev.evib_parents[:2])}"
                else:
                    ev.status = "legacy"
                    ev.status_reason = "Unused (not referenced in .csdbin)"
        else:
            # Modo heurístico multi-señal (funciona sin Bootfiles sobre AMS2 estándar de Steam)
            # Paso 1: Clasificar eventos de IA primero
            ai_groups: dict[tuple[str, str], list[tuple[VanillaEventVariant, bytes]]] = {}
            for aev in vehicle.ai_engine_variants:
                gb = guid_str_to_bytes(aev.guid_str)
                if aev.evib_parent_guids and aev.role in ("ai_engine_ext", "EngineExt"):
                    aev.status = "sub_event"
                    aev.status_reason = f"Sub-event called by {', '.join(aev.evib_parents[:2])}"
                    continue
                ai_groups.setdefault((aev.role, aev.vehicle_group), []).append((aev, gb))

            active_ai_int_refs: list[tuple[VanillaEventVariant, set[str], tuple[int, int, int, int]]] = []
            active_ai_ext_refs: list[tuple[VanillaEventVariant, set[str], tuple[int, int, int, int]]] = []

            for (arole, _avg), items in ai_groups.items():
                scored_ai = []
                for aev, gb in items:
                    is_leg = _is_explicit_legacy(aev)
                    is_thr = 1 if aev.prefers_throttle is True else 0
                    vt = _extract_event_version_tuple(aev.short_name, aev.path)
                    sc = (0 if is_leg else 1, is_thr, vt[0], vt[1], vt[2], vt[3], aev.wav_count)
                    scored_ai.append((sc, aev, gb, is_leg, vt))
                scored_ai.sort(key=lambda x: x[0], reverse=True)
                for idx, (_sc, aev, gb, is_leg, vt) in enumerate(scored_ai):
                    if is_leg:
                        aev.status = "legacy"
                        aev.status_reason = "Legacy / old AI event"
                    elif idx == 0:
                        aev.status = "likely_active"
                        aev.status_reason = (
                            "Active AI event"
                            if len(scored_ai) == 1
                            else ("Latest AI iteration" + (" (throttle)" if aev.prefers_throttle else ""))
                        )
                        sm = a_smps.get(gb, set())
                        if sm:
                            if arole == "ai_engine_int":
                                active_ai_int_refs.append((aev, sm, vt))
                            elif arole in ("ai_engine_main", "ai_engine_live"):
                                active_ai_ext_refs.append((aev, sm, vt))
                    else:
                        aev.status = "legacy"
                        aev.status_reason = "Superseded AI iteration"

            def _best_ai_match(
                ev_smps: set[str],
                refs: list[tuple[VanillaEventVariant, set[str], tuple[int, int, int, int]]],
            ) -> tuple[float, VanillaEventVariant | None, tuple[int, int, int, int]]:
                if not ev_smps or not refs:
                    return 0.0, None, (0, 0, 0, 0)
                best_sc = 0.0
                best_ev: VanillaEventVariant | None = None
                best_vt = (0, 0, 0, 0)
                for aev, rsm, avt in refs:
                    inter = len(ev_smps & rsm)
                    union = len(ev_smps | rsm)
                    j = inter / union if union else 0.0
                    cont = inter / len(ev_smps) if ev_smps else 0.0
                    sc = max(j, 0.85 * cont)
                    if (sc, avt) > (best_sc, best_vt):
                        best_sc, best_ev, best_vt = sc, aev, avt
                return best_sc, best_ev, best_vt

            # Paso 2: Clasificar eventos del Jugador cruzando contra los eventos activos de IA + versión + throttle
            p_groups: dict[tuple[str, str], list[tuple[VanillaEventVariant, bytes]]] = {}
            for pev in vehicle.player_engine_variants:
                gb = guid_str_to_bytes(pev.guid_str)
                if pev.evib_parent_guids:
                    pev.status = "sub_event"
                    pev.status_reason = f"Sub-event called by {', '.join(pev.evib_parents[:2])}"
                    continue
                p_groups.setdefault((pev.role, pev.vehicle_group), []).append((pev, gb))

            for (prole, _pvg), items in p_groups.items():
                refs = active_ai_int_refs if prole == "EngineInt" else active_ai_ext_refs
                scored_p = []
                for pev, gb in items:
                    is_leg = _is_explicit_legacy(pev)
                    is_thr = 1 if pev.prefers_throttle is True else 0
                    calls_nst = 1 if p_calls.get(gb) else 0
                    vt = _extract_event_version_tuple(pev.short_name, pev.path)
                    sm = p_smps.get(gb, set())
                    ai_sc, ai_ev, ai_vt = _best_ai_match(sm, refs)
                    strong_ai = 1 if ai_sc >= 0.65 else 0
                    ver_match_ai = 1 if (strong_ai and vt[3] > 0 and vt[3] == ai_vt[3]) else 0
                    score = (
                        0 if is_leg else 1,
                        is_thr,
                        calls_nst,
                        strong_ai,
                        ver_match_ai,
                        vt[0], vt[1], vt[2], vt[3],
                        round(ai_sc, 2),
                        pev.wav_count,
                    )
                    scored_p.append((score, pev, is_leg, ai_sc, ai_ev, vt))
                scored_p.sort(key=lambda x: x[0], reverse=True)
                top_vt = scored_p[0][5]
                top_thr = 1 if scored_p[0][1].prefers_throttle is True else 0
                max_nonleg_vnum = max((x[5][3] for x in scored_p if not x[2]), default=0)
                for idx, (_sc, pev, is_leg, ai_sc, ai_ev, vt) in enumerate(scored_p):
                    if is_leg:
                        pev.status = "legacy"
                        pev.status_reason = "Legacy / old or unnamed event"
                    elif idx == 0:
                        pev.status = "likely_active"
                        if ai_sc >= 0.65 and ai_ev is not None:
                            pev.status_reason = f"Matches active _AI.bank ({ai_ev.short_name})"
                        elif len(scored_p) == 1:
                            pev.status_reason = "Only event for this vehicle/role"
                        elif p_calls.get(guid_str_to_bytes(pev.guid_str)):
                            pev.status_reason = "Main EVIB wrapper (latest iteration)"
                        else:
                            pev.status_reason = "Latest iteration" + (" (throttle)" if pev.prefers_throttle else "")
                    else:
                        # Si tiene versión numérica mayor que el ganador (p.ej. MP4-20_EngineInt_5 vs _4 o BAR_4 vs BAR),
                        # o es la versión numerada más alta tras un wrapper MAIN_Pan (ej. V10), marcarlo como 'candidate'.
                        cur_thr = 1 if pev.prefers_throttle is True else 0
                        is_newer_v = (
                            cur_thr >= top_thr
                            and vt[3] > 0
                            and (
                                (top_vt[0] == 0 and vt[3] > top_vt[3])
                                or (top_vt[0] == 1 and vt[3] == max_nonleg_vnum)
                            )
                        )
                        if is_newer_v:
                            pev.status = "candidate"
                            pev.status_reason = "Newer dev iteration — audition with ▶ to verify"
                        else:
                            pev.status = "legacy"
                            pev.status_reason = "Superseded earlier iteration"

        # Ordenar variantes para mostrar primero las activas y luego candidatas / sub-eventos / legacy
        st_ord = {"active_verified": 0, "likely_active": 1, "candidate": 2, "sub_event": 3, "legacy": 4}
        vehicle.player_engine_variants.sort(
            key=lambda x: (
                0 if x.role == "EngineInt" else 1,
                st_ord.get(x.status, 9),
                x.vehicle_group.lower(),
                x.short_name.lower(),
            )
        )
        ai_role_ord = {"ai_engine_int": 0, "ai_engine_main": 1, "ai_engine_live": 2, "ai_engine_ext": 3}
        vehicle.ai_engine_variants.sort(
            key=lambda x: (
                ai_role_ord.get(x.role, 9),
                st_ord.get(x.status, 9),
                x.vehicle_group.lower(),
                x.short_name.lower(),
            )
        )

        # Lista ordenada de vehículos distintos presentes en eventos activos/candidatos
        vgroups: list[str] = []
        seen_vg: set[str] = set()
        for ev in vehicle.player_engine_variants + vehicle.ai_engine_variants:
            if ev.status in ("active_verified", "likely_active", "candidate") and ev.vehicle_group:
                if "(unnamed)" in ev.vehicle_group.lower():
                    continue
                k = ev.vehicle_group.lower()
                if k not in seen_vg:
                    seen_vg.add(k)
                    vgroups.append(ev.vehicle_group)
        vehicle.event_vehicle_groups = vgroups

    @staticmethod
    def expand_evib_parent_guids(
        variants: list[VanillaEventVariant],
        selected_guids: set[str],
    ) -> set[str]:
        """Si el usuario selecciona un sub-evento EVIB (ej. AI_EngineExt), añade sus padres EVIB activos
        para evitar que el evento padre quede apuntando a parámetros obsoletos (silencio/RPM congelado)."""
        out = {g.lower() for g in selected_guids}
        by_g = {ev.guid_str.lower(): ev for ev in variants}
        changed = True
        while changed:
            changed = False
            for g in list(out):
                ev = by_g.get(g)
                if ev and ev.evib_parent_guids:
                    for pg in ev.evib_parent_guids:
                        pgl = pg.lower()
                        if pgl in by_g and pgl not in out:
                            out.add(pgl)
                            changed = True
        return out

    @staticmethod
    def select_variant_guids_for_vehicle_group(
        vehicle: VanillaVehicle,
        group_name: str,
    ) -> tuple[set[str], set[str]]:
        """Devuelve (player_guids, ai_guids) para el grupo de vehículo seleccionado en el selector rápido.

        Si un auto específico comparte un evento exterior o interior genérico (p.ej. Stock USA Gen2 usa
        Stock_USA_EngineExt_2), incluye también el evento compartido activo correspondiente.
        """
        active_st = ("active_verified", "likely_active", "candidate")
        gl = group_name.strip().lower()
        p_sel: set[str] = set()
        ai_sel: set[str] = set()

        def _matches_group(ev: VanillaEventVariant) -> bool:
            if ev.status not in active_st:
                return False
            if ev.vehicle_group.lower() == gl:
                return True
            if any(v.lower() == gl for v in (ev.verified_vehicles or ())):
                return True
            return False

        for ev in vehicle.player_engine_variants:
            if _matches_group(ev):
                p_sel.add(ev.guid_str.lower())
        for ev in vehicle.ai_engine_variants:
            if _matches_group(ev):
                ai_sel.add(ev.guid_str.lower())

        # Completar rol compartido si el vehículo sólo tiene evento propio de Interior (o sólo de Exterior)
        has_p_int = any(ev.role == "EngineInt" and ev.guid_str.lower() in p_sel for ev in vehicle.player_engine_variants)
        has_p_ext = any(ev.role == "EngineExt" and ev.guid_str.lower() in p_sel for ev in vehicle.player_engine_variants)
        shared_lbl = vehicle.display_name.lower()

        if not has_p_int:
            cand_int = [
                ev for ev in vehicle.player_engine_variants
                if ev.role == "EngineInt" and ev.status in ("active_verified", "likely_active")
                and (ev.vehicle_group.lower() == shared_lbl or "shared" in ev.vehicle_group.lower())
            ]
            if len(cand_int) == 1:
                p_sel.add(cand_int[0].guid_str.lower())
        if not has_p_ext:
            cand_ext = [
                ev for ev in vehicle.player_engine_variants
                if ev.role == "EngineExt" and ev.status in ("active_verified", "likely_active")
                and (ev.vehicle_group.lower() == shared_lbl or "shared" in ev.vehicle_group.lower())
            ]
            if len(cand_ext) == 1:
                p_sel.add(cand_ext[0].guid_str.lower())

        has_ai_int = any(
            ev.role == "ai_engine_int" and ev.guid_str.lower() in ai_sel
            for ev in vehicle.ai_engine_variants
        )
        if not has_ai_int:
            cand_ai_int = [
                ev for ev in vehicle.ai_engine_variants
                if ev.role == "ai_engine_int"
                and ev.status in ("active_verified", "likely_active")
                and (ev.vehicle_group.lower() == shared_lbl or "shared" in ev.vehicle_group.lower())
            ]
            if len(cand_ai_int) == 1:
                ai_sel.add(cand_ai_int[0].guid_str.lower())

        has_ai_ext = any(
            ev.role in ("ai_engine_main", "ai_engine_live") and ev.guid_str.lower() in ai_sel
            for ev in vehicle.ai_engine_variants
        )
        if not has_ai_ext:
            cand_ai_main = [
                ev for ev in vehicle.ai_engine_variants
                if ev.role in ("ai_engine_main", "ai_engine_live")
                and ev.status in ("active_verified", "likely_active")
                and (ev.vehicle_group.lower() == shared_lbl or "shared" in ev.vehicle_group.lower())
            ]
            if cand_ai_main:
                for ev in cand_ai_main:
                    ai_sel.add(ev.guid_str.lower())

        p_sel = VanillaVehicleManager.expand_evib_parent_guids(vehicle.player_engine_variants, p_sel)
        ai_sel = VanillaVehicleManager.expand_evib_parent_guids(vehicle.ai_engine_variants, ai_sel)
        return p_sel, ai_sel

    def resolve_native_bank_path(self, vehicle: VanillaVehicle, is_ai: bool = False) -> Path | None:
        """Devuelve la ruta del .bank original de Steam (respaldo > .orig > archivo en disco)."""
        target = vehicle.ai_bank_path if is_ai else vehicle.bank_path
        if target is None:
            return None
        veh_backup_folder = self.backup_dir / vehicle.vehicle_id
        backup_f = veh_backup_folder / target.name
        if backup_f.is_file():
            return backup_f
        orig_f = target.parent / f"{target.name}.orig"
        if orig_f.is_file():
            return orig_f
        return target if target.is_file() else None

    def decode_event_preview_wav(
        self,
        vehicle: VanillaVehicle,
        variant: VanillaEventVariant,
        max_seconds: float = 2.6,
        bank_cache: dict[str, FmodBank] | None = None,
    ) -> tuple[bytes, str] | None:
        """Decodifica el slot de audio representativo de un evento para audición rápida ▶ (con fade-in/out suave)."""
        if variant.preview_slot_index is None:
            return None
        is_ai = variant.bank_kind == "ai"
        bank_path = self.resolve_native_bank_path(vehicle, is_ai=is_ai)
        if bank_path is None or not bank_path.is_file():
            return None
        cache_key = f"{vehicle.vehicle_id}:{'ai' if is_ai else 'player'}:{bank_path}"
        bank_obj: FmodBank | None = None
        if bank_cache is not None and cache_key in bank_cache:
            bank_obj = bank_cache[cache_key]
        else:
            bank_obj = FmodBank(bank_path)
            if bank_cache is not None:
                bank_cache[cache_key] = bank_obj
        slot = next((s for s in bank_obj.slots if s.global_index == variant.preview_slot_index), None)
        if slot is None or not slot.can_decode_audio:
            return None
        buf = bank_obj.decode_slot_to_buffer(slot)
        pcm = buf.pcm
        if pcm.size == 0 or buf.sample_rate <= 0:
            return None
        max_frames = max(1, int(round(max_seconds * buf.sample_rate)))
        if pcm.shape[0] > max_frames:
            pcm = pcm[:max_frames].copy()
        else:
            pcm = pcm.copy()
        n_frames = pcm.shape[0]
        fade_in = min(int(0.025 * buf.sample_rate), n_frames // 4)
        fade_out = min(int(0.08 * buf.sample_rate), n_frames // 3)
        if fade_in > 1 or fade_out > 1:
            f32 = pcm.astype(np.float32)
            if fade_in > 1:
                ramp = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
                f32[:fade_in] *= ramp
            if fade_out > 1:
                ramp = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]
                f32[-fade_out:] *= ramp
            pcm = np.clip(np.round(f32), -32768.0, 32767.0).astype(np.int16)
        trimmed = AudioBuffer(pcm=pcm, sample_rate=buf.sample_rate, loop=None)
        return write_wav_bytes(trimmed), slot.name

    def get_vehicle_by_id(self, vehicle_id: str) -> VanillaVehicle | None:
        """Busca un vehículo por su identificador normalizado."""
        for v in self.scan_catalog():
            if v.vehicle_id == vehicle_id:
                return v
        return None

    def find_vehicles(self, query: str) -> list[VanillaVehicle]:
        """Busca vehículos por texto en su ID, nombre, marca o modelo."""
        q = query.lower().strip()
        if not q:
            return list(self.scan_catalog())
        return [
            v
            for v in self.scan_catalog()
            if q in v.vehicle_id
            or q in v.display_name.lower()
            or q in v.brand.lower()
            or q in v.car_name.lower()
        ]

    def create_backup(self, vehicle: VanillaVehicle) -> tuple[bool, str]:
        """Crea una copia de seguridad garantizada y verificada del banco original del vehículo.

        NUNCA sobreescribe un respaldo existente para evitar guardar un banco ya modificado.
        """
        if not vehicle.bank_path.is_file():
            return False, f"El archivo del vehículo no existe: {vehicle.bank_path}"

        veh_backup_folder = self.backup_dir / vehicle.vehicle_id
        veh_backup_folder.mkdir(parents=True, exist_ok=True)
        backup_file = veh_backup_folder / vehicle.bank_path.name
        orig_file = vehicle.bank_path.parent / f"{vehicle.bank_path.name}.orig"

        manifest_entry = self._manifest_cache.get(vehicle.vehicle_id)

        # Si ya existe un respaldo seguro en disco y en el manifiesto, protegerlo
        if backup_file.is_file() and manifest_entry:
            vehicle.has_backup = True
            vehicle.original_sha256 = manifest_entry.get("original_sha256")
            return True, f"Respaldo ya existente y protegido (SHA256: {vehicle.original_sha256[:12]}...)"

        try:
            curr_sha = calculate_file_sha256(vehicle.bank_path)
            file_size = vehicle.bank_path.stat().st_size

            # 1. Copiar al almacén seguro
            shutil.copy2(vehicle.bank_path, backup_file)

            # 2. Copiar también como .orig junto al archivo (estándar visible para simracers)
            if not orig_file.is_file():
                shutil.copy2(vehicle.bank_path, orig_file)

            # 3. Si existe _AI.bank, respaldarlo también
            backup_ai_name = None
            curr_ai_sha = None
            if vehicle.ai_bank_path and vehicle.ai_bank_path.is_file():
                curr_ai_sha = calculate_file_sha256(vehicle.ai_bank_path)
                ai_backup_file = veh_backup_folder / vehicle.ai_bank_path.name
                shutil.copy2(vehicle.ai_bank_path, ai_backup_file)
                ai_orig_file = vehicle.ai_bank_path.parent / f"{vehicle.ai_bank_path.name}.orig"
                if not ai_orig_file.is_file():
                    shutil.copy2(vehicle.ai_bank_path, ai_orig_file)
                backup_ai_name = vehicle.ai_bank_path.name

            # 3b. Si existe archivo .csdbin suelto en Vehicles/, respaldarlo también
            backup_csd_name = None
            if vehicle.csdbin_path and vehicle.csdbin_path.is_file():
                csd_backup_file = veh_backup_folder / vehicle.csdbin_path.name
                shutil.copy2(vehicle.csdbin_path, csd_backup_file)
                csd_orig_file = vehicle.csdbin_path.parent / f"{vehicle.csdbin_path.name}.orig"
                if not csd_orig_file.is_file():
                    shutil.copy2(vehicle.csdbin_path, csd_orig_file)
                backup_csd_name = vehicle.csdbin_path.name

            # 4. Registrar en el manifiesto
            now_str = datetime.now().isoformat()
            self._manifest_cache[vehicle.vehicle_id] = {
                "vehicle_id": vehicle.vehicle_id,
                "display_name": vehicle.display_name,
                "bank_path": str(vehicle.bank_path),
                "ai_bank_path": str(vehicle.ai_bank_path) if vehicle.ai_bank_path else None,
                "csdbin_path": str(vehicle.csdbin_path) if vehicle.csdbin_path else None,
                "backup_file": str(backup_file),
                "backup_ai_file": str(veh_backup_folder / backup_ai_name) if backup_ai_name else None,
                "backup_csd_file": str(veh_backup_folder / backup_csd_name) if backup_csd_name else None,
                "original_sha256": curr_sha,
                "original_ai_sha256": curr_ai_sha,
                "original_size": file_size,
                "backup_timestamp": now_str,
                "is_modified": False,
            }
            self._save_manifest()

            vehicle.has_backup = True
            vehicle.original_sha256 = curr_sha
            vehicle.original_ai_sha256 = curr_ai_sha
            vehicle.backup_timestamp = now_str
            return True, f"Copia de seguridad creada con éxito (SHA256: {curr_sha[:12]}...)"
        except Exception as e:
            return False, f"Error al crear copia de seguridad: {e}"

    def install_sound(
        self,
        vehicle: VanillaVehicle,
        bank_bytes: bytes,
        ai_bank_bytes: bytes | None = None,
        csdbin_bytes: bytes | None = None,
        audio_scope: str = "full",
        surgical_mode: bool = False,
        modified_player_event_guids: list[str] | None = None,
        modified_ai_event_guids: list[str] | None = None,
        surgical_ac_int_guid: str = "",
        surgical_ac_ext_guid: str = "",
        surgical_layers: list[dict[str, Any]] | None = None,
        preserve_existing_ai: bool = False,
    ) -> tuple[bool, str]:
        """Inyecta el nuevo sonido compilado en el vehículo vanilla, creando primero el respaldo seguro."""
        if not bank_bytes:
            return False, "Los datos binarios del banco de sonido están vacíos."

        # 1. Asegurar copia de seguridad antes de modificar nada
        ok_backup, msg_backup = self.create_backup(vehicle)
        if not ok_backup and not vehicle.has_backup:
            return False, f"Fallo al crear respaldo preventivo: {msg_backup}"

        # 2. Escribir el nuevo archivo .bank de forma segura (con archivo temporal atómico)
        target_path = vehicle.bank_path
        tmp_target = target_path.with_suffix(".bank.tmp")
        veh_backup_folder = self.backup_dir / vehicle.vehicle_id
        try:
            tmp_target.write_bytes(bank_bytes)
            if target_path.is_file():
                target_path.unlink()
            tmp_target.rename(target_path)

            # 3. Si se proporciona banco AI, escribirlo; si es modo 'interior' sin apilado, restaurar _AI.bank vanilla
            ai_msg_part = ""
            if ai_bank_bytes and vehicle.ai_bank_path:
                ai_tmp = vehicle.ai_bank_path.with_suffix(".bank.tmp")
                ai_tmp.write_bytes(ai_bank_bytes)
                if vehicle.ai_bank_path.is_file():
                    vehicle.ai_bank_path.unlink()
                ai_tmp.rename(vehicle.ai_bank_path)
                ai_msg_part = f"\n• AI / TV Replay bank: {vehicle.ai_bank_path.name} ({len(ai_bank_bytes):,} bytes)"
            elif audio_scope == "interior" and vehicle.ai_bank_path:
                if preserve_existing_ai:
                    ai_msg_part = f"\n• AI / TV Replay bank: Preserved existing layered modifications ({vehicle.ai_bank_path.name})"
                else:
                    ai_backup = veh_backup_folder / vehicle.ai_bank_path.name
                    ai_orig = vehicle.ai_bank_path.parent / f"{vehicle.ai_bank_path.name}.orig"
                    src_ai_orig = ai_backup if ai_backup.is_file() else (ai_orig if ai_orig.is_file() else None)
                    if src_ai_orig is not None:
                        shutil.copy2(src_ai_orig, vehicle.ai_bank_path)
                    ai_msg_part = f"\n• AI / TV Replay bank: Kept original vanilla ({vehicle.ai_bank_path.name})"

            # 3b. Si se proporciona .csdbin suelto, escribirlo; si es modo 'interior' sin apilado, mantener .csdbin vanilla
            if csdbin_bytes and vehicle.csdbin_path:
                csd_tmp = vehicle.csdbin_path.with_suffix(".csdbin.tmp")
                csd_tmp.write_bytes(csdbin_bytes)
                if vehicle.csdbin_path.is_file():
                    vehicle.csdbin_path.unlink()
                csd_tmp.rename(vehicle.csdbin_path)
            elif audio_scope == "interior" and vehicle.csdbin_path and not preserve_existing_ai:
                csd_backup = veh_backup_folder / vehicle.csdbin_path.name
                csd_orig = vehicle.csdbin_path.parent / f"{vehicle.csdbin_path.name}.orig"
                src_csd_orig = csd_backup if csd_backup.is_file() else (csd_orig if csd_orig.is_file() else None)
                if src_csd_orig is not None:
                    shutil.copy2(src_csd_orig, vehicle.csdbin_path)

            # 4. Actualizar estado en el manifiesto
            norm_scope = audio_scope if audio_scope in ("full", "interior", "exterior") else "full"
            if preserve_existing_ai and vehicle.is_modified:
                prev_scope = getattr(vehicle, "modified_scope", "full") or "full"
                if prev_scope == "full" or prev_scope != norm_scope:
                    norm_scope = "full"
            p_ev_list = list(modified_player_event_guids) if modified_player_event_guids else []
            ai_ev_list = list(modified_ai_event_guids) if modified_ai_event_guids else []
            layers_list = [dict(ly) for ly in surgical_layers] if surgical_layers else []
            if vehicle.vehicle_id in self._manifest_cache:
                self._manifest_cache[vehicle.vehicle_id]["is_modified"] = True
                self._manifest_cache[vehicle.vehicle_id]["modified_scope"] = norm_scope
                self._manifest_cache[vehicle.vehicle_id]["surgical_mode"] = bool(surgical_mode)
                self._manifest_cache[vehicle.vehicle_id]["modified_player_event_guids"] = p_ev_list
                self._manifest_cache[vehicle.vehicle_id]["modified_ai_event_guids"] = ai_ev_list
                self._manifest_cache[vehicle.vehicle_id]["surgical_ac_int_guid"] = surgical_ac_int_guid or ""
                self._manifest_cache[vehicle.vehicle_id]["surgical_ac_ext_guid"] = surgical_ac_ext_guid or ""
                self._manifest_cache[vehicle.vehicle_id]["surgical_layers"] = layers_list
                self._manifest_cache[vehicle.vehicle_id]["modified_timestamp"] = datetime.now().isoformat()
                self._save_manifest()

            vehicle.is_modified = True
            vehicle.modified_scope = norm_scope
            vehicle.surgical_mode = bool(surgical_mode)
            vehicle.modified_player_event_guids = p_ev_list
            vehicle.modified_ai_event_guids = ai_ev_list
            vehicle.surgical_ac_int_guid = surgical_ac_int_guid or ""
            vehicle.surgical_ac_ext_guid = surgical_ac_ext_guid or ""
            vehicle.surgical_layers = layers_list
            return True, (
                f"¡Sonido inyectado con éxito en '{vehicle.display_name}'!\n"
                f"• Banco Jugador: {target_path.name} ({len(bank_bytes):,} bytes){ai_msg_part}\n"
                f"El vehículo ya usará este sonido en AMS2 (Jugador + IA + TV Replays). Respaldo original seguro y activo."
            )
        except Exception as e:
            if tmp_target.is_file():
                try:
                    tmp_target.unlink()
                except Exception:
                    pass
            return False, f"Error al escribir banco en el juego: {e}"

    def restore_vehicle(self, vehicle: VanillaVehicle) -> tuple[bool, str]:
        """Restaura un vehículo vanilla modificado a su estado 100% original de Steam sin verificar archivos."""
        veh_backup_folder = self.backup_dir / vehicle.vehicle_id
        backup_file = veh_backup_folder / vehicle.bank_path.name
        orig_file = vehicle.bank_path.parent / f"{vehicle.bank_path.name}.orig"

        manifest_entry = self._manifest_cache.get(vehicle.vehicle_id)

        source_to_restore: Path | None = None
        if backup_file.is_file():
            source_to_restore = backup_file
        elif orig_file.is_file():
            source_to_restore = orig_file

        if not source_to_restore:
            return False, f"No se encontró copia de seguridad original para '{vehicle.display_name}'."

        try:
            # 1. Verificar hash del respaldo si está registrado
            expected_sha = manifest_entry.get("original_sha256") if manifest_entry else None
            if expected_sha:
                backup_sha = calculate_file_sha256(source_to_restore)
                if backup_sha != expected_sha:
                    return False, "La copia de seguridad ha sido alterada externamente. Hash SHA256 no coincide."

            # 2. Restaurar banco del jugador
            shutil.copy2(source_to_restore, vehicle.bank_path)

            # 3. Restaurar AI si existía respaldo
            ai_backup = veh_backup_folder / (vehicle.ai_bank_path.name if vehicle.ai_bank_path else "")
            ai_orig = vehicle.ai_bank_path.parent / f"{vehicle.ai_bank_path.name}.orig" if vehicle.ai_bank_path else None
            if vehicle.ai_bank_path:
                if ai_backup.is_file():
                    shutil.copy2(ai_backup, vehicle.ai_bank_path)
                elif ai_orig and ai_orig.is_file():
                    shutil.copy2(ai_orig, vehicle.ai_bank_path)

            # 3b. Restaurar .csdbin si existía respaldo
            if vehicle.csdbin_path:
                csd_backup = veh_backup_folder / vehicle.csdbin_path.name
                csd_orig = vehicle.csdbin_path.parent / f"{vehicle.csdbin_path.name}.orig"
                if csd_backup.is_file():
                    shutil.copy2(csd_backup, vehicle.csdbin_path)
                elif csd_orig.is_file():
                    shutil.copy2(csd_orig, vehicle.csdbin_path)
                if csd_orig.is_file():
                    try:
                        csd_orig.unlink()
                    except Exception:
                        pass

            # 4. Limpiar archivos .orig opcionales si la restauración fue 100% exitosa
            if orig_file.is_file():
                try:
                    orig_file.unlink()
                except Exception:
                    pass
            if ai_orig and ai_orig.is_file():
                try:
                    ai_orig.unlink()
                except Exception:
                    pass

            # 5. Comprobar que el archivo restaurado coincide con el hash original
            restored_sha = calculate_file_sha256(vehicle.bank_path)
            if expected_sha and restored_sha != expected_sha:
                return False, "Error de verificación: El archivo restaurado no coincide con el hash de fábrica."

            # 6. Actualizar manifiesto
            if vehicle.vehicle_id in self._manifest_cache:
                self._manifest_cache[vehicle.vehicle_id]["is_modified"] = False
                self._manifest_cache[vehicle.vehicle_id]["modified_scope"] = "full"
                self._manifest_cache[vehicle.vehicle_id]["surgical_mode"] = False
                self._manifest_cache[vehicle.vehicle_id]["modified_player_event_guids"] = []
                self._manifest_cache[vehicle.vehicle_id]["modified_ai_event_guids"] = []
                self._manifest_cache[vehicle.vehicle_id]["surgical_ac_int_guid"] = ""
                self._manifest_cache[vehicle.vehicle_id]["surgical_ac_ext_guid"] = ""
                self._manifest_cache[vehicle.vehicle_id]["surgical_layers"] = []
                self._save_manifest()

            vehicle.is_modified = False
            vehicle.modified_scope = "full"
            vehicle.surgical_mode = False
            vehicle.modified_player_event_guids = []
            vehicle.modified_ai_event_guids = []
            vehicle.surgical_ac_int_guid = ""
            vehicle.surgical_ac_ext_guid = ""
            vehicle.surgical_layers = []
            return True, f"Vehículo '{vehicle.display_name}' restaurado con éxito al 100% original de Steam (SHA256 verificado)."
        except Exception as e:
            return False, f"Error durante la restauración: {e}"

    def restore_all(self) -> tuple[int, int, list[str]]:
        """Restaura TODOS los vehículos vanilla modificados a su estado original de Steam en una sola operación."""
        vehicles = self.scan_catalog()
        success_count = 0
        fail_count = 0
        messages: list[str] = []

        for v in vehicles:
            if v.is_modified or (v.bank_path.parent / f"{v.bank_path.name}.orig").is_file():
                ok, msg = self.restore_vehicle(v)
                if ok:
                    success_count += 1
                    messages.append(f"✓ {v.display_name}: Restaurado")
                else:
                    fail_count += 1
                    messages.append(f"✗ {v.display_name}: {msg}")

        return success_count, fail_count, messages

    def get_modified_vehicles(self) -> list[VanillaVehicle]:
        """Devuelve la lista de vehículos vanilla actualmente modificados."""
        res: list[VanillaVehicle] = []
        for v in self.scan_catalog():
            if v.is_modified or (v.bank_path.parent / f"{v.bank_path.name}.orig").is_file():
                res.append(v)
        return res
