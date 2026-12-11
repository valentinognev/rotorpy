"""Velocidrone drone parameters for RotorPy (default model: AOS 5.5, id 89).

Ground-truth sources, in merge order (later wins):
  1. Embedded AOS 5.5 defaults below (always present).
  2. Per-drone ``*.jsonc`` snapshot in ``ref/Source/reconstructed/drones/``
     (``model_id`` or ``name`` match, e.g. ``89`` or ``"AOS 5.5"``; ``//``
     comments stripped outside string literals before JSON parsing).
     Default prop/battery instances come from ``fc_defaults`` (``prop_id`` /
     ``battery_id``; AOS 5.5: prop 405 = 5045 5x4.5x3, battery 104 = 4S
     1300 mAh); ``blade_profile`` (uniformly 2 here) selects the live Cl
     table per ``SettingsLoader.SelectProfileFile`` (1 -> profile1,
     2 -> profile2, 3 -> profile3, else no table; ``pcl*.dat`` absent from
     this repo so :mod:`velocidrone_propulsion` keeps its table substitute
     and the selected filename is recorded as ``blade_profile_file``).
  3. Velocidrone ``drone-properties.csv`` long-format table when found
     (see :func:`find_drone_properties_csv`; local-install tuning wins).
``from_jsonc`` / ``from_csv`` report which live sources applied; an unknown
id or name with no live source falls back to the embedded AOS 5.5 sections.

Unresolved upstream gaps (carried over, documented not hidden):
  * Total flying mass: the CSV has no airframe mass entry (``quad_weight=100``
    looks like a percent scaler). ``AIRFRAME_MASS_EST`` (0.35 kg) is a
    placeholder; a weighed AOS 5.5 config is required. Total is 0.614 kg
    with the live BatterySizeMap pack mass (0.164 kg) or 0.626 kg with the
    DB Weight (0.176 kg).
  * Rotor-hub coordinates: no hub positions in the DB/jsonc; the 0.17 m
    X-quad arm layout in :func:`velocidrone_quad_params` is an assumption.
  * PID/rate gains: ``fc_defaults``/``rate_defaults`` are opaque
    (rate_type ordinals unrecovered); ``kp_att``/``kd_att`` stay seeds.
  * ``k_eta``/``k_m`` are hover-fit seeds only; the
    :class:`VelocidroneMultirotor` subclass overrides thrust with the
    blade-element propulsion chain.
"""

import csv
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

MODEL_ID = 89
MODEL_NAME = "AOS 5.5"
DRONES_DIR_ENV = "VELOCIDRONE_DRONES_DIR"

INCH_TO_M = 1.0 / 39.37
MM_TO_M = 1.0 / 1000.0
G = 9.81
RHO = 1.225

# No airframe mass entry exists in drone-properties.csv: a weighed AOS 5.5
# config is required; 0.35 kg is a placeholder. Total mass is then
# 0.614-0.626 kg depending on 0.164 kg (BatterySizeMap live value) vs
# 0.176 kg (DB Weight) for the pack.
# Live-mass alternative (documented, not applied): VDroneCtrl.setBatterySize
# (Battery.cs BatterySizeMap, decompiled :1117-1138) maps the selected pack
# size to the pack rigidbody mass live: 1300 -> 0.164 kg, 1500 -> 0.172 kg,
# 1800 -> 0.242 kg; any other size leaves pack mass unchanged. The port keeps
# the DB ``Weight`` row value (0.176 kg for instance 104) in ``mass`` so
# ``velocidrone_quad_params()['mass']`` stays reproducible from the DB
# snapshot; subtract the DB Weight and add the map value to compare live.
AIRFRAME_MASS_EST = 0.35  # kg


def find_drones_dir(drones_dir=None):
    """Return the reconstructed ``drones/`` snapshot dir or None."""
    if drones_dir is not None:
        return drones_dir if os.path.isdir(drones_dir) else None
    env_path = os.environ.get(DRONES_DIR_ENV)
    if env_path and os.path.isdir(env_path):
        return env_path
    here = Path(__file__).resolve()
    for base in [here.parents[2], Path.cwd(), here.parents[1]]:
        cand = base / "ref" / "Source" / "reconstructed" / "drones"
        if cand.is_dir():
            return str(cand)
    return None


def _strip_jsonc_comments(text):
    """Strip ``//`` line comments outside string literals (URLs intact)."""
    out, in_str, esc, i, n = [], False, False, 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "/" and nxt == "/":
                while i < n and text[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _to_float(value, default=0.0):
    """First-float parse (handles DB comma triplets e.g. moi)."""
    try:
        return float(str(value).split(",")[0].strip() or default)
    except (TypeError, ValueError):
        return default


def _to_int(value, default=0):
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _to_bool(value, default=False):
    s = str(value).strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    return default


def _array_instance_ids(raw_text, array_key):
    """Instance ids from ``// ... instance N`` comments inside one array."""
    try:
        seg = raw_text.split('"%s"' % array_key, 1)[1]
    except IndexError:
        return []
    end = seg.find("],")
    seg = seg[:end] if end != -1 else seg
    if array_key == "props":
        return [int(m) for m in re.findall(r"prop\s+instance\s+(\d+)", seg)]
    return [int(m.group(1)) for m in re.finditer(r"(?<!\w)instance\s+(\d+)", seg)
            if "prop" not in seg[max(0, m.start() - 24):m.start()].lower()]


def _pick_instance(items, ids, want):
    """(entry, instance_id): match ``want`` id, else first entry."""
    if not items:
        return {}, None
    if want is not None:
        for entry, iid in zip(items, ids):
            if iid == want:
                return entry, iid
    iid = ids[0] if ids and len(ids) == len(items) else None
    return items[0], iid


def _sections_from_drone_doc(doc, raw_text, prop_id=None, battery_id=None):
    """Map one parsed drone doc to loader sections (embedded key names).

    Prop-instance selection: ``prop_id`` arg, else ``fc_defaults`` prop_id
    (AOS 5.5: 405 -> 5045 5x4.5x3), else first ``props[]`` entry.
    Battery-instance selection: ``battery_id`` arg, else ``fc_defaults``
    battery_id (AOS 5.5: 104 -> 4S 1300 mAh), else first ``battery[]``.
    ``blade_profile`` (fc_defaults, 2) selects the live table filename
    (profile1/2/3); deformMin/Max units unrecovered, carried as labels.
    """
    fc = doc.get("fc_defaults", {}) or {}
    if prop_id is None:
        prop_id = _to_int(fc.get("prop_id"), None) if fc.get("prop_id") is not None else None
    if battery_id is None:
        battery_id = _to_int(fc.get("battery_id"), None) if fc.get("battery_id") is not None else None
    props = doc.get("props", []) or []
    batts = doc.get("battery", [])
    if isinstance(batts, dict):
        batts, batt_ids = [batts], []
    else:
        batt_ids = _array_instance_ids(raw_text, "battery")
    prop_ids = _array_instance_ids(raw_text, "props")
    p_raw, prop_iid = _pick_instance(props, prop_ids, prop_id)
    b_raw, batt_iid = _pick_instance(batts, batt_ids, battery_id)
    e_raw, m_raw, f_raw = doc.get("esc", {}), doc.get("motor", {}), doc.get("frame", {})
    if isinstance(e_raw, list):
        e_raw = e_raw[0] if e_raw else {}
    if isinstance(m_raw, list):
        m_raw = m_raw[0] if m_raw else {}
    if isinstance(f_raw, list):
        f_raw = f_raw[0] if f_raw else {}
    blade_profile = _to_int(fc.get("blade_profile", 2), 2)
    profile_file = {1: p_raw.get("profile1"), 2: p_raw.get("profile2"),
                    3: p_raw.get("profile3")}.get(blade_profile)
    cell_ah = _to_float(b_raw.get("FlEqCellAHr", b_raw.get("CellAHr", 1.3)), 1.3)
    if cell_ah > 50.0:  # mAh mirror (CellAHr "1300") -> Ah
        cell_ah /= 1000.0
    sections = {
        "model": {"model_id": _to_int(doc.get("model_id", MODEL_ID), MODEL_ID),
                  "model_name": doc.get("name", MODEL_NAME),
                  "minthrottle": _to_float(fc.get("minthrottle", 1040), 1040),
                  "throttle_cap": _to_float(fc.get("throttle_cap", 100), 100),
                  "quad_weight": _to_float(fc.get("quad_weight", 100), 100),
                  "prop_power": _to_float(fc.get("prop_power", 100), 100),
                  "air_mode": _to_bool(fc.get("air_mode", True), True),
                  "rate_type": _to_int(fc.get("rate_type", 0), 0),
                  "rate_profile": _to_int(fc.get("rate_profile", 0), 0),
                  "esc_profile": _to_int(fc.get("esc_profile", 1), 1),
                  "blade_profile": blade_profile},
        "frame": {"xarea": _to_float(f_raw.get("Xarea", 0.52)),
                  "yarea": _to_float(f_raw.get("Yarea", 0.87)),
                  "zarea": _to_float(f_raw.get("Zarea", 0.3)),
                  "drag_coef": _to_float(f_raw.get("dragCoef", 0.014)),
                  "expo_drag": _to_float(f_raw.get("expoDrag", 0.005)),
                  "expo_decay": _to_float(f_raw.get("expoDragDecay", 15.0)),
                  "lift_coef": _to_float(f_raw.get("frameLiftCoef", 0.0036)),
                  "static_drag": _to_float(f_raw.get("static_drag_coeff", 0.0)),
                  "moi": _to_float(f_raw.get("moi", 0.00175)),
                  "vd_model_moi": _to_float(f_raw.get("vd_model_moi", 0.004)),
                  "bf_model_moi": _to_float(f_raw.get("bf_model_moi", 0.003)),
                  "gyro_time_constant": _to_float(f_raw.get("gyro_time_constant", 60.0)),
                  "inflow_tc": _to_float(f_raw.get("inflowTC", 60.0)),
                  "min_throttle_us": _to_float(f_raw.get("min_throttle", 1100), 1100),
                  "throttle_cap": _to_float(f_raw.get("throttle_cap", fc.get("throttle_cap", 100)), 100) / 100.0
                  if _to_float(f_raw.get("throttle_cap", fc.get("throttle_cap", 100)), 100) > 2.0
                  else _to_float(f_raw.get("throttle_cap", 1.0), 1.0),
                  "torque_factor": _to_float(f_raw.get("TorqueFactor", 40.0)),
                  "boost_rpm": _to_float(f_raw.get("boost_rpm", 0.0))},
        "motor": {"kv": _to_float(m_raw.get("FlEqMotorKV", m_raw.get("KV", 2400))),
                  "resistance": _to_float(m_raw.get("FlEqMotorR", 0.04142)),
                  "efficiency": _to_float(m_raw.get("FlEqMotorEfficiency", 0.85)),
                  "ilimit": _to_float(m_raw.get("FlEqMotorILimit", 50.0)),
                  "noload_current": _to_float(m_raw.get("FlEqMotorNoLoadCurrent", 0.7)),
                  "moi": _to_float(m_raw.get("FlEqMotorMoI", 1e-8)),
                  "weight": _to_float(m_raw.get("FlEqMotorWeight", 0.025)),
                  "torque_factor": _to_float(m_raw.get("TorqueFactor", 60.0)),
                  "msr_gain": _to_float(m_raw.get("MSRGain", 0.6))},
        "esc": {"accel_gain": _to_float(e_raw.get("FlEqESCAccelerationGain", 5e-5)),
                "accel_limit": _to_float(e_raw.get("FlEqESCAccelerationLimit", 5000.0)),
                "braking": _to_bool(e_raw.get("FlEqESCBraking", True), True),
                "cutoff_v": _to_float(e_raw.get("FlEqESCCutoffV", 3.1)),
                "fast_ramp_tc_ms": _to_float(e_raw.get("FlEqESCFastRampTC", 2.0)),
                "ilimit": _to_float(e_raw.get("FlEqESCILimit", 50.0)),
                "profile": e_raw.get("profile", "esc-profile-5inch.dat"),
                "enable_3d": _to_bool(e_raw.get("FlEqESCEnableReversing", False), False)},
        "battery": {"cells": _to_int(b_raw.get("FlEqCellsInPack", b_raw.get("Cells", 4)), 4),
                    "voltage": _to_float(b_raw.get("FlEqFlightBatteryVoltage", b_raw.get("FlightVoltage", b_raw.get("Voltage", 14.8)))),
                    "cell_r": _to_float(b_raw.get("FlEqCellR", b_raw.get("CellR", 0.003))),
                    "cell_ah": cell_ah,
                    "flat_v": _to_float(b_raw.get("FlEqCellFlatV", 3.0)),
                    "full_v": _to_float(b_raw.get("FlEqCellFullV", 4.2)),
                    "weight": _to_float(b_raw.get("Weight", 0.176)),
                    "emulate": _to_bool(b_raw.get("FlEqEmulateBattery", True), True)},
        "prop": {"dia_in": _to_float(p_raw.get("FlEqPropDiameter", 5.0)),
                 "pitch_in": _to_float(p_raw.get("FlEqPropPitch", 4.5)),
                 "blades": _to_int(p_raw.get("FlEqPropNumBlades", 3), 3),
                 "cuff_chord_mm": _to_float(p_raw.get("FlEqPropCuffChord", 17.0)),
                 "tip_chord_mm": _to_float(p_raw.get("FlEqPropTipChord", 11.0)),
                 "density": _to_float(p_raw.get("FlEqPropDensity", 0.06)),
                 "cd0": _to_float(p_raw.get("FlEqPropCd0", 0.03)),
                 "dcdbydcl2": _to_float(p_raw.get("FlEqPropCdBydCl2", 0.02)),
                 "clmax": _to_float(p_raw.get("FlEqPropClMax", 0.7)),
                 "clmin": _to_float(p_raw.get("FlEqPropClMin", -0.8)),
                 "dclbyalpha": _to_float(p_raw.get("FlEqPropdClByAlpha", 2.93)),
                 "inflow_tc": _to_float(p_raw.get("InFlowTC", 4.0)),
                 "follow_tc": _to_float(p_raw.get("InFlowFollowTC", 10.0)),
                 "deform_min_rpm": _to_float(p_raw.get("deformMin", 125.0)),
                 "deform_max_rpm": _to_float(p_raw.get("deformMax", 155.0)),
                 "deform_pct": _to_float(p_raw.get("deformPercent", 15.0)),
                 "blade_profile": blade_profile,
                 "blade_profile_file": profile_file,
                 "prop_label": p_raw.get("Label", p_raw.get("Type"))},
    }
    meta = {"prop_instance_id": prop_iid, "battery_instance_id": batt_iid,
            "fc_defaults": dict(fc), "rate_defaults": dict(doc.get("rate_defaults", {}) or {})}
    return sections, meta


def _load_drone_jsonc(model=None, model_id=MODEL_ID, drones_dir=None,
                      prop_id=None, battery_id=None):
    """Find one drone file by id (int) or name (str); return (sections, meta, path)."""
    root = find_drones_dir(drones_dir)
    if root is None:
        return {}, {}, None
    want_name = str(model).strip().lower() if isinstance(model, str) else None
    want_id = None
    if isinstance(model, int):
        want_id = int(model)
    elif model is None and not isinstance(model_id, str):
        want_id = int(model_id)
    elif isinstance(model_id, str):
        want_name = model_id.strip().lower()
    for path in sorted(glob.glob(os.path.join(root, "*.jsonc"))):
        try:
            with open(path) as fh:
                raw = fh.read()
            doc = json.loads(_strip_jsonc_comments(raw))
        except (OSError, ValueError):
            continue
        try:
            doc_id = int(doc.get("model_id"))
        except (TypeError, ValueError):
            doc_id = None
        if want_name is not None:
            if str(doc.get("name", "")).strip().lower() != want_name and \
                    os.path.splitext(os.path.basename(path))[0].lower() != want_name.replace(" ", "_"):
                continue
        elif doc_id != want_id:
            continue
        sections, meta = _sections_from_drone_doc(doc, raw, prop_id=prop_id, battery_id=battery_id)
        return sections, meta, path
    return {}, {}, None

# Embedded AOS 5.5 defaults, read from drone-properties.csv rows for model 89.
_EMBEDDED = {
    "model": {"model_id": 89, "minthrottle": 1040, "throttle_cap": 100,
              "quad_weight": 100, "prop_power": 100, "air_mode": True,
              "rate_type": 0, "rate_profile": 0, "esc_profile": 1},
    "frame": {"xarea": 0.52, "yarea": 0.87, "zarea": 0.3,
              "drag_coef": 0.014, "expo_drag": 0.005, "expo_decay": 15.0,
              "lift_coef": 0.0036, "static_drag": 0.0,
              "moi": 0.00175, "vd_model_moi": 0.004, "bf_model_moi": 0.003,
              "gyro_time_constant": 60.0, "inflow_tc": 60.0,
              "min_throttle_us": 1100, "throttle_cap": 1.0,
              "torque_factor": 40.0, "boost_rpm": 0.0},
    "motor": {"kv": 2400.0, "resistance": 0.04142, "efficiency": 0.85,
              "ilimit": 50.0, "noload_current": 0.7, "moi": 1e-8,
              "weight": 0.025, "torque_factor": 60.0, "msr_gain": 0.6},
    "esc": {"accel_gain": 5e-5, "accel_limit": 5000.0, "braking": True,
            "cutoff_v": 3.1, "fast_ramp_tc_ms": 2.0, "ilimit": 50.0,
            "profile": "esc-profile-5inch.dat", "enable_3d": False},
    "battery": {"cells": 4, "voltage": 14.8, "cell_r": 0.003,
                "cell_ah": 1.3, "flat_v": 3.0, "full_v": 4.2,
                "weight": 0.176, "emulate": True},
    "prop": {"dia_in": 5.0, "pitch_in": 4.5, "blades": 3,
             "cuff_chord_mm": 17.0, "tip_chord_mm": 11.0,
             "density": 0.06, "cd0": 0.03, "dcdbydcl2": 0.02,
             "clmax": 0.7, "clmin": -0.8, "dclbyalpha": 2.93,
             "inflow_tc": 4.0, "follow_tc": 10.0,
             "deform_min_rpm": 125.0, "deform_max_rpm": 155.0,
             "deform_pct": 15.0, "blade_profile": 2},
}

_HUMMINGBIRD_KEYS = {
    'mass', 'Ixx', 'Iyy', 'Izz', 'Ixy', 'Iyz', 'Ixz', 'num_rotors',
    'rotor_radius', 'rotor_pos', 'rotor_directions', 'rI',
    'c_Dx', 'c_Dy', 'c_Dz', 'k_eta', 'k_m', 'k_d', 'k_z', 'k_h',
    'k_flap', 'tau_m', 'rotor_speed_min', 'rotor_speed_max',
    'motor_noise_std', 'k_w', 'k_v', 'kp_att', 'kd_att',
}


def find_drone_properties_csv():
    """Return a path to Velocidrone ``drone-properties.csv`` or None."""
    candidates = [
        os.path.expanduser("~/.config/unity3d/Velocidrone/drone-properties.csv"),
        os.path.expanduser("~/.local/share/Steam/steamapps/common/Velocidrone/drone-properties.csv"),
        "/usr/local/share/velocidrone/drone-properties.csv",
    ]
    env_path = os.environ.get("VELOCIDRONE_PROPERTIES_CSV")
    if env_path:
        candidates.insert(0, env_path)
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _parse_long_csv(path, model_id):
    """Parse long-format rows; return section dicts merged over embedded."""
    sections = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("empty properties CSV: %r" % path)
        name_col = reader.fieldnames[0]
        for row in reader:
            try:
                mid = int(float(row.get("model_id", row.get("ModelID", -1))))
            except (TypeError, ValueError):
                continue
            if mid != model_id:
                continue
            section = row.get("section", row.get("Section", "")).strip().lower()
            key = (row.get("key", row.get("Key", "")) or "").strip()
            val = row.get("value", row.get("Value", ""))
            if not key:
                continue
            try:
                val = float(val)
            except (TypeError, ValueError):
                pass
            sections.setdefault(section, {})[key] = val
    return sections


def load_velocidrone_model(model=None, model_id=MODEL_ID, csv_path=None,
                           drones_dir=None, prop_id=None, battery_id=None):
    """Load the Velocidrone model sections for ``model_id`` (or ``model`` name).

    Merge order (later wins): embedded AOS 5.5 defaults, then the matching
    ``*.jsonc`` snapshot (``from_jsonc``), then ``csv_path`` (or
    :func:`find_drone_properties_csv`; ``from_csv``). An unknown id or name
    with no live source falls back to the embedded AOS 5.5 sections.
    Raises ValueError for an unreadable explicit ``csv_path``.
    """
    from_csv = False
    from_jsonc = False
    jsonc_path = None
    meta = {}
    if model is None and isinstance(model_id, str):
        model, model_id = model_id, MODEL_ID
    if isinstance(model, int):
        model_id = model
    sections, meta, jsonc_path = _load_drone_jsonc(
        model=model, model_id=model_id, drones_dir=drones_dir,
        prop_id=prop_id, battery_id=battery_id)
    from_jsonc = bool(sections)
    csv_sections = {}
    if csv_path is None:
        csv_path = find_drone_properties_csv()
    if csv_path is not None:
        if not os.path.isfile(csv_path):
            raise ValueError("properties CSV not found: %r" % csv_path)
        try:
            lookup_id = int(model_id)
        except (TypeError, ValueError):
            lookup_id = MODEL_ID
        csv_sections = _parse_long_csv(csv_path, lookup_id)
        from_csv = bool(csv_sections)
    merged = {sec: dict(vals) for sec, vals in _EMBEDDED.items()}
    for sec, vals in sections.items():
        merged.setdefault(sec, {}).update(vals)
    for sec, vals in csv_sections.items():
        merged.setdefault(sec, {}).update(vals)
    merged["from_csv"] = from_csv
    merged["from_jsonc"] = from_jsonc
    merged["jsonc_path"] = jsonc_path
    merged["model_id"] = model_id
    merged.update({k: v for k, v in meta.items()
                   if k in ("prop_instance_id", "battery_instance_id")})
    return merged


def velocidrone_quad_params(model=None, model_id=MODEL_ID, csv_path=None,
                            drones_dir=None, prop_id=None, battery_id=None):
    """Build a ``Multirotor``-compatible quad_params dict for model 89."""
    model = load_velocidrone_model(model=model, model_id=model_id,
                                   csv_path=csv_path, drones_dir=drones_dir,
                                   prop_id=prop_id, battery_id=battery_id)
    frame, motor = model["frame"], model["motor"]
    esc, batt, prop = model["esc"], model["battery"], model["prop"]

    dia_m = prop["dia_in"] * INCH_TO_M
    rotor_radius = 0.5 * dia_m
    chord_m = (2.0 * prop["tip_chord_mm"] + prop["cuff_chord_mm"]) / 3.0 * MM_TO_M

    mass = batt["weight"] + 4.0 * motor["weight"] + AIRFRAME_MASS_EST

    free_rpm = motor["kv"] * batt["voltage"]
    cap = frame.get("throttle_cap", 1.0)
    rotor_speed_max = free_rpm * 2.0 * np.pi / 60.0 * cap
    # RigidBodyDynamics.cs:58-60 MotorNormal = (motor - 1000) * 0.001: the
    # model minthrottle 1040us (not the frame 1100us MotorMin floor) sets the
    # clip, i.e. (1040 - 1000) / 1000 = 0.04 of free speed.
    floor01 = (float(model["model"]["minthrottle"]) - 1000.0) / 1000.0
    rotor_speed_min = floor01 * free_rpm * 2.0 * np.pi / 60.0

    d = 0.17
    params = {
        'mass': mass,
        'Ixx': frame["moi"], 'Iyy': frame["moi"], 'Izz': frame["moi"],
        'Ixy': 0.0, 'Iyz': 0.0, 'Ixz': 0.0,
        'num_rotors': 4,
        'rotor_radius': rotor_radius,
        'rotor_pos': {
            'r1': d * np.array([0.70710678118, 0.70710678118, 0]),
            'r2': d * np.array([0.70710678118, -0.70710678118, 0]),
            'r3': d * np.array([-0.70710678118, -0.70710678118, 0]),
            'r4': d * np.array([-0.70710678118, 0.70710678118, 0]),
        },
        'rotor_directions': np.array([1, -1, 1, -1]),
        'rI': np.array([0, 0, 0]),
        'c_Dx': frame["xarea"] * frame["drag_coef"],
        'c_Dy': frame["yarea"] * frame["drag_coef"],
        'c_Dz': frame["zarea"] * frame["drag_coef"],
        # Hover-fit seeds only; the VD subclass overrides thrust physics.
        'k_eta': 5.57e-06,
        'k_m': 1.36e-07,
        'k_d': 0.0, 'k_z': 0.0, 'k_h': 0.0, 'k_flap': 0.0,
        'tau_m': float(esc["fast_ramp_tc_ms"]) * 1e-3,
        'rotor_speed_min': rotor_speed_min,
        'rotor_speed_max': rotor_speed_max,
        'motor_noise_std': 0.0,
        'k_w': 1, 'k_v': 10, 'kp_att': 544, 'kd_att': 46.64,
        # Velocidrone namespace (raw values preserved for the VD subclass).
        'vd_model_id': model_id,
        'vd_from_csv': model["from_csv"],
        'vd_from_jsonc': model["from_jsonc"],
        'vd_model_moi': frame["vd_model_moi"],
        'vd_bf_moi': frame["bf_model_moi"],
        'vd_frame_min_throttle_us': frame["min_throttle_us"],
        'vd_model_min_throttle_us': model["model"]["minthrottle"],
        'vd_prop': dict(prop, dia_m=dia_m, chord_m=chord_m),
        'vd_motor': dict(motor),
        'vd_esc': dict(esc),
        'vd_batt': dict(batt),
        'vd_frame': dict(frame),
        'vd_rate': {'type': model["model"]["rate_type"],
                    'profile': model["model"]["rate_profile"]},
    }
    return params


quad_params = velocidrone_quad_params()
