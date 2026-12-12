"""Deterministic VASP INCAR and ASE Vasp() accuracy validator.

Checks:
  - Raw INCAR parsing (comments, semicolons, duplicate tag detection) OR JSON ASE Vasp() kwargs
  - Authoritative tag existence against local SQLite catalog (VASP Wiki + VTST + VASPsol/++ + MLFF)
  - Fuzzy spelling suggestions for typos/hallucinated tags
  - Version compatibility (VASP 6.5 / 6.4 / 6.3 / 5.4.4) and binary requirements (vasp_ncl, VTST, VASPsol)
  - Enum & numeric domain checks
  - 30+ deterministic cross-tag physics, convergence, and workflow rules
  - PAW ENMAX cross-check against official potpaw.64 table when elements are provided
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

# Special ASE Vasp(...) Python kwargs that are NOT raw INCAR tags
ASE_SPECIAL_KWARGS: dict[str, str] = {
    "XC": "Maps exchange-correlation functional and selects POTCAR family (e.g., 'PBE', 'RPBE', 'PBEsol', 'HSE06').",
    "KPTS": "Generates KPOINTS file mesh or explicit k-points.",
    "GAMMA": "Selects Gamma-centered mesh in KPOINTS when True.",
    "SETUPS": "Selects PAW POTCAR variants (e.g., 'recommended', 'minimal', or dict {'Fe': '_pv'}).",
    "PP": "POTCAR directory prefix (PBE / LDA).",
    "PP_VERSION": "Versioned POTCAR directory suffix (ASE 3.30+, e.g., '64' for potpaw_PBE.64).",
    "LDAU_LUJ": "ASE dictionary mapping element -> {'L': ..., 'U': ..., 'J': ...} into LDAUL/LDAUU/LDAUJ.",
    "COMMAND": "Shell command to launch VASP executable.",
    "DIRECTORY": "Working directory for VASP files.",
    "TXT": "Stdout redirect path.",
    "ATOMS": "ASE Atoms object.",
    "RECIPROCAL": "Use reciprocal coordinates in explicit KPOINTS.",
    "IGNORE_CONSTRAINTS": "Ignore ASE Atoms constraints when writing POSCAR.",
    "CUSTOM": "Custom raw INCAR key-value dict in ASE.",
    "CHARGE": "Net charge offset (ASE translates to NELECT).",
    "SORT": "Sort atoms by species when writing POSCAR.",
    "LABEL": "Calculator label.",
}

# Strict known enum sets for high-risk VASP / VTST / VASPsol / MLFF tags
ENUM_RULES: dict[str, set[str]] = {
    "PREC": {"NORMAL", "ACCURATE", "SINGLE", "LOW", "MEDIUM", "HIGH", "A", "N", "S"},
    "ALGO": {
        "NORMAL", "VERYFAST", "FAST", "ALL", "DAMPED", "EXACT", "CONJUGATE", "SUBROT",
        "EIGENVAL", "NONE", "NOTHING", "CHI", "GW0", "GW", "SCGW0", "SCGW", "QPGW0",
        "QPGW", "G0W0R", "ACFDT", "RPA", "EVGW0", "EVGW", "TDHF", "BSE", "N", "V", "F", "A", "D", "E",
    },
    "ISPIN": {"1", "2"},
    "ISYM": {"-1", "0", "1", "2", "3"},
    "ISIF": {"0", "1", "2", "3", "4", "5", "6", "7", "8"},
    "IBRION": {"-1", "0", "1", "2", "3", "5", "6", "7", "8", "40", "44"},
    "IDIPOL": {"0", "1", "2", "3", "4"},
    "IVDW": {"0", "1", "2", "4", "10", "11", "12", "13", "20", "21", "202", "263"},
    "LMAXMIX": {"2", "4", "6"},
    "MDALGO": {"0", "1", "2", "3", "4", "5", "13"},
    "IOPT": {"0", "1", "2", "3", "4", "7", "8"},
    "ICHAIN": {"0", "1", "2", "3"},
    "ISOL": {"1", "2"},
    "ML_MODE": {"TRAIN", "REFIT", "REFITBAYESIAN", "RUN", "SELECT"},
    "ML_ISTART": {"0", "1", "2", "3", "4"},
    "PRECFOCK": {"LOW", "MEDIUM", "FAST", "NORMAL", "ACCURATE"},
    "LDAUTYPE": {"1", "2", "4"},
}

VASP6_ONLY_TAGS: dict[str, str] = {
    "ML_LMLFF": "6.3",
    "ML_MODE": "6.4",
    "ML_ISTART": "6.3",
    "ML_LFAST": "6.4",
    "ML_OUTBLOCK": "6.4",
    "ML_OUTPUT_MODE": "6.4",
    "EFERMI": "6.4",
    "LH5": "6.3",
    "LPHON_DISPERSION": "6.4",
    "PHON_NSTRUCT": "6.4",
    "LVEL": "6.4",
}


def _to_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    s = str(val).strip().upper().strip(".")
    if s in {"T", "TRUE"}:
        return True
    if s in {"F", "FALSE"}:
        return False
    return None


def _to_float(val: Any) -> Optional[float]:
    try:
        if isinstance(val, bool):
            return None
        s = str(val).strip().replace("D", "E").replace("d", "e")
        return float(s)
    except (ValueError, TypeError):
        return None


def _to_int(val: Any) -> Optional[int]:
    f = _to_float(val)
    if f is None:
        return None
    if abs(f - round(f)) < 1e-9:
        return int(round(f))
    return None


def parse_input_spec(raw_input: str) -> tuple[dict[str, Any], list[str], str]:
    """Parse either a JSON dict (ASE Vasp kwargs) or raw INCAR text.

    Returns (params_upper_dict, duplicate_tags, input_mode).
    """
    text = raw_input.strip()
    if not text:
        return {}, [], "empty"

    # Detect JSON dict (ASE kwargs)
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return {str(k).strip().upper(): v for k, v in obj.items()}, [], "ase_json"
        except json.JSONDecodeError:
            pass

    # Parse raw INCAR lines
    params: dict[str, Any] = {}
    duplicates: list[str] = []
    for raw_line in text.splitlines():
        # Strip comments (# or !)
        line = re.split(r"[#!]", raw_line, maxsplit=1)[0].strip()
        if not line:
            continue
        # Handle semicolon-separated statements on one line
        for stmt in line.split(";"):
            stmt = stmt.strip()
            if not stmt or "=" not in stmt:
                continue
            k, v = stmt.split("=", 1)
            key = k.strip().upper()
            val = v.strip()
            if not key:
                continue
            if key in params:
                duplicates.append(key)
                # VASP reads the FIRST occurrence in INCAR; preserve first value!
            else:
                params[key] = val

    return params, duplicates, "incar"


def validate_vasp_input_spec(
    raw_input: str,
    db_path: Path,
    task: Optional[str] = None,
    vasp_version: str = "6.5",
    elements: Optional[list[str]] = None,
    kpoints_count: Optional[int] = None,
) -> str:
    """Validate an INCAR string or ASE Vasp() JSON kwargs dict with strict accuracy checks."""
    params, duplicates, mode = parse_input_spec(raw_input)
    if not params:
        return (
            "Could not parse any VASP tags from input. Provide either raw `INCAR` text "
            "(e.g. `ENCUT = 520\\nISMEAR = 0`) or a JSON object of ASE `Vasp(...)` kwargs "
            '(e.g. `{"xc": "PBE", "encut": 520, "ismear": 0}`).'
        )

    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    # Load known tags & PAW potentials from SQLite
    known_tags: dict[str, tuple[str, str, str]] = {}  # tag -> (source, min_vasp_version, data_type)
    paw_enmax: dict[str, tuple[str, float]] = {}  # elem -> (potcar, enmax)
    if db_path.exists():
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT tag, source, min_vasp_version, data_type FROM vasp_tags")
        for t, src, mv, dt in cur.fetchall():
            known_tags[t.upper()] = (src, mv or "5.4+", dt)
        cur.execute("SELECT element, recommended_potcar, enmax_ev FROM paw_potentials")
        for el, pot, enmax in cur.fetchall():
            if enmax is not None:
                paw_enmax[el] = (pot, float(enmax))
        conn.close()

    # 1. Duplicate tag check (silent VASP trap!)
    for dup in sorted(set(duplicates)):
        errors.append(
            f"**Duplicate tag `{dup}` in INCAR:** VASP silently reads the FIRST occurrence and ignores subsequent lines — remove the duplicate!"
        )

    # 2. Tag existence, ASE special kwargs, extension detection, and version checks
    sources_used: set[str] = set()
    unknown_tags: list[str] = []
    target_ver_num = _to_float(re.sub(r"^(\d+\.\d+).*$", r"\1", vasp_version.strip())) or 6.5

    for tag, val in params.items():
        if tag in ASE_SPECIAL_KWARGS:
            if mode == "incar":
                errors.append(
                    f"**ASE-only keyword `{tag}` inside raw INCAR:** `{tag}` is an ASE `Vasp(...)` Python argument, NOT a valid VASP INCAR tag! ({ASE_SPECIAL_KWARGS[tag]})"
                )
            else:
                notes.append(f"ASE special kwarg `{tag.lower()}` detected: {ASE_SPECIAL_KWARGS[tag]}")
            continue

        if tag in known_tags:
            src, min_v, _ = known_tags[tag]
            sources_used.add(src)
            # Version check
            if target_ver_num < 6.0 and (tag.startswith("ML_") or tag in VASP6_ONLY_TAGS):
                req_v = VASP6_ONLY_TAGS.get(tag, "6.3")
                errors.append(
                    f"**Version mismatch (`{tag}`):** Requires VASP >= {req_v}, which is NOT supported in target VASP {vasp_version}!"
                )
            elif tag in VASP6_ONLY_TAGS:
                req_v_num = _to_float(VASP6_ONLY_TAGS[tag]) or 6.0
                if target_ver_num < req_v_num:
                    errors.append(
                        f"**Version mismatch (`{tag}`):** Introduced in VASP {VASP6_ONLY_TAGS[tag]}+ (target is VASP {vasp_version})."
                    )
        else:
            unknown_tags.append(tag)

    for ut in unknown_tags:
        sugg = difflib.get_close_matches(ut, list(known_tags.keys()), n=4, cutoff=0.6)
        sugg_str = f" Did you mean: {', '.join(f'`{s}`' for s in sugg)}?" if sugg else ""
        errors.append(f"**Unknown / uncataloged tag `{ut}`:** Not found in VASP Wiki, VTST, or VASPsol/VASPsol++ catalogs.{sugg_str}")

    # Extension notices
    if "vtst" in sources_used:
        notes.append("**VTST Extension Active:** Detected Henkelman VTST tag(s) — ensure your VASP binary is compiled with VTST (`chain.F`).")
    if "vaspsol" in sources_used or "vaspsol_pp" in sources_used:
        notes.append("**VASPsol / VASPsol++ Extension Active:** Ensure your VASP binary is patched with VASPsol / VASPsol++.")
    if {"LNLSOL", "RION_K", "NSOL_K", "NION_COUNT_K"} & set(params) and {"ISOL", "C_MOLAR", "R_ION", "LNLION"} & set(params):
        errors.append(
            "**Conflicting VASPsol branches:** You mixed tags from the older `NLN_KAPPA_R2C535` branch (`LNLSOL`/`RION_K`/`NSOL_K`) with VASPsol++ (`ISOL`/`C_MOLAR`/`R_ION`). Use ONLY the tags parsed by your compiled VASPsol binary!"
        )

    # 3. ASE-specific pitfalls
    if mode == "ase_json":
        if "LREAL" in params and params["LREAL"] is True:
            errors.append(
                "**ASE `lreal=True` pitfall:** In ASE `Vasp(...)`, pass `lreal='Auto'` (string) for real-space projection or `lreal=False` for exact reciprocal space — NOT boolean `True`!"
            )
        if "XC" in params and "GGA" in params:
            warnings.append("**ASE `xc` + `gga` both set:** ASE `xc` already sets `GGA`/`METAGGA`; verify `gga` does not conflict with `xc`.")
        if "KPTS" in params and "KSPACING" in params:
            errors.append("**ASE `kpts` + `kspacing` conflict:** When `kpts` generates a `KPOINTS` file, VASP completely IGNORES `KSPACING`!")

    # 4. Strict enum & basic value checks
    for tag, valid_set in ENUM_RULES.items():
        if tag in params:
            raw_v = str(params[tag]).strip().upper()
            # Normalize integer strings like 2.0 -> 2
            iv = _to_int(params[tag])
            check_v = str(iv) if iv is not None and str(iv) in valid_set else raw_v
            if check_v not in valid_set:
                errors.append(
                    f"**Invalid value `{tag} = {params[tag]}`:** Allowed values are: `{', '.join(sorted(valid_set))}`."
                )

    # 5. Extract parsed numeric/bool values for cross-tag physics rules
    encut = _to_float(params.get("ENCUT"))
    prec = str(params.get("PREC", "NORMAL")).strip().upper()
    algo = str(params.get("ALGO", "NORMAL")).strip().upper()
    ismear = _to_int(params.get("ISMEAR"))
    sigma = _to_float(params.get("SIGMA"))
    ibrion = _to_int(params.get("IBRION"))
    isif = _to_int(params.get("ISIF"))
    nsw = _to_int(params.get("NSW"))
    ediff = _to_float(params.get("EDIFF"))
    ediffg = _to_float(params.get("EDIFFG"))
    potim = _to_float(params.get("POTIM"))
    icharg = _to_int(params.get("ICHARG"))
    isym = _to_int(params.get("ISYM"))
    ispin = _to_int(params.get("ISPIN"))
    ivdw = _to_int(params.get("IVDW"))
    ncore = _to_int(params.get("NCORE"))
    npar = _to_int(params.get("NPAR"))
    mdalgo = _to_int(params.get("MDALGO"))
    iopt = _to_int(params.get("IOPT"))
    ichain = _to_int(params.get("ICHAIN"))
    images = _to_int(params.get("IMAGES"))
    isol = _to_int(params.get("ISOL"))
    lmaxmix = _to_int(params.get("LMAXMIX"))
    idipol = _to_int(params.get("IDIPOL"))

    lreal_raw = str(params.get("LREAL", ".FALSE.")).strip().upper()
    lreal_is_realspace = lreal_raw in {"AUTO", "A", "ON", "O", ".TRUE.", "TRUE", "T"}
    lasph = _to_bool(params.get("LASPH"))
    lhfcalc = _to_bool(params.get("LHFCALC"))
    luse_vdw = _to_bool(params.get("LUSE_VDW"))
    ldau = _to_bool(params.get("LDAU"))
    lsorbit = _to_bool(params.get("LSORBIT"))
    lnoncollinear = _to_bool(params.get("LNONCOLLINEAR"))
    ldipol = _to_bool(params.get("LDIPOL"))
    lclimb = _to_bool(params.get("LCLIMB"))
    lnebcell = _to_bool(params.get("LNEBCELL"))
    lsol = _to_bool(params.get("LSOL"))
    lnlsol = _to_bool(params.get("LNLSOL"))
    lrhob = _to_bool(params.get("LRHOB"))
    lelf = _to_bool(params.get("LELF"))
    lepsilon = _to_bool(params.get("LEPSILON"))
    lvtot = _to_bool(params.get("LVTOT"))
    lvhar = _to_bool(params.get("LVHAR"))
    laechg = _to_bool(params.get("LAECHG"))
    ml_lmlff = _to_bool(params.get("ML_LMLFF"))
    ml_mode = str(params.get("ML_MODE", "")).strip().upper()
    metagga = str(params.get("METAGGA", "")).strip().upper()
    task_norm = (task or "").strip().lower()

    # --- PAW ENMAX cross-check if elements provided ---
    if elements and paw_enmax:
        matched_enmax = []
        missing_el = []
        for el in elements:
            el_clean = el.strip().capitalize()
            if el_clean in paw_enmax:
                matched_enmax.append((el_clean, paw_enmax[el_clean][0], paw_enmax[el_clean][1]))
            else:
                missing_el.append(el)
        if matched_enmax:
            max_el, max_pot, max_e = max(matched_enmax, key=lambda x: x[2])
            rec_13 = round(max_e * 1.3, 1)
            notes.append(
                f"**PAW `ENMAX` Check (`potpaw.64`):** Highest recommended `ENMAX` among {', '.join(e[0] for e in matched_enmax)} is `{max_pot}` = `{max_e} eV` (`1.3 × ENMAX = {rec_13} eV`)."
            )
            if encut is not None:
                if encut < max_e:
                    errors.append(
                        f"**`ENCUT = {encut} eV` is BELOW `ENMAX` (`{max_e} eV` for `{max_pot}`):** Severe basis-set under-convergence!"
                    )
                elif isif == 3 and encut < max_e * 1.29:
                    errors.append(
                        f"**Pulay Stress Risk (`ISIF=3` with `ENCUT={encut} eV`):** For cell/volume relaxation, `ENCUT` MUST be >= `1.3 × max(ENMAX) = {rec_13} eV` (for `{max_pot}`)!"
                    )
            else:
                warnings.append(
                    f"**`ENCUT` not explicitly set:** VASP defaults to `1.0 × max(ENMAX)` (`{max_e} eV`), which is TOO LOW for `ISIF=3` (need >= `{rec_13} eV`) and breaks energy consistency across different species!"
                )
        if ldau and "LDAU_LUJ" not in params:
            for arr_tag in ("LDAUL", "LDAUU", "LDAUJ"):
                if arr_tag in params:
                    n_vals = len(str(params[arr_tag]).split())
                    if n_vals != len(elements):
                        errors.append(
                            f"**`{arr_tag}` length mismatch:** Found {n_vals} values for {len(elements)} elements ({elements}) — must match POTCAR species count!"
                        )

    # --- Smearing rules ---
    if ismear == -5:
        if ibrion in {1, 2, 3} and (nsw is None or nsw > 0):
            warnings.append(
                "**`ISMEAR = -5` during ionic relaxation:** Blöchl tetrahedron method is NOT variational for metallic forces during relaxation — use `ISMEAR = 1` (metals) or `ISMEAR = 0` (insulators/semiconductors) during relaxation, and switch to `ISMEAR = -5` for the final static SCF!"
            )
        if kpoints_count is not None and kpoints_count < 4:
            errors.append(
                f"**`ISMEAR = -5` with `kpoints_count = {kpoints_count}`:** Tetrahedron method CRASHES with fewer than 4 k-points! Use `ISMEAR = 0, SIGMA = 0.05` (or `0.01` for molecules)."
            )
        if task_norm in {"gas_molecule", "slab_relax", "bands"}:
            errors.append(
                f"**`ISMEAR = -5` incompatible with task `{task_norm}`:** Fails on 1x1x1 molecules, MxNx1 2D slabs, and 1D Line-mode band structures! Use `ISMEAR = 0`."
            )
    if ismear is not None and ismear >= 1 and task_norm in {"gas_molecule", "defect", "hse06"}:
        warnings.append(
            f"**Methfessel-Paxton (`ISMEAR = {ismear}`) for `{task_norm}`:** Use `ISMEAR = 0` (Gaussian, `SIGMA = 0.01-0.05`) for molecules, defects, and semiconductors!"
        )
    if sigma is not None and sigma > 0.25:
        warnings.append(f"**Large `SIGMA = {sigma} eV`:** Risk of large electronic entropy `T*S` (> 1 meV/atom); typically keep <= 0.2 eV for metals and <= 0.05 eV for insulators.")

    # --- Ionic relaxation / ISIF / NSW rules ---
    if isif == 3:
        if task_norm in {"slab_relax", "gas_molecule", "defect", "work_function", "vaspsol", "vaspsol_pp", "constant_potential"}:
            errors.append(
                f"**`ISIF = 3` forbidden for `{task_norm}`:** Relaxing cell volume/shape destroys slab vacuum layers, gas boxes, and defect supercell references! Use `ISIF = 2`."
            )
        if prec not in {"ACCURATE", "A"}:
            warnings.append("**`ISIF = 3` without `PREC = Accurate`:** Coarse FFT grids increase Pulay stress errors — set `PREC = Accurate`.")
        if lreal_is_realspace:
            errors.append("**`ISIF = 3` with `LREAL = Auto`:** Real-space projection introduces stress tensor noise that corrupts lattice constants! Set `LREAL = .FALSE.`.")

    if ibrion in {1, 2, 3, 5, 6, 7, 8} and nsw == 0:
        errors.append(
            f"**`IBRION = {ibrion}` with `NSW = 0`:** Setting `NSW = 0` disables ionic updates AND finite-difference/DFPT Hessian loops! Set `NSW >= 1` (e.g. `100` for relaxation, `1` for `IBRION=5/6/8`)."
        )

    if ediff is not None and ediff >= 1e-4 and (ibrion in {1, 2, 3, 5, 6, 7, 8} or task_norm in {"freq", "dimer", "lanczos", "bulk_relax", "slab_relax"}):
        warnings.append(f"**Loose `EDIFF = {ediff}`:** Default `1E-4` causes noisy forces; use `1E-6` for relaxations and `1E-7`–`1E-8` for frequencies/Dimer/phonons.")

    # --- Non-SCF ICHARG=11 rules ---
    if icharg == 11:
        if nsw is not None and nsw > 0:
            errors.append("**`ICHARG = 11` with `NSW > 0`:** NEVER run ionic relaxation with a fixed non-SCF charge density! Set `NSW = 0` and `IBRION = -1`.")
        if lhfcalc:
            errors.append("**`ICHARG = 11` with `LHFCALC = .TRUE.`:** Hybrid functionals depend on Kohn-Sham orbitals (`WAVECAR`), NOT just `CHGCAR` — use zero-weight k-points in a single SCF instead!")

    # --- Hybrid functional rules ---
    if lhfcalc:
        if algo in {"FAST", "VERYFAST", "F", "V"}:
            errors.append(f"**`LHFCALC = .TRUE.` with `ALGO = {algo}`:** RMM-DIIS is UNSTABLE with exact exchange! Use `ALGO = All` or `ALGO = Damped` (with `TIME = 0.4`).")
        if lasph is not True:
            warnings.append("**`LHFCALC = .TRUE.` without `LASPH = .TRUE.`:** Strongly recommended to set `LASPH = .TRUE.` for accurate hybrid PAW energies.")

    # --- Meta-GGA rules ---
    if metagga and metagga != "NONE":
        if metagga == "R2SCAN" and target_ver_num < 6.2:
            errors.append(f"**`METAGGA = R2SCAN` requires VASP >= 6.2** (target version is {vasp_version}).")
        if lasph is not True:
            errors.append(f"**`METAGGA = {metagga}` without `LASPH = .TRUE.`:** Aspherical PAW gradient corrections are MANDATORY for meta-GGAs!")
        if algo in {"FAST", "VERYFAST", "F", "V"}:
            warnings.append(f"**`METAGGA = {metagga}` with `ALGO = {algo}`:** Meta-GGAs often fail with `ALGO = Fast` — switch to `ALGO = All` or `Normal`.")
        if prec not in {"ACCURATE", "A"}:
            warnings.append(f"**`METAGGA = {metagga}` without `PREC = Accurate`:** Kinetic energy density requires dense FFT grids (`PREC = Accurate`).")
        if metagga in {"R2SCAN", "SCAN"} and ivdw in {11, 12}:
            warnings.append(f"**`METAGGA = {metagga}` with `IVDW = {ivdw}`:** Default PBE D3 parameters are NOT tuned for {metagga}; prefer `r2SCAN+rVV10` (`LUSE_VDW=.TRUE., BPARAM=11.95, CPARAM=0.0093`) or `IVDW = 13` (DFT-D4 in VASP 6.4+).")

    # --- Dispersion rules ---
    if ivdw and ivdw > 0 and luse_vdw:
        errors.append(f"**Double-counted dispersion (`IVDW = {ivdw}` AND `LUSE_VDW = .TRUE.`):** Choose EITHER pairwise DFT-D3/D4 (`IVDW`) OR nonlocal vdW-DF/rVV10 (`LUSE_VDW`), never both!")
    if ivdw == 13 and target_ver_num < 6.4:
        errors.append(f"**`IVDW = 13` (DFT-D4) requires VASP >= 6.4** (target version is {vasp_version}).")

    # --- DFT+U rules ---
    if ldau:
        has_luj = ("LDAU_LUJ" in params) or ({"LDAUL", "LDAUU", "LDAUJ"} <= set(params))
        if not has_luj:
            errors.append("**`LDAU = .TRUE.` missing `LDAUL`, `LDAUU`, `LDAUJ`:** Specify all three arrays (or `ldau_luj` in ASE) matching POTCAR species order.")
        if lasph is not True:
            errors.append("**`LDAU = .TRUE.` without `LASPH = .TRUE.`:** Aspherical PAW contributions are MANDATORY for accurate DFT+U energies!")
        if lmaxmix is None or lmaxmix < 4:
            errors.append("**`LDAU = .TRUE.` without `LMAXMIX = 4` (d-electrons) or `6` (f-electrons):** Default `LMAXMIX = 2` omits on-site d/f density mixing and corrupts DFT+U convergence!")

    # --- SOC / Noncollinear rules ---
    if lsorbit or lnoncollinear:
        notes.append("**Noncollinear / SOC Binary Required:** MUST execute with **`vasp_ncl`** (`vasp_std` cannot run `LSORBIT`/`LNONCOLLINEAR`!).")
        if lsorbit and (isym is None or isym not in {-1, 0}):
            errors.append("**`LSORBIT = .TRUE.` without `ISYM = -1` (or `0`):** Crystal symmetry MUST be disabled for spin-orbit coupling!")
        if ispin == 2:
            warnings.append("**`ISPIN = 2` with `LSORBIT`/`LNONCOLLINEAR`:** VASP ignores `ISPIN = 2` in noncollinear mode; ensure `MAGMOM` has **3*N_atoms** entries `(mx my mz)` per atom!")
        if lsorbit and _to_bool(params.get("GGA_COMPAT")) is not False:
            warnings.append("**`LSORBIT = .TRUE.` without `GGA_COMPAT = .FALSE.`:** VASP Wiki recommends `GGA_COMPAT = .FALSE.` for accurate SOC/MAE symmetry.")

    # --- Parallelization rules ---
    if ncore is not None and npar is not None:
        errors.append(f"**Conflicting parallelization (`NCORE = {ncore}` AND `NPAR = {npar}`):** NEVER set both `NCORE` and `NPAR` simultaneously — keep only `NCORE`!")
    if ncore is not None and ncore > 1:
        if ibrion == 8:
            errors.append(f"**`NCORE = {ncore}` with `IBRION = 8` (DFPT):** VASP DFPT is incompatible with `NCORE > 1` — remove `NCORE` (or set `NCORE = 1`) and parallelize with `KPAR`.")
        if lelf:
            errors.append(f"**`NCORE = {ncore}` with `LELF = .TRUE.`:** VASP ELF calculation requires `NCORE = 1` (omit `NCORE`/`NPAR`)!")
        if lepsilon:
            warnings.append(f"**`NCORE = {ncore}` with `LEPSILON = .TRUE.`:** Linear-response dielectric tensor often requires `NCORE = 1` — verify your VASP build or omit `NCORE`.")

    # --- Electrostatics & Work function rules ---
    if ldipol and (idipol is None or idipol not in {1, 2, 3, 4}):
        errors.append("**`LDIPOL = .TRUE.` without valid `IDIPOL`:** Set `IDIPOL = 3` (z-normal slab) or `IDIPOL = 4` (3D molecule).")
    if ldipol and lsol and "NELECT" in params:
        warnings.append("**`LDIPOL = .TRUE.` combined with charged VASPsol (`NELECT`):** Do NOT use vacuum dipole correction on net-charged electrolyte cells — use a symmetric slab instead!")
    if lvtot and not lvhar and task_norm in {"work_function", "defect", "constant_potential"}:
        errors.append(f"**`LVTOT = .TRUE.` used for `{task_norm}`:** `LVTOT` includes slow-converging `V_xc`! Use **`LVHAR = .TRUE.`** for pure electrostatic `LOCPOT`!")

    # --- VTST rules (CI-NEB, SS-NEB, Dimer, Lanczos, DynMat, IOPT) ---
    vtst_active = (iopt is not None and iopt > 0) or (ichain is not None and ichain in {1, 2, 3}) or bool(lclimb) or bool(lnebcell)
    if (iopt is not None and iopt > 0) or (ichain is not None and ichain in {1, 2, 3}):
        if ibrion != 3 or potim != 0:
            errors.append(
                f"**VTST Optimizer / Method Requirement (`IOPT={iopt}`, `ICHAIN={ichain}`):** MUST set **`IBRION = 3`** AND **`POTIM = 0`** so VASP does not move atoms on top of VTST!"
            )
    if vtst_active or (images is not None and images > 0):
        if ibrion == 2:
            errors.append("**`IBRION = 2` with NEB / VTST:** VASP Conjugate-Gradient line search uses total energy, which is INCONSISTENT with projected NEB/Dimer forces! Use `IBRION = 3, POTIM = 0` + VTST `IOPT = 1/2/3/7`.")
        if ediffg is not None and ediffg >= 0:
            errors.append(f"**Non-negative `EDIFFG = {ediffg}` with VTST/NEB:** `EDIFFG` MUST be NEGATIVE (force criterion in eV/Å, e.g. `-0.03` or `-0.01`)!")
        if ediffg is None:
            warnings.append("**`EDIFFG` not set with VTST/NEB:** Explicitly set negative `EDIFFG` (e.g. `-0.03` for CI-NEB, `-0.02` for Dimer, `-1E-8` for DynMat).")
    if ichain in {2, 3}:
        if ediff is None or ediff > 1e-6:
            errors.append(f"**VTST Dimer/Lanczos (`ICHAIN = {ichain}`) with loose `EDIFF`:** Finite-difference curvature (`DDR=0.005` / `SDR=0.001`) requires tight `EDIFF = 1E-7` or `1E-8`!")
        if lreal_is_realspace:
            errors.append(f"**VTST Dimer/Lanczos (`ICHAIN = {ichain}`) with `LREAL = Auto`:** Real-space projection noise corrupts curvature! Set `LREAL = .FALSE.`.")
    if lnebcell and isif != 3:
        errors.append("**Solid-State NEB (`LNEBCELL = .TRUE.`) without `ISIF = 3`:** SS-NEB requires `ISIF = 3` (plus `IBRION = 3`, `POTIM = 0`, `IOPT = 3` or `7`)!")

    # --- VASPsol / VASPsol++ rules ---
    if lsol:
        if prec not in {"ACCURATE", "A"}:
            warnings.append("**`LSOL = .TRUE.` without `PREC = Accurate`:** Cavitation energy requires fine FFT grids — set `PREC = Accurate` and high `ENCUT` (>=450-500 eV)!")
        if lrhob and (nsw is None or nsw > 0):
            warnings.append("**`LRHOB = .TRUE.` during ionic steps:** VASPsol writes `RHOB` on EVERY single SCF iteration — disable during relaxation and run a separate static step!")
        if isol == 2 and (_to_float(params.get("C_MOLAR")) or 0.0) > 0 and "R_ION" not in params:
            errors.append("**VASPsol++ (`ISOL = 2`, `C_MOLAR > 0`) missing `R_ION`:** Default ionic radius equals small solvent radius and causes steric blow-up — explicitly set `R_ION = 4.0` (2.0-4.0 Å)!")
        if lnlsol and "RION_K" not in params:
            errors.append("**Nonlinear VASPsol (`LNLSOL = .TRUE.`) missing `RION_K`:** Leaving `RION_K` at its default (~500 Å) causes ionic screening divergence — explicitly set `RION_K`!")
        if "NELECT" in params:
            has_electrolyte = ((_to_float(params.get("LAMBDA_D_K")) or 0.0) > 0) or ((_to_float(params.get("C_MOLAR")) or 0.0) > 0) or ("NION_K" in params)
            if not has_electrolyte:
                errors.append("**Charged VASPsol cell (`LSOL = .TRUE.` + `NELECT`) without electrolyte screening:** Set `LAMBDA_D_K = 3.04` (or `ISOL = 2, C_MOLAR = 1.0, R_ION = 4.0`) so counter-ions neutralize the slab charge!")

    # --- AIMD & MLFF rules ---
    if ibrion == 0:
        if isym != 0:
            errors.append("**MD (`IBRION = 0`) without `ISYM = 0`:** Crystal symmetry MUST be turned off (`ISYM = 0`) for molecular dynamics!")
        if isif == 3 and mdalgo != 3:
            errors.append(f"**NpT MD (`IBRION = 0, ISIF = 3`) with `MDALGO = {mdalgo}`:** NpT requires Langevin thermostat **`MDALGO = 3`** (with `LANGEVIN_GAMMA`, `LANGEVIN_GAMMA_L`, `PMASS`)! Nosé-Hoover (`MDALGO = 2`) only supports NVT.")
        if potim is not None and potim >= 1.5 and elements and any(e.strip().upper() == "H" for e in elements):
            errors.append(f"**MD timestep `POTIM = {potim} fs` with Hydrogen:** Too large for O-H/C-H vibrations — reduce to `0.5` fs (or `<= 1.0` fs with H mass = 3 amu)!")
    if ml_lmlff:
        if "ML_MODE" in params and "ML_ISTART" in params:
            warnings.append("**Both `ML_MODE` and `ML_ISTART` set:** In VASP 6.4+, use `ML_MODE` alone to avoid conflicting overrides.")
        if ml_mode == "RUN" and (nsw or 0) >= 10000 and "ML_OUTBLOCK" not in params:
            warnings.append("**Long MLFF run (`NSW >= 10000`) without `ML_OUTBLOCK`:** Set `ML_OUTBLOCK = 50` or `100` to avoid massive XDATCAR/OUTCAR disk I/O!")

    # --- Vibrational frequency rules (IBRION=5/6) ---
    if ibrion in {5, 6}:
        if potim is None or potim >= 0.1:
            errors.append(f"**Finite-difference Hessian (`IBRION = {ibrion}`) with `POTIM = {potim or 'default (0.5)'} Å`:** Displacement is way too large! Set `POTIM = 0.015` (0.01-0.02 Å) and `NFREE = 2`.")
        if lreal_is_realspace:
            errors.append(f"**Frequencies (`IBRION = {ibrion}`) with `LREAL = Auto`:** Egg-box noise causes spurious imaginary frequencies! Set `LREAL = .FALSE.`.")
        if ediff is None or ediff > 1e-6:
            warnings.append(f"**Frequencies (`IBRION = {ibrion}`) with loose `EDIFF`:** Set `EDIFF = 1E-7` or `1E-8` for an accurate Hessian.")

    # --- Task-specific missing-tag completeness checks ---
    task_missing: list[str] = []
    if task_norm == "bader" and not laechg:
        task_missing.append("`LAECHG = .TRUE.` (required to generate AECCAR0+AECCAR2 for Bader partitioning)")
    elif task_norm == "work_function" and not lvhar:
        task_missing.append("`LVHAR = .TRUE.` (required for electrostatic vacuum plateau in LOCPOT)")
    elif task_norm == "dos":
        if icharg != 11 and not lhfcalc:
            task_missing.append("`ICHARG = 11` (for non-SCF dense-mesh DOS from Stage 1 CHGCAR)")
        if "LORBIT" not in params:
            task_missing.append("`LORBIT = 11` (for lm-projected PDOS)")
    elif task_norm == "freq" and ibrion not in {5, 6, 7, 8} and ichain != 1:
        task_missing.append("`IBRION = 5` + `NFREE = 2` + `POTIM = 0.015` (or `IBRION = 8` for bulk DFPT)")
    elif task_norm == "hse06" and not lhfcalc:
        task_missing.append("`LHFCALC = .TRUE.`, `HFSCREEN = 0.2`, `AEXX = 0.25`, `ALGO = All/Damped`")
    elif task_norm in {"vaspsol", "vaspsol_pp", "constant_potential"} and not lsol:
        task_missing.append("`LSOL = .TRUE.` (master solvation switch)")
    elif task_norm in {"mlff_train", "mlff_refit", "mlff_run"} and not ml_lmlff:
        task_missing.append("`ML_LMLFF = .TRUE.` and `ML_MODE = train | refit | run`")

    for tm in task_missing:
        errors.append(f"**Missing required tag for `{task_norm}`:** {tm}")

    # Format final audit report
    verdict = "PASS" if not errors and not warnings else ("PASS WITH WARNINGS" if not errors else "FAIL — FIX ERRORS BEFORE RUNNING")
    lines = [
        f"# VASP Input Accuracy Audit — **{verdict}**",
        f"- **Input Format:** `{mode}` ({len(params)} parameters parsed)",
        f"- **Target VASP Baseline:** `v{vasp_version}`" + (f" | **Declared Task:** `{task}`" if task else ""),
    ]

    if errors:
        lines.append(f"\n## Critical Errors ({len(errors)})")
        for e in errors:
            lines.append(f"- [ERROR] {e}")

    if warnings:
        lines.append(f"\n## Accuracy Warnings ({len(warnings)})")
        for w in warnings:
            lines.append(f"- [WARN] {w}")

    if notes:
        lines.append("\n## Environment & Verification Notes")
        for n in notes:
            lines.append(f"- {n}")

    if not errors and not warnings:
        lines.append("\nAll checked tags exist in authoritative catalogs and passed version, enum, and cross-tag physics checks.")

    return "\n".join(lines)
