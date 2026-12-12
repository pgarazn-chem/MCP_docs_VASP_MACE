"""MCP_docs_VASP_MACE — Authoritative FastMCP Server for VASP, MACE & ASE.

Accuracy-first multi-tier retrieval and validation server:
  - Tier 1: Live Python introspection (`inspect_python`) for ASE and MACE (with offline DB fallback).
  - Tier 2A: Hybrid VASP Wiki + VTST + VASPsol/VASPsol++ + VASP MLFF tag lookup (`lookup_vasp_tag`),
             reverse task-to-tag finder (`find_tags_for_task`), official potpaw.64 PAW potential
             lookup (`lookup_paw_potential`), and file format reference (`lookup_vasp_file`).
  - Tier 2B: Deterministic INCAR / ASE Vasp() accuracy validator (`validate_vasp_input`) and
             multi-stage workflow blueprints (`get_workflow_blueprint`) across all 5 domains.
  - Tier 2C: Updated MACE foundation model & VASP-to-MACE fine-tuning registry (`lookup_mace_model`).
  - Tier 3: SQLite FTS5 full-text search (`search_docs`) with optional live VASP Wiki fallback.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Literal, Optional

from fastmcp import FastMCP
from packaging.version import parse as parse_version

from sync_vasp_wiki import fetch_live_vasp_wiki_tag, search_live_vasp_wiki
from validator import validate_vasp_input_spec

DB_PATH = Path(__file__).parent / "vasp_mace_docs.db"

mcp = FastMCP(
    name="MCP_docs_VASP_MACE (VASP 6.4-6.5, VTST, VASPsol/++, MLFF, MACE & ASE)",
)


# ---------------------------------------------------------------------------
# Metadata & Environment Detection
# ---------------------------------------------------------------------------
def get_db_metadata() -> dict[str, str]:
    if not DB_PATH.exists():
        return {}
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT key, value FROM db_metadata")
        rows = cur.fetchall()
        conn.close()
        return dict(rows)
    except Exception:
        return {}


def detect_simulation_environment() -> dict:
    metadata = get_db_metadata()
    ref_vasp = metadata.get("vasp_reference_version", "6.5.0")
    ref_ase = metadata.get("ase_reference_version", "3.30.0")
    ref_mace = metadata.get("mace_reference_version", "0.3.10+")

    report: dict = {
        "database_baseline": {
            "vasp_reference_version": ref_vasp,
            "ase_reference_version": ref_ase,
            "mace_reference_version": ref_mace,
            "last_seeded": metadata.get("last_seeded", "unknown"),
            "last_wiki_sync": metadata.get("last_wiki_sync", "not synced yet"),
        },
        "installed": {},
        "warnings": [],
        "notes": [],
    }

    # 1. ASE
    try:
        import ase

        ase_ver = getattr(ase, "__version__", "unknown")
        report["installed"]["ase"] = {"version": ase_ver, "status": "installed"}
        try:
            if parse_version(ase_ver) < parse_version(ref_ase):
                report["warnings"].append(
                    f"Installed ASE (v{ase_ver}) is older than database baseline (v{ref_ase})."
                )
            else:
                report["notes"].append(f"ASE v{ase_ver} matches or exceeds database baseline (v{ref_ase}).")
        except Exception:
            pass
    except ImportError:
        report["installed"]["ase"] = {"version": None, "status": "missing"}
        report["warnings"].append("ASE is not installed in the active Python environment.")

    # 2. MACE & optional GPU extensions
    try:
        import mace

        mace_ver = getattr(mace, "__version__", "installed")
        has_cueq = importlib.util.find_spec("cuequivariance") is not None
        has_dftd3 = importlib.util.find_spec("torch_dftd") is not None
        report["installed"]["mace"] = {
            "version": mace_ver,
            "status": "installed",
            "cuequivariance": has_cueq,
            "torch_dftd3": has_dftd3,
        }
        report["notes"].append(
            f"MACE v{mace_ver} installed (cuEquivariance={has_cueq}, torch-dftd3={has_dftd3})."
        )
    except ImportError:
        report["installed"]["mace"] = {"version": None, "status": "offline_registry"}
        report["notes"].append(
            f"MACE is not installed locally; operating in authoritative database registry mode (baseline {ref_mace})."
        )

    # 3. Local VASP binaries & POTCAR environment
    found_vasp = {}
    for b in ("vasp_std", "vasp_gam", "vasp_ncl"):
        p = shutil.which(b)
        if p:
            found_vasp[b] = p
    vasp_pp_path = os.environ.get("VASP_PP_PATH")
    vasp_pp_ver = os.environ.get("VASP_PP_VERSION")

    report["installed"]["vasp"] = {
        "binaries": found_vasp,
        "status": "installed" if found_vasp else "remote_authoring",
        "vasp_pp_path": vasp_pp_path,
        "vasp_pp_version": vasp_pp_ver,
    }
    if found_vasp:
        report["notes"].append(f"Detected local VASP binaries: {', '.join(found_vasp.keys())}.")
        if "vasp_ncl" not in found_vasp:
            report["notes"].append("Note: `vasp_ncl` not found in PATH (required for LSORBIT/LNONCOLLINEAR).")
    else:
        report["notes"].append(
            f"No local VASP binaries in PATH — operating in HPC authoring/validation mode (baseline VASP {ref_vasp})."
        )
    if vasp_pp_path:
        report["notes"].append(f"`VASP_PP_PATH` is set to `{vasp_pp_path}` (VASP_PP_VERSION={vasp_pp_ver or 'unset'}).")

    return report


@mcp.tool()
def check_simulation_environment() -> str:
    """Checks installed simulation software (VASP binaries, VASP_PP_PATH, ASE, MACE,
    cuEquivariance, torch-dftd3) and reports database baseline and VASP Wiki sync freshness.
    """
    env = detect_simulation_environment()
    base = env["database_baseline"]
    inst = env["installed"]

    lines = [
        "# MCP_docs_VASP_MACE Environment & Database Status\n",
        "**Database Baseline & Sync:**",
        f"- VASP Baseline: `v{base['vasp_reference_version']}` (covers 6.4–6.5 + 5.4.4 compatibility notes, VTST, VASPsol/VASPsol++, VASP MLFF)",
        f"- ASE Baseline: `v{base['ase_reference_version']}`",
        f"- MACE Baseline: `v{base['mace_reference_version']}`",
        f"- Last Curated Seed: `{base['last_seeded']}` | Last VASP Wiki Sync: `{base['last_wiki_sync']}`\n",
        "---",
        "### Detected Local Software\n",
    ]

    v_info = inst["vasp"]
    if v_info["binaries"]:
        bins_str = ", ".join(f"`{k}` (`{v}`)" for k, v in v_info["binaries"].items())
        lines.append(f"- **VASP Binaries:** {bins_str}")
    else:
        lines.append("- **VASP Binaries:** `None in PATH` *(Remote HPC Authoring & Validation Mode)*")
    lines.append(f"- **VASP_PP_PATH:** `{v_info['vasp_pp_path'] or 'Not set'}`")
    lines.append(f"- **ASE (Python):** `v{inst['ase'].get('version') or 'Not installed'}`")

    m_info = inst["mace"]
    if m_info["status"] == "installed":
        lines.append(
            f"- **MACE (Python):** `v{m_info['version']}` (cuEquivariance: `{m_info['cuequivariance']}`, torch-dftd3: `{m_info['torch_dftd3']}`)"
        )
    else:
        lines.append("- **MACE (Python):** `Not installed` *(Authoritative Registry Mode)*")

    if env["warnings"]:
        lines.append("\n### Warnings")
        for w in env["warnings"]:
            lines.append(f"- **[WARN]** {w}")
    if env["notes"]:
        lines.append("\n### Notes")
        for n in env["notes"]:
            lines.append(f"- {n}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier 1: Real-Time Python Code Introspection (ASE & MACE)
# ---------------------------------------------------------------------------
@mcp.tool()
def inspect_python(target: str) -> str:
    """Performs live Python introspection on classes, functions, or modules in ASE and MACE
    (e.g. 'ase.calculators.vasp.Vasp', 'ase.io.vasp.read_vasp', 'ase.filters.FrechetCellFilter',
    'ase.optimize.BFGS', 'ase.mep.NEB', 'mace.calculators.mace_mp', 'mace.calculators.MACECalculator').

    Falls back to the authoritative local MACE registry if `mace-torch` is not installed locally.
    """
    target = target.strip().rstrip(".")
    if not target:
        target = "ase"

    # Convenient auto-prefixing
    if not target.startswith(("ase", "mace", ".")):
        if target in {"Vasp", "Vasp2"}:
            target = f"ase.calculators.vasp.{target}"
        elif target.startswith(("Atoms", "io", "build", "calculators", "optimize", "filters", "mep", "neb", "constraints")):
            target = f"ase.{target}"
        elif target.startswith(("mace_", "MACECalculator")):
            target = f"mace.calculators.{target}"

    try:
        parts = target.split(".")
        if len(parts) == 1:
            obj = importlib.import_module(parts[0])
        else:
            mod_name = ".".join(parts[:-1])
            attr_name = parts[-1]
            try:
                mod = importlib.import_module(mod_name)
                obj = getattr(mod, attr_name)
            except (ImportError, AttributeError):
                obj = importlib.import_module(target)

        doc = inspect.getdoc(obj) or "No docstring available."
        file_path = inspect.getfile(obj) if hasattr(obj, "__file__") else "builtin/compiled"
        lines = [f"# Python Introspection: `{target}`", f"- **Location:** `{file_path}`"]

        if inspect.isclass(obj):
            lines.append("- **Type:** Class")
            try:
                lines.append(f"- **Signature:** `{target}{inspect.signature(obj)}`")
            except (ValueError, TypeError):
                pass
            methods = [m for m, _ in inspect.getmembers(obj, predicate=inspect.isfunction) if not m.startswith("_")]
            if methods:
                sample = ", ".join(f"`{m}()`" for m in methods[:18])
                if len(methods) > 18:
                    sample += f" ... (+{len(methods) - 18} more)"
                lines.append(f"- **Public Methods:** {sample}")
        elif inspect.isroutine(obj):
            lines.append("- **Type:** Function / Callable")
            try:
                lines.append(f"- **Signature:** `{target}{inspect.signature(obj)}`")
            except (ValueError, TypeError):
                pass
        elif inspect.ismodule(obj):
            lines.append("- **Type:** Module")
            pub = [m for m in getattr(obj, "__all__", dir(obj)) if not m.startswith("_")]
            if pub:
                sample = ", ".join(f"`{m}`" for m in pub[:22])
                if len(pub) > 22:
                    sample += f" ... (+{len(pub) - 22} more)"
                lines.append(f"- **Exported Members:** {sample}")

        if len(doc) > 4500:
            doc = doc[:4500] + "\n... [truncated]"
        lines.append(f"\n## Docstring\n{doc}")
        return "\n".join(lines)

    except Exception as live_err:
        leaf = target.split(".")[-1].lower()
        if DB_PATH.exists():
            try:
                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                cur.execute(
                    """
                    SELECT model_name, model_type, architecture, elements, default_dtype,
                           recommended_cutoff, url, description, usage_snippet
                    FROM mace_models
                    WHERE LOWER(model_name) = ? OR LOWER(model_name) = ?
                    """,
                    (target.lower(), leaf),
                )
                row = cur.fetchone()
                conn.close()
                if row:
                    m_name, m_type, arch, elem, dtype, cutoff, url, desc, snippet = row
                    return (
                        f"# Authoritative Offline Registry: `{m_name}`\n"
                        f"> Live module unavailable ({type(live_err).__name__}); served from local registry.\n\n"
                        f"- **Category:** `{m_type}` | **Architecture:** {arch}\n"
                        f"- **Elements:** {elem} | **Precision:** `{dtype}` | **Cutoff:** `{cutoff}`\n"
                        f"- **Source:** {url}\n\n"
                        f"## Overview\n{desc}\n\n"
                        f"## Usage\n```python\n{snippet}\n```"
                    )
            except Exception:
                pass

        return (
            f"Error inspecting `{target}`: {type(live_err).__name__}: {live_err}\n"
            "Tip: Try `'ase.calculators.vasp.Vasp'`, `'ase.io.vasp'`, `'ase.filters.FrechetCellFilter'`, "
            "`'ase.optimize.BFGS'`, or call `lookup_mace_model()` for MACE symbols."
        )


# ---------------------------------------------------------------------------
# Tier 2A: Authoritative VASP / VTST / VASPsol / MLFF Tag Lookup (+ Live Fallback)
# ---------------------------------------------------------------------------
def _format_tag_row(row: tuple, include_full_wiki: bool = False) -> str:
    (
        tag, source, category, data_type, allowed_values, default_val, units,
        min_ver, summary, full_wiki, warnings, related_json, ase_param, is_curated, wiki_url,
    ) = row
    source_labels = {
        "vasp_wiki": "Official VASP Wiki",
        "vtst": "Henkelman VTST Tools",
        "vaspsol": "VASPsol",
        "vaspsol_pp": "VASPsol++ / Nonlinear VASPsol",
    }
    badge = " [Curated Overlay]" if is_curated else ""
    unit_part = f" | **Units:** `{units}`" if units and units != "None" else ""

    lines = [
        f"### INCAR Tag: `{tag}`{badge}",
        f"- **Source:** {source_labels.get(source, source)} | **Category:** `{category}` | **Min Version:** `{min_ver}`",
        f"- **Type:** `{data_type}` | **Default:** `{default_val}`{unit_part}",
        f"- **Allowed Values:** `{allowed_values}`",
    ]
    if ase_param:
        lines.append(f"- **ASE `Vasp(...)` Kwarg:** `{ase_param}`")
    if wiki_url:
        lines.append(f"- **Reference:** {wiki_url}")

    lines.append(f"\n**Summary:**\n{summary.strip()}")

    if warnings and warnings.strip():
        lines.append(f"\n**Critical Gotchas & Warnings:**\n{warnings.strip()}")

    if related_json:
        try:
            rel = json.loads(related_json)
            if rel:
                lines.append("\n**Related Tags:** " + ", ".join(f"`{r}`" for r in rel[:14]))
        except Exception:
            pass

    if include_full_wiki and full_wiki and full_wiki.strip():
        lines.append(f"\n---\n#### Full VASP Wiki Documentation\n{full_wiki.strip()}")

    return "\n".join(lines)


@mcp.tool()
def lookup_vasp_tag(
    tag: str,
    include_full_wiki: bool = False,
    live_fallback: bool = True,
) -> str:
    """Retrieves authoritative definition, allowed values, default, version compatibility,
    ASE kwarg mapping, and critical gotchas for any VASP, VASP MLFF, Henkelman VTST,
    VASPsol, or VASPsol++ INCAR tag.

    Args:
        tag: INCAR tag name (case-insensitive), e.g. 'ENCUT', 'ISMEAR', 'ML_MODE', 'LCLIMB', 'IOPT', 'ISOL', 'LAMBDA_D_K'.
        include_full_wiki: Set True to also return the full cleaned VASP Wiki page text (default False for token efficiency).
        live_fallback: If not in local DB, query official vasp.at/wiki/api.php live and cache the result (default True).
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    clean = tag.strip().upper()
    if not clean:
        return "Tag name cannot be empty."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT tag, source, category, data_type, allowed_values, default_val, units,
               min_vasp_version, summary, full_wiki_text, warnings_gotchas, related_tags,
               ase_param, is_curated, wiki_url
        FROM vasp_tags
        WHERE tag = ?
        """,
        (clean,),
    )
    row = cur.fetchone()

    if row:
        conn.close()
        return _format_tag_row(row, include_full_wiki=include_full_wiki)

    # Optional live VASP Wiki fallback on cache miss
    if live_fallback:
        live = fetch_live_vasp_wiki_tag(clean, db_path=DB_PATH)
        if live:
            cur.execute(
                """
                SELECT tag, source, category, data_type, allowed_values, default_val, units,
                       min_vasp_version, summary, full_wiki_text, warnings_gotchas, related_tags,
                       ase_param, is_curated, wiki_url
                FROM vasp_tags
                WHERE tag = ?
                """,
                (live["tag"],),
            )
            cached_row = cur.fetchone()
            conn.close()
            if cached_row:
                return (
                    "> *Fetched live from official VASP Wiki API and cached locally.*\n\n"
                    + _format_tag_row(cached_row, include_full_wiki=include_full_wiki)
                )

    # Fuzzy suggestions
    cur.execute("SELECT tag, source FROM vasp_tags")
    all_rows = cur.fetchall()
    conn.close()
    all_names = [r[0] for r in all_rows]
    src_map = {r[0]: r[1] for r in all_rows}

    close = difflib.get_close_matches(clean, all_names, n=6, cutoff=0.55)
    substr = [n for n in all_names if clean in n and n not in close][:4]
    suggs = close + substr

    msg = f"No exact match found for VASP/extension tag `{tag}`."
    if suggs:
        msg += "\nDid you mean: " + ", ".join(f"`{s}` ({src_map[s]})" for s in suggs[:8]) + "?"
    msg += "\nTip: Use `find_tags_for_task()` to discover tags by topic or `search_docs()` for guides."
    return msg


# ---------------------------------------------------------------------------
# Tier 2A-2: Reverse Task-to-Tag Finder
# ---------------------------------------------------------------------------
TOPIC_CATEGORY_ALIASES: dict[str, tuple[list[str], list[str]]] = {
    "neb": (["neb_ts"], ["IMAGES", "SPRING", "LCLIMB", "ICHAIN", "IOPT", "IBRION", "POTIM", "EDIFFG", "LNEBCELL", "LDNEB", "MAXMOVE"]),
    "cineb": (["neb_ts"], ["ICHAIN", "IMAGES", "SPRING", "LCLIMB", "IOPT", "IBRION", "POTIM", "EDIFFG", "LGLOBAL", "LAUTOSCALE"]),
    "dimer": (["neb_ts"], ["ICHAIN", "IBRION", "POTIM", "IOPT", "DDR", "DROTMAX", "DFNMIN", "DFNMAX", "EDIFF", "EDIFFG"]),
    "lanczos": (["neb_ts"], ["ICHAIN", "IBRION", "POTIM", "IOPT", "SLTOL", "SDR", "SNL", "EDIFF", "EDIFFG"]),
    "vtst": (["neb_ts"], []),
    "solvation": (["solvation"], ["LSOL", "EB_K", "TAU", "NC_K", "SIGMA_K", "LAMBDA_D_K", "ISOL", "C_MOLAR", "R_ION", "LNLSOL", "RION_K"]),
    "vaspsol": (["solvation"], []),
    "electrolyte": (["solvation"], ["LSOL", "LAMBDA_D_K", "ISOL", "C_MOLAR", "R_ION", "LNLION", "ZION", "LNLSOL", "NION_K", "ZION_K", "RION_K", "NELECT"]),
    "mlff": (["mlff"], ["ML_LMLFF", "ML_MODE", "ML_ISTART", "ML_LFAST", "ML_MB", "ML_MCONF", "ML_CTIFOR", "ML_RCUT1", "ML_RCUT2", "ML_OUTBLOCK"]),
    "dipole": (["electrostatics"], ["IDIPOL", "LDIPOL", "DIPOL", "EFIELD", "LVHAR"]),
    "work function": (["electrostatics", "output_files"], ["LVHAR", "IDIPOL", "LDIPOL", "DIPOL", "ISMEAR"]),
    "bader": (["output_files"], ["LAECHG", "LCHARG", "NGXF", "NGYF", "NGZF", "PREC", "LELF"]),
    "hybrid": (["hybrid"], ["LHFCALC", "HFSCREEN", "AEXX", "PRECFOCK", "ALGO", "TIME", "NKRED", "LASPH", "ISTART", "LWAVE"]),
    "hse06": (["hybrid"], ["LHFCALC", "HFSCREEN", "AEXX", "PRECFOCK", "ALGO", "TIME", "NKRED", "LASPH"]),
    "r2scan": (["xc_functional"], ["METAGGA", "LASPH", "LMIXTAU", "ALGO", "PREC", "ADDGRID", "LUSE_VDW"]),
    "metagga": (["xc_functional"], ["METAGGA", "LASPH", "LMIXTAU", "ALGO", "PREC"]),
    "vdw": (["vdw"], ["IVDW", "LUSE_VDW", "BPARAM", "CPARAM", "AGGAC"]),
    "dispersion": (["vdw"], ["IVDW", "LUSE_VDW", "BPARAM", "CPARAM"]),
    "dft+u": (["dft_u"], ["LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "LMAXMIX", "LASPH", "LDAUPRINT", "ISPIN", "MAGMOM"]),
    "soc": (["magnetism_soc"], ["LSORBIT", "LNONCOLLINEAR", "SAXIS", "MAGMOM", "ISYM", "GGA_COMPAT", "LMAXMIX", "LASPH"]),
    "magnetism": (["magnetism_soc"], ["ISPIN", "MAGMOM", "NUPDOWN", "LORBIT", "LSORBIT", "LNONCOLLINEAR"]),
    "smearing": (["smearing"], ["ISMEAR", "SIGMA", "EFERMI"]),
    "dos": (["dos_bands"], ["ICHARG", "LORBIT", "NEDOS", "EMIN", "EMAX", "ISMEAR", "NBANDS", "LCHARG"]),
    "bands": (["dos_bands"], ["ICHARG", "LORBIT", "ISMEAR", "SIGMA", "NBANDS", "LCHARG"]),
    "aimd": (["aimd"], ["IBRION", "MDALGO", "TEBEG", "TEEND", "POTIM", "NSW", "SMASS", "LANGEVIN_GAMMA", "LANGEVIN_GAMMA_L", "PMASS", "ISYM", "ISIF"]),
    "md": (["aimd"], ["IBRION", "MDALGO", "TEBEG", "TEEND", "POTIM", "NSW", "SMASS", "ISYM"]),
    "phonon": (["phonons_dfpt", "ionic_relaxation"], ["IBRION", "NFREE", "POTIM", "NSW", "EDIFF", "LREAL", "ADDGRID", "LEPSILON", "LPHON_DISPERSION"]),
    "frequency": (["ionic_relaxation", "phonons_dfpt"], ["IBRION", "NFREE", "POTIM", "NSW", "EDIFF", "LREAL", "ADDGRID", "ISYM"]),
    "parallel": (["parallelization"], ["NCORE", "NPAR", "KPAR", "LPLANE", "NSIM"]),
    "scf": (["electronic_scf"], ["ENCUT", "PREC", "ALGO", "EDIFF", "NELM", "NELMIN", "LREAL", "AMIX", "BMIX", "ISTART", "ICHARG"]),
    "relax": (["ionic_relaxation"], ["IBRION", "ISIF", "NSW", "EDIFFG", "POTIM", "ENCUT", "PREC", "LREAL", "EDIFF"]),
}


@mcp.tool()
def find_tags_for_task(
    topic: str,
    source: Optional[Literal["vasp_wiki", "vtst", "vaspsol", "vaspsol_pp"]] = None,
    limit: int = 20,
) -> str:
    """Reverse tag-by-task finder: given a calculation topic, physical effect, or extension
    (e.g. 'neb', 'dimer', 'solvation', 'vaspsol++', 'mlff', 'hse06', 'r2scan', 'dft+u',
    'soc', 'dipole', 'bader', 'aimd', 'phonon', 'scf', 'parallel'), returns the exact
    authoritative INCAR tags needed along with defaults and key caveats.
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    q = topic.strip().lower()
    if not q:
        return "Topic cannot be empty."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    matched_cats: list[str] = []
    priority_tags: list[str] = []
    for key, (cats, ptags) in TOPIC_CATEGORY_ALIASES.items():
        if key in q or q in key:
            matched_cats.extend(cats)
            priority_tags.extend(ptags)

    rows_by_tag: dict[str, tuple] = {}

    def _collect(sql: str, params: list) -> None:
        cur.execute(sql, params)
        for r in cur.fetchall():
            rows_by_tag.setdefault(r[0], r)

    src_clause = " AND source = ?" if source else ""
    src_param = [source] if source else []

    # 1. Priority explicit tags
    if priority_tags:
        placeholders = ",".join("?" for _ in priority_tags)
        _collect(
            f"SELECT tag, source, category, default_val, min_vasp_version, summary, is_curated "
            f"FROM vasp_tags WHERE tag IN ({placeholders}){src_clause}",
            priority_tags + src_param,
        )

    # 2. Category match
    if matched_cats:
        unique_cats = sorted(set(matched_cats))
        placeholders = ",".join("?" for _ in unique_cats)
        _collect(
            f"SELECT tag, source, category, default_val, min_vasp_version, summary, is_curated "
            f"FROM vasp_tags WHERE category IN ({placeholders}){src_clause} "
            f"ORDER BY is_curated DESC, tag ASC LIMIT ?",
            unique_cats + src_param + [limit],
        )

    # 3. Keyword search across tag name, summary, warnings
    if len(rows_by_tag) < limit:
        pat = f"%{q}%"
        _collect(
            f"SELECT tag, source, category, default_val, min_vasp_version, summary, is_curated "
            f"FROM vasp_tags WHERE (LOWER(tag) LIKE ? OR LOWER(category) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(warnings_gotchas) LIKE ?)"
            f"{src_clause} ORDER BY is_curated DESC, tag ASC LIMIT ?",
            [pat, pat, pat, pat] + src_param + [limit],
        )

    conn.close()

    if not rows_by_tag:
        return (
            f"No INCAR tags matched topic `{topic}`. Try broader terms like `neb`, `solvation`, "
            "`mlff`, `hybrid`, `dft+u`, `soc`, `aimd`, `phonon`, `bader`, or use `search_docs()`."
        )

    # Sort: priority tags first, then curated, then alphabetical
    priority_rank = {t: idx for idx, t in enumerate(priority_tags)}
    ordered = sorted(
        rows_by_tag.values(),
        key=lambda r: (0 if r[0] in priority_rank else 1, priority_rank.get(r[0], 999), -r[6], r[0]),
    )[:limit]

    lines = [f"# Authoritative INCAR Tags for Topic: `{topic}` ({len(ordered)} shown)\n"]
    for t, src, cat, default_val, min_v, summary, is_cur in ordered:
        first_sent = summary.strip().split("\n")[0]
        if len(first_sent) > 155:
            first_sent = first_sent[:152].rsplit(" ", 1)[0] + "..."
        star = "*" if is_cur else ""
        lines.append(f"- **`{t}`**{star} (`{src}`, v{min_v}, default `{default_val}`): {first_sent}")

    lines.append("\n*Tip: Call `lookup_vasp_tag('TAG')` for exact gotchas, or `get_workflow_blueprint()` for stage-by-stage setups.*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier 2B: Deterministic INCAR / ASE Vasp() Validator
# ---------------------------------------------------------------------------
@mcp.tool()
def validate_vasp_input(
    incar_or_ase_params: str,
    task: Optional[str] = None,
    vasp_version: str = "6.5",
    elements: Optional[list[str]] = None,
    kpoints_count: Optional[int] = None,
) -> str:
    """Deterministically audits a VASP INCAR text block OR a JSON dictionary of ASE `Vasp(...)`
    keyword arguments for accuracy, catching misspelled/unknown tags, duplicate INCAR lines,
    VASP version mismatches, invalid enums, PAW ENMAX/Pulay stress under-cutoffs, and 30+
    cross-tag physics/VTST/VASPsol/MLFF/ASE conflicts.

    Args:
        incar_or_ase_params: Raw INCAR text (e.g. 'ENCUT = 520\\nISMEAR = 0') OR JSON object of ASE Vasp() kwargs.
        task: Optional calculation task for completeness & conflict rules:
              'slab_relax', 'bulk_relax', 'static_scf', 'gas_molecule', 'dos', 'bands', 'freq',
              'neb', 'cineb', 'dimer', 'lanczos', 'dynmat', 'aimd_nvt', 'aimd_npt',
              'mlff_train', 'mlff_refit', 'mlff_run', 'vaspsol', 'vaspsol_pp',
              'constant_potential', 'hse06', 'r2scan', 'dft_u', 'soc', 'defect', 'bader', 'work_function'.
        vasp_version: Target VASP version string (e.g. '6.5', '6.4', '6.3', '5.4.4'; default '6.5').
        elements: Optional list of element symbols in POSCAR (e.g. ['Fe', 'O', 'H']) to cross-check
                  ENCUT against official potpaw.64 ENMAX (and 1.3x ENMAX for ISIF=3) and LDAU array lengths.
        kpoints_count: Optional total number of k-points (e.g. 1 for Gamma-only) to catch ISMEAR=-5 crashes.
    """
    return validate_vasp_input_spec(
        raw_input=incar_or_ase_params,
        db_path=DB_PATH,
        task=task,
        vasp_version=vasp_version,
        elements=elements,
        kpoints_count=kpoints_count,
    )


# ---------------------------------------------------------------------------
# Tier 2B-2: Multi-Stage Workflow Blueprints (All 5 Domains)
# ---------------------------------------------------------------------------
@mcp.tool()
def get_workflow_blueprint(workflow_or_domain: str = "list") -> str:
    """Retrieves authoritative stage-by-stage VASP / MACE workflow blueprints specifying
    exact required tags, recommended tags, forbidden tags, file carry-over (CONTCAR/WAVECAR/CHGCAR/ML_AB),
    VASP binary (vasp_std/vasp_gam/vasp_ncl), k-point strategy, and exit criteria per iteration.

    Args:
        workflow_or_domain: Pass 'list' to see all available workflows, a domain name
            ('catalysis_surfaces', 'electrochemistry_solvation', 'bulk_electronic',
            'aimd_mlff_mace', 'defects_phonons_spectroscopy'), or a workflow ID / keyword
            (e.g. 'slab_relaxation_adsorption', 'vtst_cineb', 'vtst_dimer', 'vaspsol_implicit_solvation',
            'vaspsol_pp_electrolyte', 'grand_canonical_constant_potential', 'bulk_cell_relaxation',
            'dos_pdos', 'band_structure', 'dft_plus_u', 'spin_orbit_coupling', 'hybrid_hse06',
            'metagga_r2scan', 'mace_to_vasp_prerelax', 'aimd_nvt_npt', 'vasp_mlff_onthefly',
            'vasp_to_mace_finetuning', 'charged_point_defect', 'phonons_dfpt_fd',
            'bader_charge_elf', 'work_function_locpot').
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    q = workflow_or_domain.strip().lower()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    if not q or q == "list":
        cur.execute("SELECT workflow_id, domain, title FROM workflow_blueprints ORDER BY domain, workflow_id")
        rows = cur.fetchall()
        conn.close()
        lines = ["# Available VASP & MACE Multi-Stage Workflow Blueprints\n"]
        cur_dom = None
        for wid, dom, title in rows:
            if dom != cur_dom:
                lines.append(f"\n### Domain: `{dom}`")
                cur_dom = dom
            lines.append(f"- `{wid}` — {title}")
        lines.append("\nCall `get_workflow_blueprint('<workflow_id>')` for full stage-by-stage INCAR tags.")
        return "\n".join(lines)

    # Exact workflow_id match first
    cur.execute(
        "SELECT workflow_id, domain, title, summary, prerequisites FROM workflow_blueprints WHERE LOWER(workflow_id) = ?",
        (q,),
    )
    wf = cur.fetchone()

    # Check if query is a domain name or partial match
    if not wf:
        cur.execute(
            """
            SELECT workflow_id, domain, title, summary, prerequisites
            FROM workflow_blueprints
            WHERE LOWER(domain) = ? OR LOWER(workflow_id) LIKE ? OR LOWER(title) LIKE ? OR LOWER(summary) LIKE ?
            ORDER BY workflow_id
            """,
            (q, f"%{q}%", f"%{q}%", f"%{q}%"),
        )
        matches = cur.fetchall()
        if not matches:
            conn.close()
            return f"No workflow blueprint matching `{workflow_or_domain}`. Call `get_workflow_blueprint('list')` to browse all 23 blueprints."
        if len(matches) > 1:
            conn.close()
            lines = [f"# Matching Workflow Blueprints for `{workflow_or_domain}`\n"]
            for wid, dom, title, summ, _ in matches:
                lines.append(f"- **`{wid}`** (`{dom}`): {title} — {summ}")
            lines.append("\nCall `get_workflow_blueprint('<workflow_id>')` for the exact stage-by-stage specification.")
            return "\n".join(lines)
        wf = matches[0]

    wid, dom, title, summ, prereq = wf
    cur.execute(
        """
        SELECT stage_order, stage_name, vasp_binary, carry_over_files, kpoints_guidance,
               required_tags, recommended_tags, forbidden_tags, exit_criteria, notes
        FROM workflow_stages
        WHERE workflow_id = ?
        ORDER BY stage_order ASC
        """,
        (wid,),
    )
    stages = cur.fetchall()
    conn.close()

    lines = [
        f"# Workflow Blueprint: {title}",
        f"- **Workflow ID:** `{wid}` | **Domain:** `{dom}`",
        f"- **Overview:** {summ}",
        f"- **Prerequisites:** {prereq}\n",
    ]

    for order, sname, binary, files, kpts, req_j, rec_j, forb_j, exit_c, notes in stages:
        req = json.loads(req_j or "{}")
        rec = json.loads(rec_j or "{}")
        forb = json.loads(forb_j or "{}")
        lines.append(f"---\n## Stage {order}: {sname}")
        lines.append(f"- **Binary / Engine:** `{binary}`")
        lines.append(f"- **Files & Carry-Over:** {files}")
        lines.append(f"- **K-Points:** {kpts}")
        if req:
            lines.append("\n**Required Tags / Parameters:**")
            for k, v in req.items():
                lines.append(f"- `{k} = {v}`")
        if rec:
            lines.append("\n**Recommended Tuning Tags:**")
            for k, v in rec.items():
                lines.append(f"- `{k} = {v}`")
        if forb:
            lines.append("\n**FORBIDDEN / Dangerous Settings (Avoid!):**")
            for k, v in forb.items():
                lines.append(f"- `{k}` — {v}")
        lines.append(f"\n- **Exit Criteria:** {exit_c}")
        if notes:
            lines.append(f"- **Notes:** {notes}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier 2A-3: Official VASP Wiki PAW POTCAR Recommendation Lookup
# ---------------------------------------------------------------------------
@mcp.tool()
def lookup_paw_potential(elements: str) -> str:
    """Looks up official VASP Wiki recommended `potpaw.64` (PBE) PAW POTCAR variants,
    valence electron counts, `ENMAX` values, and GW variants for one or more chemical elements,
    and computes the safe minimum `ENCUT` for ionic relaxation (`1.0x`) and `ISIF=3` cell relaxation (`1.3x`).

    Args:
        elements: Single element or comma/space-separated list (e.g. 'Fe', 'Fe, O, H', 'Pt Cu C O').
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py && uv run python sync_vasp_wiki.py`."

    tokens = [t.strip().capitalize() for t in re.split(r"[\s,;]+", elements.strip()) if t.strip()]
    if not tokens:
        return "Provide one or more element symbols (e.g. `'Fe, O, H'`)."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    found = []
    missing = []
    for el in dict.fromkeys(tokens):  # preserve order, deduplicate
        cur.execute(
            """
            SELECT element, recommended_potcar, valency, enmax_ev, gw_potcar, gw_enmax_ev, ref_potcar, potpaw_set
            FROM paw_potentials
            WHERE LOWER(element) = ?
            """,
            (el.lower(),),
        )
        row = cur.fetchone()
        if row:
            found.append(row)
        else:
            missing.append(el)
    conn.close()

    if not found:
        return (
            f"No PAW potential entries found for `{elements}`."
            " Ensure `uv run python sync_vasp_wiki.py` has been run to populate the official potpaw.64 table."
        )

    lines = [
        "# Official VASP Wiki Recommended PAW Potentials (`potpaw.64`, PBE)\n",
        "| Element | Standard DFT `POTCAR` | Valence `e-` | `ENMAX` (eV) | GW `POTCAR` | GW `ENMAX` (eV) |",
        "|---|---|---:|---:|---|---:|",
    ]
    max_enmax = 0.0
    max_pot = ""
    for el, rec, val, enmax, gw, gw_enmax, ref_p, pset in found:
        enmax_s = f"{enmax:.1f}" if enmax is not None else "—"
        gw_e_s = f"{gw_enmax:.1f}" if gw_enmax is not None else "—"
        lines.append(f"| `{el}` | **`{rec}`** | {val or '—'} | {enmax_s} | `{gw or '—'}` | {gw_e_s} |")
        if enmax and enmax > max_enmax:
            max_enmax = enmax
            max_pot = rec

    if max_enmax > 0:
        lines.append("\n### Recommended `ENCUT` Summary")
        lines.append(f"- **Highest `ENMAX` in composition:** `{max_pot}` = **`{max_enmax:.1f} eV`**")
        lines.append(f"- **Minimum safe `ENCUT` (fixed-cell `ISIF=2`):** `>= {max(max_enmax, 400.0):.0f} eV` (use `>= 450-500 eV` for adsorption/VASPsol consistency)")
        lines.append(f"- **Pulay-free `ENCUT` (`ISIF=3` cell relaxation):** **`>= {max_enmax * 1.3:.1f} eV`** (`1.3 × max ENMAX`)")
        lines.append("- **ASE `setups` dict:** `setups={" + ", ".join(f"'{r[0]}': '{r[1][len(r[0]):]}'" for r in found) + "}`")

    if missing:
        lines.append(f"\n> **[NOTE]** Unknown element symbols ignored: `{', '.join(missing)}`")
    lines.append("\n*Source: Official VASP Wiki `Recommended_pseudopotentials` (`potpaw.64`, includes semicore updates such as `Fe_pv`, `Co_pv`, `Ni_pv`, `Cu_pv`, `Mg_pv`, `Be_sv`).*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier 2A-4: VASP / VTST / MLFF / VASPsol File Format Lookup
# ---------------------------------------------------------------------------
@mcp.tool()
def lookup_vasp_file(filename: str) -> str:
    """Retrieves authoritative format specifications, usage rules, and restart conventions
    for VASP, VTST, VASPsol, and VASP MLFF files (e.g. 'POSCAR', 'KPOINTS', 'POTCAR', 'CHGCAR',
    'WAVECAR', 'OUTCAR', 'vasprun.xml', 'LOCPOT', 'AECCAR0', 'ML_AB', 'ML_FF', 'CENTCAR', 'MODECAR').
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    clean = filename.strip()
    if not clean:
        return "Filename cannot be empty."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT filename, file_role, ecosystem, summary, format_notes, related_tags FROM vasp_files WHERE LOWER(filename) = ?",
        (clean.lower(),),
    )
    row = cur.fetchone()

    if not row:
        cur.execute("SELECT filename, ecosystem FROM vasp_files WHERE LOWER(filename) LIKE ? ORDER BY filename", (f"%{clean.lower()}%",))
        suggs = cur.fetchall()
        conn.close()
        msg = f"No exact entry for file `{filename}`."
        if suggs:
            msg += "\nDid you mean: " + ", ".join(f"`{f}` ({e})" for f, e in suggs) + "?"
        return msg

    conn.close()
    fname, role, eco, summ, fmt, rel = row
    rel_str = ", ".join(f"`{t.strip()}`" for t in (rel or "").split(",") if t.strip())
    return (
        f"### File Reference: `{fname}`\n"
        f"- **Role:** `{role}` | **Ecosystem:** `{eco}`\n"
        f"- **Summary:** {summ}\n\n"
        f"**Format & Critical Usage Notes:**\n{fmt}\n\n"
        f"**Related INCAR Tags:** {rel_str or 'None'}"
    )


# ---------------------------------------------------------------------------
# Tier 2C: Updated MACE Foundation Model & VASP-to-MACE Registry
# ---------------------------------------------------------------------------
@mcp.tool()
def lookup_mace_model(query: str) -> str:
    """Retrieves authoritative specifications, supported elements, precision rules, cutoffs,
    and runnable code/CLI snippets for MACE foundation models, calculators, GPU extensions,
    and VASP-to-MACE fine-tuning workflows.

    Args:
        query: e.g. 'mace-mpa-0', 'mace-omat-0', 'mace-mp-0b3', 'mace-mp-0', 'mace-off24',
               'mace-off23', 'mace_mp', 'MACECalculator', 'mace_run_train',
               'mace_finetune_multihead', 'torch-dftd3', 'cuequivariance'.
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    clean = query.strip().lower()
    if not clean:
        return "Query cannot be empty."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT model_name, model_type, architecture, elements, default_dtype,
               recommended_cutoff, url, description, usage_snippet
        FROM mace_models
        WHERE LOWER(model_name) = ?
        """,
        (clean,),
    )
    row = cur.fetchone()

    if not row:
        cur.execute("SELECT model_name, model_type FROM mace_models WHERE LOWER(model_name) LIKE ? ORDER BY model_name", (f"%{clean}%",))
        suggs = cur.fetchall()
        if not suggs:
            cur.execute("SELECT model_name, model_type FROM mace_models ORDER BY model_type, model_name")
            suggs = cur.fetchall()
        conn.close()
        return (
            f"No exact match for MACE entry `{query}`.\n"
            "Available catalog entries: " + ", ".join(f"`{m}` ({t})" for m, t in suggs)
        )

    conn.close()
    m_name, m_type, arch, elem, dtype, cutoff, url, desc, snippet = row
    lang = "bash" if m_type == "cli_tool" else "python"
    out = [
        f"### MACE Catalog Entry: `{m_name}`",
        f"- **Category:** `{m_type}` | **Architecture:** {arch}",
        f"- **Supported Elements:** {elem}",
        f"- **Recommended Precision:** `{dtype}` | **Cutoff:** `{cutoff}`",
        f"- **Source:** {url}",
        f"\n**Overview:**\n{desc.strip()}",
    ]
    if snippet:
        out.append(f"\n**Authoritative Usage Snippet:**\n```{lang}\n{snippet.strip()}\n```")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Tier 3: SQLite FTS5 Full-Text Search (+ Live VASP Wiki Fallback)
# ---------------------------------------------------------------------------
@mcp.tool()
def search_docs(
    query: str,
    package: Optional[Literal["vasp", "vtst", "vaspsol", "mace", "ase", "general"]] = None,
    limit: int = 5,
    live_fallback: bool = True,
) -> str:
    """Full-text BM25 search across curated VASP/VTST/VASPsol/MACE/ASE guides, workflow
    blueprints, and synced VASP Wiki How-To pages. Falls back to live VASP Wiki search if no
    local chunks match.
    """
    if not DB_PATH.exists():
        return f"Database not found at `{DB_PATH}`. Run `uv run python seed_data.py` first."

    clean = query.strip()
    if not clean:
        return "Search query cannot be empty."

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    sql = "SELECT package, title, section, content FROM docs_fts WHERE docs_fts MATCH ?"
    params: list = [clean]
    if package:
        sql += " AND package = ?"
        params.append(package.lower())
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)

    try:
        cur.execute(sql, params)
        hits = cur.fetchall()
    except sqlite3.OperationalError:
        words = re.findall(r"[A-Za-z0-9_]+", clean)
        if not words:
            conn.close()
            return f"No results found for `{query}`."
        params[0] = " ".join(f'"{w}"' for w in words)
        try:
            cur.execute(sql, params)
            hits = cur.fetchall()
        except sqlite3.OperationalError:
            hits = []

    # Secondary OR-based fallback if strict AND returned nothing
    if not hits:
        words = [w for w in re.findall(r"[A-Za-z0-9_]+", clean) if len(w) >= 2]
        if len(words) >= 2:
            params[0] = " OR ".join(f'"{w}"' for w in words)
            try:
                cur.execute(sql, params)
                hits = cur.fetchall()
            except sqlite3.OperationalError:
                hits = []

    conn.close()

    if hits:
        formatted = []
        for pkg, title, sec, content in hits:
            snippet = content.strip()
            if len(snippet) > 1600:
                snippet = snippet[:1597].rsplit(" ", 1)[0] + "..."
            formatted.append(f"### [{pkg.upper()}] {title} > {sec}\n{snippet}\n")
        return "\n---\n".join(formatted)

    if live_fallback and package in (None, "vasp"):
        live_hits = search_live_vasp_wiki(clean, limit=limit)
        if live_hits:
            lines = [f"### Live VASP Wiki Search Results for `{query}` (no local FTS match)\n"]
            for lh in live_hits:
                lines.append(f"- **[{lh['title']}]({lh['url']})**: {lh['snippet']}")
            lines.append("\n*Tip: Call `lookup_vasp_tag('<TITLE>', include_full_wiki=True)` to fetch and cache any tag page.*")
            return "\n".join(lines)

    return f"No documentation chunks found for `{query}`."


# ---------------------------------------------------------------------------
# FastMCP Resources
# ---------------------------------------------------------------------------
@mcp.resource("vasp://workflows")
def list_workflows_resource() -> str:
    """Lists all multi-stage VASP and MACE workflow blueprints cataloged in the database."""
    return get_workflow_blueprint("list")


@mcp.resource("vasp://tags/extensions")
def list_extension_tags_resource() -> str:
    """Lists all cataloged Henkelman VTST, VASPsol, VASPsol++, and VASP MLFF INCAR tags."""
    if not DB_PATH.exists():
        return "Database not initialized."
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT source, tag, default_val, min_vasp_version FROM vasp_tags "
        "WHERE source IN ('vtst', 'vaspsol', 'vaspsol_pp') OR category = 'mlff' "
        "ORDER BY source, tag"
    )
    rows = cur.fetchall()
    conn.close()
    lines = ["# Extension & MLFF INCAR Tags (VTST, VASPsol, VASPsol++, VASP MLFF)\n"]
    cur_src = None
    for src, tag, default, mv in rows:
        if src != cur_src:
            lines.append(f"\n### Source: `{src}`")
            cur_src = src
        lines.append(f"- `{tag}` (v{mv}, default: `{default}`)")
    return "\n".join(lines)


@mcp.resource("mace://models")
def list_mace_models_resource() -> str:
    """Lists all cataloged MACE foundation models, calculators, and VASP-to-MACE training tools."""
    if not DB_PATH.exists():
        return "Database not initialized."
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT model_name, model_type, default_dtype, elements FROM mace_models ORDER BY model_type, model_name")
    rows = cur.fetchall()
    conn.close()
    lines = ["# Catalog of MACE Models, Calculators & VASP Fine-Tuning Tools\n"]
    for name, mtype, dtype, elem in rows:
        lines.append(f"- `{name}` (`{mtype}`, precision `{dtype}`): {elem}")
    return "\n".join(lines)


@mcp.resource("docs://stats")
def database_stats_resource() -> dict:
    """Returns counts, baseline versions, and VASP Wiki sync status."""
    if not DB_PATH.exists():
        return {"status": "uninitialized"}
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    counts = {}
    for tbl in ("vasp_tags", "vasp_files", "paw_potentials", "workflow_blueprints", "workflow_stages", "mace_models", "docs_fts"):
        cur.execute(f"SELECT count(*) FROM {tbl}")
        counts[tbl] = cur.fetchone()[0]
    cur.execute("SELECT source, count(*) FROM vasp_tags GROUP BY source")
    counts["vasp_tags_by_source"] = dict(cur.fetchall())
    conn.close()
    return {
        "status": "ready",
        "database_path": str(DB_PATH.resolve()),
        "counts": counts,
        "metadata": get_db_metadata(),
    }


# ---------------------------------------------------------------------------
# FastMCP Prompts
# ---------------------------------------------------------------------------
@mcp.prompt()
def vasp_stage_setup(system_and_elements: str, workflow_id: str = "slab_relaxation_adsorption") -> str:
    """Prompt template enforcing accuracy-first VASP INCAR/POTCAR/KPOINTS generation and validation."""
    return f"""Prepare an authoritative, hallucination-free multi-stage VASP setup for:
System / Elements: {system_and_elements}
Target Workflow: {workflow_id}

Mandatory Verification Procedure:
1. Call `get_workflow_blueprint('{workflow_id}')` to retrieve exact stage-by-stage required and forbidden tags.
2. Call `lookup_paw_potential('{system_and_elements}')` to select official `potpaw.64` PAW POTCARs and verify safe `ENCUT` (including `1.3x max ENMAX` if `ISIF=3`).
3. Verify any unfamiliar or version-sensitive INCAR tags with `lookup_vasp_tag()`.
4. Before presenting the final INCAR(s) or ASE `Vasp(...)` script, run `validate_vasp_input(...)` on EVERY stage with `elements` and `task` populated and resolve all errors/warnings."""


@mcp.prompt()
def vasp_mace_active_learning_setup(system_and_elements: str, vasp_functional: str = "PBE+D3(BJ)") -> str:
    """Prompt template for combining MACE pre-relaxation / multi-head fine-tuning with VASP DFT."""
    return f"""Design an end-to-end MACE + VASP workflow for:
System / Elements: {system_and_elements}
Target VASP Functional: {vasp_functional}

Mandatory Verification Procedure:
1. Call `lookup_mace_model('mace-mpa-0')` and `lookup_mace_model('mace_finetune_multihead')` to verify exact Python imports and CLI flags.
2. Call `get_workflow_blueprint('mace_to_vasp_prerelax')` and `get_workflow_blueprint('vasp_to_mace_finetuning')`.
3. Call `lookup_paw_potential('{system_and_elements}')` and validate the VASP labeling INCAR via `validate_vasp_input()` (ensuring `LREAL=.FALSE.`, `PREC=Accurate`, consistent `ENCUT`, and `KSPACING`).
4. Enforce `default_dtype='float64'` for MACE relaxations and `REF_energy`/`REF_forces`/`REF_stress` keys in extxyz datasets."""


if __name__ == "__main__":
    mcp.run()
