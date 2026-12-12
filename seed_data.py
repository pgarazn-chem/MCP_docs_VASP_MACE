"""Schema creation and authoritative curated seed script for MCP_docs_VASP_MACE.

Populates `vasp_mace_docs.db` with:
  - Curated high-risk VASP 6.4-6.5 INCAR tag overlays (with ASE kwargs, version notes, gotchas)
  - Complete Henkelman VTST Tools INCAR tags (NEB/CI-NEB/SS-NEB, Dimer, Lanczos, DynMat, IOPT 0..8)
  - Complete VASPsol (master + NLN_KAPPA_R2C535) and VASPsol++ (ISOL=2) INCAR tags
  - Curated VASP on-the-fly MLFF tags (VASP 6.3-6.5)
  - Authoritative VASP/VTST/MLFF input & output file specifications
  - Updated MACE foundation models (mace-mpa-0, mace-omat-0, mace-mp-0b3, mace-off24, D3, cuEq, multihead finetuning)
  - 23 multi-stage workflow blueprints across all 5 computational domains
  - Curated FTS5 documentation & troubleshooting guides

Run `uv run python sync_vasp_wiki.py` right after `seed_data.py` to ingest all 600+ official
VASP Wiki INCAR tags, official potpaw.64 PAW potential tables, and VASP Wiki How-To pages.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path

from workflows_data import CURATED_DOCS_FTS, WORKFLOW_BLUEPRINTS

DB_PATH = Path(__file__).parent / "vasp_mace_docs.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS db_metadata (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS vasp_tags (
    tag TEXT PRIMARY KEY,
    source TEXT NOT NULL,             -- vasp_wiki | vtst | vaspsol | vaspsol_pp
    category TEXT NOT NULL,
    data_type TEXT NOT NULL,
    allowed_values TEXT,
    default_val TEXT,
    units TEXT,
    min_vasp_version TEXT,
    summary TEXT NOT NULL,
    full_wiki_text TEXT,
    warnings_gotchas TEXT,
    related_tags TEXT,                -- JSON list of uppercase tag names
    ase_param TEXT,
    is_curated INTEGER DEFAULT 0,
    wiki_url TEXT
);

CREATE INDEX IF NOT EXISTS idx_vasp_tags_category ON vasp_tags(category);
CREATE INDEX IF NOT EXISTS idx_vasp_tags_source ON vasp_tags(source);

CREATE TABLE IF NOT EXISTS vasp_files (
    filename TEXT PRIMARY KEY,
    file_role TEXT NOT NULL,          -- input | output | input_output
    ecosystem TEXT NOT NULL,          -- vasp | vtst | vaspsol | mlff
    summary TEXT NOT NULL,
    format_notes TEXT,
    related_tags TEXT
);

CREATE TABLE IF NOT EXISTS paw_potentials (
    element TEXT PRIMARY KEY,
    recommended_potcar TEXT NOT NULL,
    valency INTEGER,
    enmax_ev REAL,
    gw_potcar TEXT,
    gw_enmax_ev REAL,
    ref_potcar TEXT,
    potpaw_set TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS workflow_blueprints (
    workflow_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    prerequisites TEXT
);

CREATE TABLE IF NOT EXISTS workflow_stages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL,
    stage_order INTEGER NOT NULL,
    stage_name TEXT NOT NULL,
    vasp_binary TEXT,
    carry_over_files TEXT,
    kpoints_guidance TEXT,
    required_tags TEXT,               -- JSON dict
    recommended_tags TEXT,            -- JSON dict
    forbidden_tags TEXT,              -- JSON dict
    exit_criteria TEXT,
    notes TEXT,
    FOREIGN KEY (workflow_id) REFERENCES workflow_blueprints(workflow_id)
);

CREATE TABLE IF NOT EXISTS mace_models (
    model_name TEXT PRIMARY KEY,
    model_type TEXT NOT NULL,
    architecture TEXT,
    elements TEXT,
    default_dtype TEXT,
    recommended_cutoff TEXT,
    url TEXT,
    description TEXT NOT NULL,
    usage_snippet TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    package,
    title,
    section,
    content
);
"""


# ---------------------------------------------------------------------------
# Curated High-Accuracy VASP Core & MLFF Tags (Overlays merged with VASP Wiki)
# Tuple: (tag, source, category, data_type, allowed_values, default_val, units,
#         min_vasp_version, summary, warnings_gotchas, related_tags, ase_param, wiki_url)
# ---------------------------------------------------------------------------
CURATED_VASP_TAGS: list[tuple] = [
    # --- Electronic SCF & Plane-Wave Basis ---
    (
        "ENCUT", "vasp_wiki", "electronic_scf", "real", "[real] > 0",
        "Largest ENMAX in POTCAR", "eV", "5.4+",
        "Plane-wave basis energy cutoff in eV. Determines which plane waves |G+k|^2/2 < ENCUT are included.",
        "CRITICAL: For ISIF=3 cell/volume relaxations, ALWAYS set ENCUT >= 1.3 * max(ENMAX) to eliminate Pulay stress! Keep ENCUT strictly identical across all energies being subtracted (adsorption, defects, convex hull, MACE datasets).",
        ["PREC", "ENAUG", "ISIF", "ADDGRID"], "encut", "https://www.vasp.at/wiki/index.php/ENCUT",
    ),
    (
        "PREC", "vasp_wiki", "electronic_scf", "string (enum)", "Normal | Accurate | Single | Low | Medium | High",
        "Normal", "None", "5.4+",
        "Controls FFT grid density (NGX/Y/Z and NGXF/Y/ZF), ROPT projection accuracy, and default ENAUG.",
        "Always use PREC=Accurate for forces, frequencies (IBRION=5/8), ISIF=3 cell relaxations, VASPsol cavitation, meta-GGAs, hybrids, and MACE training labels. Avoid deprecated High/Medium/Low.",
        ["ENCUT", "ENAUG", "ADDGRID", "LREAL"], "prec", "https://www.vasp.at/wiki/index.php/PREC",
    ),
    (
        "ALGO", "vasp_wiki", "electronic_scf", "string (enum)",
        "Normal | VeryFast | Fast | All | Damped | Exact | Conjugate | Subrot | Eigenval | None | Nothing | GW0 | GW | scGW0 | scGW | G0W0R | ACFDT | RPA",
        "Normal", "None", "5.4+",
        "Selects the electronic minimization algorithm (Normal=blocked Davidson, Fast=Davidson+RMM-DIIS, All=conjugate gradient, Damped=damped velocity friction).",
        "GOTCHA: ALGO=Fast is unstable for hybrids (LHFCALC=.TRUE.), meta-GGAs (R2SCAN), magnetic oxides, and difficult slabs — use ALGO=Normal or ALGO=All (with TIME=0.4) instead!",
        ["NELM", "TIME", "LHFCALC", "METAGGA", "EDIFF"], "algo", "https://www.vasp.at/wiki/index.php/ALGO",
    ),
    (
        "EDIFF", "vasp_wiki", "electronic_scf", "real", "[real] > 0",
        "1E-4", "eV", "5.4+",
        "Global break condition for the electronic SCF loop (total energy difference between steps).",
        "Default 1E-4 is TOO LOOSE for accurate forces! Use 1E-6 for relaxations, 1E-7 to 1E-8 for vibrational frequencies (IBRION=5/8), VTST Dimer/Lanczos, SOC MAE, and MACE force labels.",
        ["EDIFFG", "NELM", "NELMIN", "ALGO"], "ediff", "https://www.vasp.at/wiki/index.php/EDIFF",
    ),
    (
        "LREAL", "vasp_wiki", "electronic_scf", "logical / string", ".FALSE. | .TRUE. | On | Auto | O | A",
        ".FALSE.", "None", "5.4+",
        "Determines whether PAW projection operators are evaluated in reciprocal space (.FALSE., exact) or real space (Auto, faster for >30 atoms).",
        "CRITICAL: NEVER use LREAL=Auto for bulk cell relaxations (ISIF=3), vibrational frequencies (IBRION=5/8), VTST Dimer/Lanczos, MACE training datasets, or subtracting energies across different cell sizes! In ASE, pass lreal=False or lreal='Auto' (NOT lreal=True!).",
        ["PREC", "ROPT", "ADDGRID"], "lreal (use False or 'Auto', NOT True!)", "https://www.vasp.at/wiki/index.php/LREAL",
    ),
    (
        "ISTART", "vasp_wiki", "electronic_scf", "integer (enum)", "0 | 1 | 2 | 3",
        "0 (if no WAVECAR) or 1 (if WAVECAR exists)", "None", "5.4+",
        "Controls whether and how WAVECAR is read on startup (0=fresh random orbitals, 1=read WAVECAR & adjust cutoff, 2=constant basis set).",
        "When restarting VASPsol (LSOL=.TRUE.) or HSE06 (LHFCALC=.TRUE.) from a vacuum/PBE WAVECAR, set ISTART=1 explicitly. After a large ISIF=3 cell change, start fresh (ISTART=0) or remove old WAVECAR.",
        ["ICHARG", "LWAVE", "INIWAV"], "istart", "https://www.vasp.at/wiki/index.php/ISTART",
    ),
    (
        "ICHARG", "vasp_wiki", "electronic_scf", "integer (enum)", "0 | 1 | 2 | 4 | 10 | 11 | 12",
        "2 (if ISTART=0) or 0 (if ISTART>0)", "None", "5.4+",
        "Determines how the initial charge density is constructed (2=atomic superposition, 1=read CHGCAR, 11=fixed non-SCF CHGCAR for DOS/bands).",
        "CRITICAL: NEVER set NSW>0 with ICHARG=11! NEVER use ICHARG=11 with hybrid functionals (LHFCALC=.TRUE.) — hybrids require zero-weight k-points in a single SCF!",
        ["ISTART", "LCHARG", "NSW", "LHFCALC"], "icharg", "https://www.vasp.at/wiki/index.php/ICHARG",
    ),
    (
        "NELM", "vasp_wiki", "electronic_scf", "integer", "[integer] > 0",
        "60", "None", "5.4+",
        "Maximum number of electronic SCF steps per ionic step.",
        "Increase to 120-200 for magnetic systems, DFT+U, slabs with LDIPOL, VASPsol electrolyte, or hybrids so SCF does not exit unconverged into the next ionic step.",
        ["NELMIN", "NELMDL", "EDIFF", "ALGO"], "nelm", "https://www.vasp.at/wiki/index.php/NELM",
    ),
    (
        "NELMIN", "vasp_wiki", "electronic_scf", "integer", "[integer] >= 2",
        "2", "None", "5.4+",
        "Minimum number of electronic SCF steps per ionic/MD step.",
        "Set NELMIN=4-6 for AIMD (IBRION=0) and tight relaxations to prevent premature SCF termination and energy drift.",
        ["NELM", "EDIFF", "IBRION"], "nelmin", "https://www.vasp.at/wiki/index.php/NELMIN",
    ),
    (
        "ADDGRID", "vasp_wiki", "electronic_scf", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Adds an additional support grid (8x finer than standard fine FFT grid) for evaluating augmentation charges to reduce egg-box force noise.",
        "Recommended for phonons (IBRION=5/8), tight bulk/slab relaxations, and r2SCAN. Note: VASP Wiki warns ADDGRID=.TRUE. can occasionally cause slight overshoots in augmentation charge density on coarse grids — always pair with PREC=Accurate.",
        ["PREC", "LREAL", "IBRION"], "addgrid", "https://www.vasp.at/wiki/index.php/ADDGRID",
    ),
    (
        "LASPH", "vasp_wiki", "xc_functional", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Includes non-spherical (aspherical) contributions from the gradient corrections inside the PAW spheres.",
        "MANDATORY (.TRUE.) for: meta-GGAs (SCAN/R2SCAN), hybrid functionals (HSE06/PBE0), DFT+U (LDAU=.TRUE.), vdW-DF functionals, f-elements, and 3d transition-metal oxides! Safe and strongly recommended as default for accurate work.",
        ["METAGGA", "LHFCALC", "LDAU", "LUSE_VDW"], "lasph", "https://www.vasp.at/wiki/index.php/LASPH",
    ),
    # --- Smearing ---
    (
        "ISMEAR", "vasp_wiki", "smearing", "integer (enum)", "-15 | -14 | -5 | -4 | -3 | -2 | -1 | 0 | [integer]>0",
        "1", "None", "5.4+",
        "Determines how partial electronic occupancies are set: -5=Blöchl tetrahedron, 0=Gaussian, 1/2=Methfessel-Paxton order N, -1=Fermi-Dirac.",
        "CRITICAL RULES: (1) NEVER use ISMEAR=-5 for relaxations of metals, molecules (1x1x1 k-point), 2D slabs (MxNx1 k-mesh), or 1D Line-mode band structures (it will crash or give wrong forces!). (2) NEVER use ISMEAR>=1 (Methfessel-Paxton) for insulators, semiconductors, or gas-phase molecules — use ISMEAR=0, SIGMA=0.05 (or 0.01 for molecules).",
        ["SIGMA", "EFERMI", "NEDOS"], "ismear", "https://www.vasp.at/wiki/index.php/ISMEAR",
    ),
    (
        "SIGMA", "vasp_wiki", "smearing", "real", "[real] > 0",
        "0.2", "eV", "5.4+",
        "Width of the electronic smearing in eV.",
        "Use 0.1-0.2 eV for metals with ISMEAR=1; 0.05 eV for semiconductors/insulators with ISMEAR=0; 0.01 eV for isolated molecules. Always verify 'entropy T*S' in OUTCAR is < 1 meV/atom!",
        ["ISMEAR"], "sigma", "https://www.vasp.at/wiki/index.php/SIGMA",
    ),
    (
        "EFERMI", "vasp_wiki", "smearing", "string / real", "LEGACY | MIDGAP | [real]",
        "LEGACY", "eV", "6.4+",
        "Controls how the Fermi level is determined in insulators/semiconductors (MIDGAP places it cleanly at mid-gap). Introduced in VASP 6.4.",
        "Requires VASP >= 6.4! Not recognized by VASP 5.4.4.",
        ["ISMEAR", "SIGMA"], "efermi", "https://www.vasp.at/wiki/index.php/EFERMI",
    ),
    # --- Ionic Relaxation & Stress ---
    (
        "IBRION", "vasp_wiki", "ionic_relaxation", "integer (enum)", "-1 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 40 | 44",
        "-1 (if NSW=0/1) or 0 (if NSW>1)", "None", "5.4+",
        "Selects ionic update / dynamics algorithm: -1=static, 0=MD, 1=RMM-DIIS quasi-Newton, 2=CG, 3=damped MD (and VTST hook with POTIM=0), 5=finite-diff Hessian (honors selective dynamics), 6=symmetry finite-diff Hessian, 7/8=DFPT Hessian.",
        "CRITICAL: For VTST optimizers (IOPT>0, Dimer, Lanczos, CI-NEB), MUST set IBRION=3 and POTIM=0! Never use IBRION=2 with NEB/Dimer. For adsorbate frequencies with frozen slab atoms, use IBRION=5 (not 6).",
        ["ISIF", "NSW", "POTIM", "EDIFFG", "NFREE", "IOPT"], "ibrion", "https://www.vasp.at/wiki/index.php/IBRION",
    ),
    (
        "ISIF", "vasp_wiki", "ionic_relaxation", "integer (enum)", "0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8",
        "2 (or 0 for IBRION=0 / LHFCALC)", "None", "5.4+",
        "Controls stress tensor calculation and which degrees of freedom relax: 2=ions only (fixed cell), 3=ions+cell shape+volume, 4=ions+shape (fixed volume), 7=volume only.",
        "CRITICAL: NEVER use ISIF=3 on slabs, molecules, or charged defect supercells (destroys vacuum or defect cell reference!). When using ISIF=3 on bulk crystals, ALWAYS set ENCUT >= 1.3*max(ENMAX), PREC=Accurate, LREAL=.FALSE., and re-relax once from CONTCAR!",
        ["IBRION", "ENCUT", "PSTRESS", "PREC"], "isif", "https://www.vasp.at/wiki/index.php/ISIF",
    ),
    (
        "NSW", "vasp_wiki", "ionic_relaxation", "integer", "[integer] >= 0",
        "0", "None", "5.4+",
        "Maximum number of ionic steps (0 = static single-point calculation).",
        "If NSW=0, VASP does NOT perform ionic relaxation or finite-difference frequencies (IBRION=5/6/8 require NSW >= 1!). Conversely, for ICHARG=11 non-SCF DOS/bands, NSW MUST be 0!",
        ["IBRION", "EDIFFG", "ICHARG"], "nsw", "https://www.vasp.at/wiki/index.php/NSW",
    ),
    (
        "EDIFFG", "vasp_wiki", "ionic_relaxation", "real", "[real] (negative = force eV/Å; positive = energy eV)",
        "10 * EDIFF", "eV/Å (if <0) or eV (if >0)", "5.4+",
        "Ionic relaxation break condition. Negative value stops when ALL atomic force norms < |EDIFFG| (e.g. -0.02 eV/Å).",
        "STRONGLY RECOMMENDED: Always use NEGATIVE EDIFFG (force-based: -0.02 or -0.01 eV/Å). MANDATORY negative for all VTST methods (NEB, Dimer, Lanczos, DynMat) — positive EDIFFG is invalid for force-projected methods!",
        ["EDIFF", "IBRION", "NSW", "IOPT"], "ediffg", "https://www.vasp.at/wiki/index.php/EDIFFG",
    ),
    (
        "POTIM", "vasp_wiki", "ionic_relaxation", "real", "[real] >= 0",
        "0.5 (relaxation) or must be set (MD)", "fs (MD) / Å (IBRION=5/6) / scaling (IBRION=1/2/3)", "5.4+",
        "Time step in fs for MD (IBRION=0), step scaling for IBRION=1/2/3, or finite-difference displacement in Å for IBRION=5/6.",
        "CRITICAL: (1) For VTST (IOPT>0, Dimer, Lanczos, DynMat), POTIM MUST be 0! (2) For IBRION=5/6 frequencies, set POTIM=0.015 (default 0.5 Å is way too huge!). (3) For AIMD with H atoms, keep POTIM <= 0.5-1.0 fs.",
        ["IBRION", "IOPT", "NFREE", "MDALGO"], "potim", "https://www.vasp.at/wiki/index.php/POTIM",
    ),
    (
        "NFREE", "vasp_wiki", "ionic_relaxation", "integer", "1 | 2 | 4 (for IBRION=5/6); [integer] (history for IBRION=1)",
        "2 (for IBRION=5/6)", "None", "5.4+",
        "Number of central/forward displacements per DOF for finite-difference Hessian (IBRION=5/6), or history size for IBRION=1.",
        "Always use NFREE=2 (central differences +/- POTIM) for vibrational frequencies; NFREE=1 is inaccurate.",
        ["IBRION", "POTIM"], "nfree", "https://www.vasp.at/wiki/index.php/NFREE",
    ),
    # --- XC, Hybrids, Meta-GGA, vdW ---
    (
        "GGA", "vasp_wiki", "xc_functional", "string (enum)", "PE | RP | PS | 91 | AM | B3 | B5 | BF | BO | MK | ML | OR | RE | VW",
        "From POTCAR (usually PE for PBE)", "None", "5.4+",
        "Selects GGA exchange-correlation functional (PE=PBE, RP=RPBE for catalysis, PS=PBEsol for bulk solids).",
        "In ASE Vasp(...), prefer `xc='PBE'` / `'RPBE'` / `'PBEsol'` rather than setting `gga` and `xc` inconsistently.",
        ["METAGGA", "IVDW", "LUSE_VDW", "LASPH"], "gga (or ASE xc='PBE'/'RPBE'/'PBEsol')", "https://www.vasp.at/wiki/index.php/GGA",
    ),
    (
        "METAGGA", "vasp_wiki", "xc_functional", "string (enum)", "R2SCAN | SCAN | RTPSS | TPSS | MS0 | MS1 | MS2 | MBJ | LAK | ...",
        "None", "None", "6.2+ (for R2SCAN)",
        "Selects a meta-GGA functional (R2SCAN strongly preferred over original SCAN for numerical stability).",
        "MANDATORY: Set LASPH=.TRUE. and PREC=Accurate! Avoid ALGO=Fast (use ALGO=All or Normal). R2SCAN requires VASP >= 6.2. Do NOT pair with standard PBE D3 (IVDW=11/12) — use r2SCAN+rVV10 or IVDW=13 (DFT-D4 in VASP 6.4+).",
        ["LASPH", "LMIXTAU", "ALGO", "LUSE_VDW", "IVDW"], "metagga", "https://www.vasp.at/wiki/index.php/METAGGA",
    ),
    (
        "IVDW", "vasp_wiki", "vdw", "integer (enum)", "0 | 1 | 10 | 11 | 12 | 13 | 2 | 20 | 21 | 202 | 263 | 4",
        "0", "None", "5.4+ (13 requires 6.4+)",
        "Selects empirical/pairwise van der Waals dispersion correction: 11=DFT-D3 (zero damping), 12=DFT-D3(BJ) [recommended for PBE/RPBE], 13=DFT-D4 (VASP 6.4+), 20=TS, 202=MBD@rsSC.",
        "GOTCHA: Do NOT simultaneously enable IVDW > 0 AND LUSE_VDW=.TRUE. (double-counts dispersion!). IVDW=13 (DFT-D4) requires VASP >= 6.4 compiled with libdftd4. Default D3 parameters are tuned for PBE/RPBE — not raw r2SCAN.",
        ["LUSE_VDW", "GGA", "METAGGA", "VDW_S8", "VDW_A1", "VDW_A2"], "ivdw", "https://www.vasp.at/wiki/index.php/IVDW",
    ),
    (
        "LUSE_VDW", "vasp_wiki", "vdw", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Enables nonlocal vdW-DF / rVV10 correlation functionals (requires vdw_kernel.bindat file).",
        "Requires `vdw_kernel.bindat` in working directory (or compiled in VASP 6+). Always set LASPH=.TRUE.. Never combine with IVDW > 0!",
        ["IVDW", "BPARAM", "CPARAM", "AGGAC", "GGA", "METAGGA"], "luse_vdw", "https://www.vasp.at/wiki/index.php/LUSE_VDW",
    ),
    (
        "LHFCALC", "vasp_wiki", "hybrid", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Switches on Hartree-Fock / hybrid functional calculations (HSE06 with HFSCREEN=0.2, AEXX=0.25; PBE0 with HFSCREEN=0.0).",
        "CRITICAL: (1) NEVER use ALGO=Fast (use ALGO=All or Damped with TIME=0.4). (2) NEVER use ICHARG=11 for hybrid bands/DOS — use zero-weight k-points in a single SCF! (3) Pre-converge PBE WAVECAR first and restart with ISTART=1. (4) Avoid _s soft POTCARs.",
        ["HFSCREEN", "AEXX", "PRECFOCK", "ALGO", "TIME", "NKRED", "LASPH"], "lhfcalc", "https://www.vasp.at/wiki/index.php/LHFCALC",
    ),
    (
        "HFSCREEN", "vasp_wiki", "hybrid", "real", "[real] >= 0",
        "0.0", "Å^-1", "5.4+",
        "Range-separation screening parameter mu for hybrid functionals (0.2 Å^-1 for HSE06, 0.3 for HSE03, 0.0 for unscreened PBE0).",
        "Only active when LHFCALC=.TRUE..",
        ["LHFCALC", "AEXX", "PRECFOCK"], "hfscreen", "https://www.vasp.at/wiki/index.php/HFSCREEN",
    ),
    (
        "AEXX", "vasp_wiki", "hybrid", "real", "0.0 <= [real] <= 1.0",
        "0.25 (if LHFCALC=.TRUE.)", "None", "5.4+",
        "Fraction of exact Hartree-Fock exchange mixed into a hybrid functional (0.25 for HSE06 and PBE0).",
        "Only active when LHFCALC=.TRUE..",
        ["LHFCALC", "HFSCREEN", "PRECFOCK"], "aexx", "https://www.vasp.at/wiki/index.php/AEXX",
    ),
    # --- DFT+U & Magnetism & SOC ---
    (
        "ISPIN", "vasp_wiki", "magnetism_soc", "integer (enum)", "1 | 2",
        "1", "None", "5.4+",
        "Spin polarization switch: 1=non-spin-polarized, 2=collinear spin-polarized.",
        "Set ISPIN=2 with explicit MAGMOM for 3d/4f transition metals, oxides, defects, and open-shell radicals (O2, OH, NO). Ignored when LNONCOLLINEAR=.TRUE. or LSORBIT=.TRUE. (use 3*N MAGMOM vectors instead).",
        ["MAGMOM", "NUPDOWN", "LSORBIT", "LNONCOLLINEAR"], "ispin", "https://www.vasp.at/wiki/index.php/ISPIN",
    ),
    (
        "MAGMOM", "vasp_wiki", "magnetism_soc", "real_array", "[real array] (N_atoms for ISPIN=2; 3*N_atoms for LNONCOLLINEAR)",
        "1.0 per atom (ISPIN=2)", "μB", "5.4+",
        "Initial atomic magnetic moments. Supports compact notation like `4*5.0 8*0.0`.",
        "CRITICAL: For noncollinear / SOC (LNONCOLLINEAR=.TRUE. or LSORBIT=.TRUE.), MAGMOM MUST specify 3 components (mx my mz) per atom (total 3*N_atoms values)! Slightly overestimate initial moments (e.g. 4-5 μB for Fe/Mn/Co) to avoid collapsing to a nonmagnetic state.",
        ["ISPIN", "LSORBIT", "LNONCOLLINEAR", "SAXIS", "LORBIT"], "magmom (or atoms.set_initial_magnetic_moments)", "https://www.vasp.at/wiki/index.php/MAGMOM",
    ),
    (
        "LSORBIT", "vasp_wiki", "magnetism_soc", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Enables spin-orbit coupling (SOC). Automatically sets LNONCOLLINEAR=.TRUE..",
        "CRITICAL: Requires the `vasp_ncl` executable! MUST set ISYM=-1 (or 0), 3*N_atoms MAGMOM vectors, SAXIS, GGA_COMPAT=.FALSE., LASPH=.TRUE., and LMAXMIX=4/6. Collinear WAVECAR from vasp_std cannot be read by vasp_ncl!",
        ["LNONCOLLINEAR", "SAXIS", "MAGMOM", "ISYM", "GGA_COMPAT", "LMAXMIX"], "lsorbit", "https://www.vasp.at/wiki/index.php/LSORBIT",
    ),
    (
        "LDAU", "vasp_wiki", "dft_u", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Activates on-site Coulomb interaction (DFT+U).",
        "MANDATORY Companions: LDAUTYPE (2=Dudarev), LDAUL, LDAUU, LDAUJ (length = number of POTCAR species), LMAXMIX=4 (d) or 6 (f), and LASPH=.TRUE.! In ASE, use `ldau_luj={...}` to avoid species-ordering bugs.",
        ["LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "LMAXMIX", "LASPH"], "ldau (plus ldau_luj dict in ASE)", "https://www.vasp.at/wiki/index.php/LDAU",
    ),
    (
        "LMAXMIX", "vasp_wiki", "dft_u", "integer (enum)", "2 | 4 | 6",
        "2", "None", "5.4+",
        "Maximum angular momentum l-quantum number of PAW one-center charge density passed through the charge-density mixer.",
        "CRITICAL: Must set LMAXMIX=4 for d-elements (3d/4d/5d DFT+U, hybrids, SOC, magnetic oxides) and LMAXMIX=6 for f-elements (lanthanides/actinides)!",
        ["LDAU", "LSORBIT", "LHFCALC"], "lmaxmix", "https://www.vasp.at/wiki/index.php/LMAXMIX",
    ),
    # --- Electrostatics, Symmetry, Parallelization, Output ---
    (
        "IDIPOL", "vasp_wiki", "electrostatics", "integer (enum)", "1 | 2 | 3 | 4",
        "0 (off)", "None", "5.4+",
        "Switches on monopole/dipole and quadrupole corrections to total energy (1/2/3 = along a/b/c for slabs; 4 = all 3D directions for molecules).",
        "For asymmetric slabs, pair IDIPOL=3 with LDIPOL=.TRUE. (and optionally DIPOL=center of slab). Do NOT combine IDIPOL/LDIPOL with charged electrolyte VASPsol cells or FNV charged-defect supercells!",
        ["LDIPOL", "DIPOL", "EFIELD", "LVHAR"], "idipol", "https://www.vasp.at/wiki/index.php/IDIPOL",
    ),
    (
        "LDIPOL", "vasp_wiki", "electrostatics", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Adds linear electrostatic potential correction across vacuum to cancel artificial periodic dipole interactions in slabs/molecules.",
        "Requires IDIPOL=1/2/3/4 and >=15 Å vacuum! Can slow SCF on first start — pre-converge with LDIPOL=.FALSE. and restart from WAVECAR/CHGCAR if SCF oscillates.",
        ["IDIPOL", "DIPOL", "LVHAR"], "ldipol", "https://www.vasp.at/wiki/index.php/LDIPOL",
    ),
    (
        "ISYM", "vasp_wiki", "symmetry", "integer (enum)", "-1 | 0 | 1 | 2 | 3",
        "2 (PAW) or 3 (LHFCALC)", "None", "5.4+",
        "Controls crystal symmetry usage (-1=completely off, 0=time-reversal k-point symmetry only, 2=memory-conserving symmetrization).",
        "MUST set ISYM=0 for AIMD (IBRION=0), MLFF, gas-phase molecules, and NEB/Dimer. MUST set ISYM=-1 (or 0) for SOC (LSORBIT=.TRUE.).",
        ["SYMPREC", "LSORBIT", "IBRION", "ML_LMLFF"], "isym", "https://www.vasp.at/wiki/index.php/ISYM",
    ),
    (
        "NCORE", "vasp_wiki", "parallelization", "integer", "[integer] >= 1 (divisor of ranks/KPAR)",
        "1", "None", "5.4+",
        "Number of compute cores working on an individual orbital (modern replacement for NPAR).",
        "NEVER set both NCORE and NPAR simultaneously! Set NCORE=1 (or omit) when running DFPT (IBRION=8), LEPSILON=.TRUE., LELF=.TRUE., or GPU OpenACC builds.",
        ["NPAR", "KPAR", "LPLANE"], "ncore", "https://www.vasp.at/wiki/index.php/NCORE",
    ),
    (
        "NPAR", "vasp_wiki", "parallelization", "integer", "[integer] >= 1",
        "Number of MPI ranks", "None", "5.4+",
        "Number of bands treated in parallel (legacy counterpart to NCORE: NPAR = N_ranks / (KPAR * NCORE)).",
        "Prefer NCORE over NPAR. NEVER set both NPAR and NCORE in the same INCAR!",
        ["NCORE", "KPAR"], "npar", "https://www.vasp.at/wiki/index.php/NPAR",
    ),
    (
        "KPAR", "vasp_wiki", "parallelization", "integer", "[integer] >= 1 (divisor of total MPI ranks)",
        "1", "None", "5.4+",
        "Number of k-points treated in parallel (highest-efficiency MPI scaling axis in VASP).",
        "KPAR must evenly divide total MPI ranks and ideally divide irreducible k-points. Always set KPAR=1 for Gamma-only calculations!",
        ["NCORE", "NPAR"], "kpar", "https://www.vasp.at/wiki/index.php/KPAR",
    ),
    (
        "LVHAR", "vasp_wiki", "output_files", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Writes total local electrostatic potential (ionic + Hartree ONLY, excluding V_xc) to LOCPOT.",
        "CRITICAL: Always use LVHAR=.TRUE. (NOT LVTOT=.TRUE.!) for surface work functions, VASPsol bulk electrolyte alignment, and FNV charged-defect potential alignment!",
        ["LVTOT", "IDIPOL", "LDIPOL"], "lvhar", "https://www.vasp.at/wiki/index.php/LVHAR",
    ),
    (
        "LAECHG", "vasp_wiki", "output_files", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Reconstructs all-electron core and valence charge densities into AECCAR0, AECCAR1, and AECCAR2.",
        "MANDATORY for Henkelman Bader charge analysis (`chgsum.pl AECCAR0 AECCAR2` -> `bader CHGCAR -ref CHGCAR_sum`). Pair with PREC=Accurate and ~1.5-2x finer NGXF/NGYF/NGZF!",
        ["LCHARG", "NGXF", "NGYF", "NGZF", "LELF"], "laechg", "https://www.vasp.at/wiki/index.php/LAECHG",
    ),
    (
        "LELF", "vasp_wiki", "output_files", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "5.4+",
        "Writes Electron Localization Function to ELFCAR.",
        "GOTCHA: Incompatible with NCORE > 1 (or NPAR != total cores) in VASP — set NCORE=1 (or omit NCORE/NPAR) when LELF=.TRUE.!",
        ["NCORE", "NPAR", "LAECHG"], "lelf", "https://www.vasp.at/wiki/index.php/LELF",
    ),
    (
        "LORBIT", "vasp_wiki", "dos_bands", "integer (enum)", "0 | 1 | 2 | 5 | 10 | 11 | 12 | 13 | 14",
        "0", "None", "5.4+",
        "Controls site- and orbital-projected DOSCAR and PROCAR output (11=PAW lm-decomposed PDOS & local magnetic moments without needing RWIGS).",
        "Use LORBIT=11 for PDOS, projected fat bands, and atom-resolved magnetization with PAW potentials.",
        ["NEDOS", "RWIGS", "ICHARG"], "lorbit", "https://www.vasp.at/wiki/index.php/LORBIT",
    ),
    (
        "KSPACING", "vasp_wiki", "kpoints", "real", "[real] > 0",
        "0.5", "Å^-1", "5.4+",
        "Smallest allowed spacing between k-points in reciprocal space (used ONLY when no KPOINTS file is present).",
        "CRITICAL: Ignored if a KPOINTS file exists in the directory! Typical production values: 0.15-0.20 Å^-1 (metals), 0.25-0.35 Å^-1 (insulators). Excellent for consistent k-density across supercells in MACE training datasets. Always pair with KGAMMA=.TRUE..",
        ["KGAMMA", "KPAR"], "kspacing (omit kpts in ASE!)", "https://www.vasp.at/wiki/index.php/KSPACING",
    ),
    # --- AIMD ---
    (
        "MDALGO", "vasp_wiki", "aimd", "integer (enum)", "0 | 1 | 2 | 3 | 4 | 5 | 13",
        "0", "None", "5.4+",
        "Selects Molecular Dynamics thermostat when IBRION=0: 0=standard/NVE, 1=Andersen, 2=Nosé-Hoover (NVT only), 3=Langevin (NVT & NpT!), 4=Nosé-Hoover chains, 5=CSVR.",
        "CRITICAL: For NpT MD (ISIF=3 + IBRION=0), MUST use MDALGO=3 (Langevin + Parrinello-Rahman with LANGEVIN_GAMMA, LANGEVIN_GAMMA_L, PMASS)! MDALGO=2 does NOT support NpT!",
        ["IBRION", "TEBEG", "TEEND", "SMASS", "POTIM", "LANGEVIN_GAMMA", "PMASS"], "mdalgo", "https://www.vasp.at/wiki/index.php/MDALGO",
    ),
    # --- VASP On-the-Fly MLFF (VASP 6.3 - 6.5) ---
    (
        "ML_LMLFF", "vasp_wiki", "mlff", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "6.3+",
        "Master switch enabling VASP's built-in on-the-fly machine-learned force field (MLFF) engine.",
        "Requires VASP >= 6.3 (6.4+ recommended for ML_MODE). Set ISYM=0 for MD training/production runs.",
        ["ML_MODE", "ML_ISTART", "ML_MB", "ML_MCONF", "ML_RCUT1", "ML_RCUT2", "ML_LFAST"], "ml_lmlff", "https://www.vasp.at/wiki/index.php/ML_LMLFF",
    ),
    (
        "ML_MODE", "vasp_wiki", "mlff", "string (enum)", "train | refit | refitbayesian | run | select",
        "None (falls back to ML_ISTART)", "None", "6.4+",
        "High-level meta-tag (VASP 6.4+) that configures MLFF operating mode: train (on-the-fly active learning), refit (fast production ML_FFN), refitbayesian (ML_FFN with uncertainty), run (pure ML inference), select (re-select local reference configs).",
        "Requires VASP >= 6.4! Do not confuse ML_ABN/ML_FFN (output files) with ML_AB/ML_FF (input files) — you must copy ML_ABN->ML_AB before refit and ML_FFN->ML_FF before run!",
        ["ML_LMLFF", "ML_ISTART", "ML_LFAST", "ML_OUTBLOCK"], "ml_mode", "https://www.vasp.at/wiki/index.php/ML_MODE",
    ),
    (
        "ML_ISTART", "vasp_wiki", "mlff", "integer (enum)", "0 | 1 | 2 | 3 | 4",
        "0", "None", "6.3+",
        "Low-level MLFF mode selector (0=train from scratch, 1=continue training from ML_AB, 2=pure ML run from ML_FF, 3=re-select from ML_AB, 4=refit from ML_AB).",
        "In VASP 6.4+, prefer the clearer ML_MODE tag (avoid conflicting ML_MODE and ML_ISTART in the same INCAR).",
        ["ML_LMLFF", "ML_MODE", "ML_LFAST"], "ml_istart", "https://www.vasp.at/wiki/index.php/ML_ISTART",
    ),
    (
        "ML_LFAST", "vasp_wiki", "mlff", "logical", ".TRUE. | .FALSE.",
        ".FALSE. (.TRUE. when ML_MODE=refit)", "None", "6.4+",
        "Enables fast execution mode for ML_FFN (drops Bayesian error covariance arrays for 10-50x faster pure MLMD).",
        "Must be enabled during refit (ML_MODE=refit) to produce a fast ML_FFN file; Bayesian error estimates (BEEF) are disabled in fast mode.",
        ["ML_MODE", "ML_LMLFF", "ML_OUTBLOCK"], "ml_lfast", "https://www.vasp.at/wiki/index.php/ML_LFAST",
    ),
    (
        "ML_MB", "vasp_wiki", "mlff", "integer", "[integer] > 0",
        "1500", "None", "6.3+",
        "Maximum number of local reference configurations per atomic species stored in the MLFF basis.",
        "Increase to 2500-4000 for chemically complex multicomponent alloys/interfaces if memory allows; impacts memory quadratically during training.",
        ["ML_MCONF", "ML_LMLFF", "ML_MODE"], "ml_mb", "https://www.vasp.at/wiki/index.php/ML_MB",
    ),
    (
        "ML_MCONF", "vasp_wiki", "mlff", "integer", "[integer] > 0",
        "1500", "None", "6.3+",
        "Maximum number of DFT training structures stored in ML_AB during on-the-fly learning.",
        "Increase if long multi-temperature training runs exceed 1500 DFT snapshots.",
        ["ML_MB", "ML_LMLFF", "ML_CTIFOR"], "ml_mconf", "https://www.vasp.at/wiki/index.php/ML_MCONF",
    ),
    (
        "ML_CTIFOR", "vasp_wiki", "mlff", "real", "[real] > 0",
        "0.002", "eV/Å", "6.3+",
        "Initial Bayesian force-error threshold triggering DFT recalculation during MLFF training.",
        "Automatically updated on the fly when ML_ICRITERIA=1 (default); lower values trigger more DFT calls (higher accuracy, higher cost).",
        ["ML_LMLFF", "ML_ICRITERIA", "ML_WTIFOR"], "ml_ctifor", "https://www.vasp.at/wiki/index.php/ML_CTIFOR",
    ),
    (
        "ML_OUTBLOCK", "vasp_wiki", "mlff", "integer", "[integer] >= 1",
        "1", "steps", "6.4+",
        "Controls interval (in MD steps) for writing OUTCAR/XDATCAR/vasprun.xml output during ML_MODE=run.",
        "Set ML_OUTBLOCK=50 or 100 during 100,000+ step production MLFF MD to prevent multi-gigabyte disk I/O bottlenecks!",
        ["ML_MODE", "ML_OUTPUT_MODE", "ML_LMLFF"], "ml_outblock", "https://www.vasp.at/wiki/index.php/ML_OUTBLOCK",
    ),

    # =========================================================================
    # COMPLETE HENKELMAN VTST TOOLS INCAR TAGS (Verified from theory.cm.utexas.edu/vtsttools)
    # =========================================================================
    (
        "ICHAIN", "vtst", "neb_ts", "integer (enum)", "0 | 1 | 2 | 3",
        "0", "None", "VTST patch",
        "Selects the Henkelman VTST method: 0=NEB/CI-NEB (default), 1=Dynamical Matrix, 2=Dimer saddle-point search, 3=Lanczos min-mode following.",
        "Requires VASP compiled with VTST (chain.F)! For ICHAIN=1, 2, 3 (and NEB with IOPT>0), MUST set IBRION=3, POTIM=0, and NEGATIVE EDIFFG!",
        ["IOPT", "IBRION", "POTIM", "IMAGES", "LCLIMB", "EDIFFG"], "ichain", "https://theory.cm.utexas.edu/vtsttools/",
    ),
    (
        "LCLIMB", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".TRUE. (in modern VTST)", "None", "VTST patch",
        "Enables the Climbing-Image NEB (CI-NEB) method, driving the highest-energy image directly up to the exact saddle point by inverting its tangent force.",
        "Requires VTST! Best practice: pre-converge rough initial band with LCLIMB=.FALSE. + IOPT=3/7 until forces < 0.1 eV/Å, then switch LCLIMB=.TRUE. to converge the saddle point cleanly.",
        ["ICHAIN", "IMAGES", "SPRING", "IOPT", "LDNEB", "LTANGENTOLD"], "lclimb", "https://theory.cm.utexas.edu/vtsttools/neb.html",
    ),
    (
        "LTANGENTOLD", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VTST patch",
        "Reverts NEB tangent definition to the legacy central-difference tangent instead of the improved Henkelman-Jónsson upwind tangent.",
        "Keep .FALSE. (default) — the improved upwind tangent prevents kinks in the elastic band.",
        ["ICHAIN", "LCLIMB", "LDNEB", "SPRING"], "ltangentold", "https://theory.cm.utexas.edu/vtsttools/neb.html",
    ),
    (
        "LDNEB", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VTST patch",
        "Enables modified doubly-nudged elastic band (DNEB) to stabilize high-force or poorly converged initial bands.",
        "Usually keep .FALSE. for final convergence; only enable temporarily if band kinks severely.",
        ["ICHAIN", "LCLIMB", "SPRING"], "ldneb", "https://theory.cm.utexas.edu/vtsttools/neb.html",
    ),
    (
        "LNEBCELL", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VTST patch",
        "Enables Solid-State NEB (SS-NEB) to optimize BOTH atomic coordinates AND lattice vectors along a solid-state phase-transition pathway.",
        "MUST pair LNEBCELL=.TRUE. with ISIF=3, IBRION=3, POTIM=0, and IOPT=3 (Quick-Min) or IOPT=7 (FIRE)!",
        ["JACOBIAN", "ISIF", "IOPT", "ICHAIN", "IMAGES"], "lnebcell", "https://theory.cm.utexas.edu/vtsttools/neb.html",
    ),
    (
        "JACOBIAN", "vtst", "neb_ts", "real", "[real] > 0",
        "(Omega/N)^(1/3) * N^(1/2)", "Å", "VTST patch",
        "Weighting factor balancing lattice-vector motion against atomic motion in Solid-State NEB (LNEBCELL=.TRUE.).",
        "Default automatic scaling works well for most crystals; adjust only if lattice or internal coordinates converge much slower than the other.",
        ["LNEBCELL", "ISIF", "IOPT"], "jacobian", "https://theory.cm.utexas.edu/vtsttools/neb.html",
    ),
    (
        "IOPT", "vtst", "neb_ts", "integer (enum)", "0 | 1 | 2 | 3 | 4 | 7 | 8",
        "0 (VASP native IBRION)", "None", "VTST patch",
        "Selects Henkelman VTST force-based optimizer: 0=VASP native, 1=LBFGS, 2=CG (force-based), 3=Quick-Min (QM), 4=Steepest Descent (SD), 7=FIRE, 8=ML-PYAMFF.",
        "CRITICAL: Whenever IOPT > 0, you MUST set IBRION=3, POTIM=0, and NEGATIVE EDIFFG! Recommendations: IOPT=7 (FIRE) or 3 (QM) for rough NEB/high forces; IOPT=1 (LBFGS) for smooth NEB; IOPT=2 (CG) for Dimer/Lanczos.",
        ["IBRION", "POTIM", "EDIFFG", "MAXMOVE", "ICHAIN"], "iopt", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "MAXMOVE", "vtst", "neb_ts", "real", "[real] > 0",
        "0.2", "Å", "VTST patch",
        "Maximum allowed atomic translation step size (in Å) per ionic step across VTST optimizers (IOPT=1, 2, 3, 4, 7).",
        "Reduce to 0.05-0.10 Å if atoms overshoot on steep potentials or near sensitive transition states.",
        ["IOPT", "TIMESTEP", "FDSTEP"], "maxmove", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "ILBFGSMEM", "vtst", "neb_ts", "integer", "[integer] > 0",
        "20", "None", "VTST patch",
        "Number of previous ionic steps stored to build the inverse Hessian approximation in VTST LBFGS (IOPT=1).",
        "Active only when IOPT=1.",
        ["IOPT", "LGLOBAL", "LAUTOSCALE", "INVCURV"], "ilbfgsmem", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "LGLOBAL", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".TRUE.", "None", "VTST patch",
        "When IOPT=1 (LBFGS) on an NEB calculation, optimizes all images globally in a single combined vector space (.TRUE.) vs image-by-image (.FALSE.).",
        "Keep .TRUE. (default) for faster, coupled NEB convergence.",
        ["IOPT", "ILBFGSMEM", "LAUTOSCALE"], "lglobal", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "LAUTOSCALE", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".TRUE.", "None", "VTST patch",
        "Automatically determines initial inverse curvature (INVCURV) for VTST LBFGS (IOPT=1).",
        "Active only when IOPT=1; keeps LBFGS well-scaled automatically.",
        ["IOPT", "INVCURV", "LLINEOPT"], "lautoscale", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "INVCURV", "vtst", "neb_ts", "real", "[real] > 0",
        "0.01", "Å^2/eV", "VTST patch",
        "Initial inverse curvature used to initialize the inverse Hessian in VTST LBFGS (IOPT=1) when LAUTOSCALE=.FALSE..",
        "Only used when IOPT=1 and LAUTOSCALE=.FALSE..",
        ["IOPT", "LAUTOSCALE"], "invcurv", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "LLINEOPT", "vtst", "neb_ts", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VTST patch",
        "Enables a force-based line minimizer for translation steps in VTST LBFGS (IOPT=1).",
        "Active only when IOPT=1; uses FDSTEP when enabled.",
        ["IOPT", "FDSTEP", "LAUTOSCALE"], "llineopt", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FDSTEP", "vtst", "neb_ts", "real", "[real] > 0",
        "5E-3", "Å", "VTST patch",
        "Finite-difference trial step size (Å) used to evaluate curvature in VTST CG (IOPT=2) and LBFGS line optimizer (IOPT=1, LLINEOPT=.TRUE.).",
        "Requires tight EDIFF (<=1E-6 or 1E-7) so force differences across 0.005 Å are noise-free!",
        ["IOPT", "LLINEOPT", "EDIFF"], "fdstep", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "TIMESTEP", "vtst", "neb_ts", "real", "[real] > 0",
        "0.1", "fs", "VTST patch",
        "Dynamical time step for VTST Quick-Min (IOPT=3) and initial time step for FIRE (IOPT=7).",
        "Active when IOPT=3 or IOPT=7. Lower to 0.05 if initial forces are very large.",
        ["IOPT", "MAXMOVE", "FTIMEMAX", "FALPHA"], "timestep", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "SDALPHA", "vtst", "neb_ts", "real", "[real] > 0",
        "0.01", "Å^2/eV", "VTST patch",
        "Ratio between force and displacement step size in VTST Steepest Descent (IOPT=4).",
        "Active only when IOPT=4.",
        ["IOPT", "MAXMOVE"], "sdalpha", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FTIMEMAX", "vtst", "neb_ts", "real", "[real] > 0",
        "1.0", "fs", "VTST patch",
        "Maximum allowed dynamical time step for VTST FIRE optimizer (IOPT=7).",
        "Active only when IOPT=7 (FIRE).",
        ["IOPT", "TIMESTEP", "FTIMEDEC", "FTIMEINC", "FALPHA", "FNMIN"], "ftimemax", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FTIMEDEC", "vtst", "neb_ts", "real", "0 < [real] < 1",
        "0.5", "None", "VTST patch",
        "Multiplicative factor to decrease dt when power P <= 0 in VTST FIRE (IOPT=7).",
        "Active only when IOPT=7.",
        ["IOPT", "FTIMEMAX", "FTIMEINC", "FALPHA"], "ftimedec", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FTIMEINC", "vtst", "neb_ts", "real", "[real] > 1",
        "1.1", "None", "VTST patch",
        "Multiplicative factor to increase dt after FNMIN uphill-free steps in VTST FIRE (IOPT=7).",
        "Active only when IOPT=7.",
        ["IOPT", "FTIMEMAX", "FTIMEDEC", "FNMIN"], "ftimeinc", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FALPHA", "vtst", "neb_ts", "real", "0 < [real] < 1",
        "0.1", "None", "VTST patch",
        "Initial velocity-damping mixing parameter alpha in VTST FIRE optimizer (IOPT=7).",
        "Active only when IOPT=7.",
        ["IOPT", "TIMESTEP", "FTIMEMAX", "FNMIN"], "falpha", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "FNMIN", "vtst", "neb_ts", "integer", "[integer] >= 1",
        "5", "None", "VTST patch",
        "Minimum number of consecutive downhill iterations before FIRE (IOPT=7) accelerates dt and reduces alpha.",
        "Active only when IOPT=7.",
        ["IOPT", "FTIMEINC", "FALPHA"], "fnmin", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    # VTST Dimer (ICHAIN=2)
    (
        "DDR", "vtst", "neb_ts", "real", "[real] > 0",
        "5E-3", "Å", "VTST patch",
        "Dimer separation distance (2 * delta_R between the two dimer images) for VTST Dimer method (ICHAIN=2).",
        "Requires tight EDIFF (1E-7 to 1E-8) and LREAL=.FALSE. so forces at 0.005 Å separation yield accurate curvature!",
        ["ICHAIN", "DROTMAX", "DFNMIN", "DFNMAX", "EDIFF"], "ddr", "https://theory.cm.utexas.edu/vtsttools/dimer.html",
    ),
    (
        "DROTMAX", "vtst", "neb_ts", "integer", "[integer] >= 1",
        "1 (often set to 4-10)", "None", "VTST patch",
        "Maximum number of dimer rotation steps performed per translational step (ICHAIN=2).",
        "Set to 4-10 when starting far from the saddle point or from a rough MODECAR.",
        ["ICHAIN", "DDR", "DFNMIN", "DFNMAX"], "drotmax", "https://theory.cm.utexas.edu/vtsttools/dimer.html",
    ),
    (
        "DFNMIN", "vtst", "neb_ts", "real", "[real] > 0",
        "0.01", "eV/Å", "VTST patch",
        "Rotational force magnitude below which the VTST dimer (ICHAIN=2) skips rotation.",
        "Active only for ICHAIN=2 (Dimer).",
        ["ICHAIN", "DFNMAX", "DROTMAX", "DDR"], "dfnmin", "https://theory.cm.utexas.edu/vtsttools/dimer.html",
    ),
    (
        "DFNMAX", "vtst", "neb_ts", "real", "[real] > DFNMIN",
        "1.0", "eV/Å", "VTST patch",
        "Rotational force magnitude threshold controlling when VTST dimer (ICHAIN=2) stops rotating.",
        "If rotational force is between DFNMIN and DFNMAX, at least one rotational iteration is performed.",
        ["ICHAIN", "DFNMIN", "DROTMAX", "DDR"], "dfnmax", "https://theory.cm.utexas.edu/vtsttools/dimer.html",
    ),
    # VTST Lanczos (ICHAIN=3)
    (
        "SLTOL", "vtst", "neb_ts", "real", "[real] > 0",
        "0.01", "None", "VTST patch",
        "Relative eigenvalue convergence tolerance for the lowest curvature mode in VTST Lanczos (ICHAIN=3).",
        "Pair with ICHAIN=3, IBRION=3, POTIM=0, EDIFF=1E-8, LREAL=.FALSE..",
        ["ICHAIN", "SDR", "SNL", "EDIFF"], "sltol", "https://theory.cm.utexas.edu/vtsttools/lanczos.html",
    ),
    (
        "SDR", "vtst", "neb_ts", "real", "[real] > 0",
        "0.001", "Å", "VTST patch",
        "Finite-difference displacement step size for Krylov curvature evaluations in VTST Lanczos (ICHAIN=3).",
        "Very small step (0.001 Å) strictly requires EDIFF=1E-8 and LREAL=.FALSE.!",
        ["ICHAIN", "SLTOL", "SNL", "EDIFF"], "sdr", "https://theory.cm.utexas.edu/vtsttools/lanczos.html",
    ),
    (
        "SNL", "vtst", "neb_ts", "integer", "[integer] >= 2",
        "20", "None", "VTST patch",
        "Maximum dimension of the Krylov/Lanczos tridiagonal matrix per translation step in VTST Lanczos (ICHAIN=3).",
        "Active only when ICHAIN=3.",
        ["ICHAIN", "SLTOL", "SDR"], "snl", "https://theory.cm.utexas.edu/vtsttools/lanczos.html",
    ),
    # VTST ML-PYAMFF (IOPT=8)
    (
        "PYAMFF_MODEL", "vtst", "neb_ts", "string", "[filename]",
        "mlff.pyamff", "None", "VTST patch (IOPT=8)",
        "Input filename containing neural network architecture parameters for VTST ML-PYAMFF surrogate optimizer (IOPT=8).",
        "Active only when IOPT=8 (requires VTST built with PyAMFF support).",
        ["IOPT", "PYAMFF_OPT", "PYAMFF_SWFTOL", "PYAMFF_MAXITER"], "pyamff_model", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_CONV", "vtst", "neb_ts", "string (enum)", "GRADNORM | RMSE",
        "GRADNORM", "None", "VTST patch (IOPT=8)",
        "Convergence criterion for neural network training inside VTST ML-PYAMFF (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_ETOL", "PYAMFF_FTOL", "PYAMFF_TOL"], "pyamff_conv", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_ETOL", "vtst", "neb_ts", "real", "[real] > 0",
        "0.001", "eV", "VTST patch (IOPT=8)",
        "Energy RMSE convergence tolerance for PyAMFF surrogate training (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_FTOL", "PYAMFF_CONV"], "pyamff_etol", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_FTOL", "vtst", "neb_ts", "real", "[real] > 0",
        "0.01", "eV/Å", "VTST patch (IOPT=8)",
        "Force RMSE convergence tolerance for PyAMFF surrogate training (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_ETOL", "PYAMFF_FCOEFF"], "pyamff_ftol", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_TOL", "vtst", "neb_ts", "real", "[real] > 0",
        "0.001", "None", "VTST patch (IOPT=8)",
        "Gradient-norm tolerance for PyAMFF neural network training when PYAMFF_CONV=GRADNORM (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_CONV"], "pyamff_tol", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_FCOEFF", "vtst", "neb_ts", "real", "[real] >= 0",
        "1.0", "None", "VTST patch (IOPT=8)",
        "Weight of force loss contribution during PyAMFF neural network training (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_FTOL"], "pyamff_fcoeff", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_MAXEPOCH", "vtst", "neb_ts", "integer", "[integer] > 0",
        "2000", "None", "VTST patch (IOPT=8)",
        "Maximum training epochs per surrogate refit in VTST ML-PYAMFF (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_OPT"], "pyamff_maxepoch", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_OPT", "vtst", "neb_ts", "string (enum)", "RPROP | ADAM | LBFGS",
        "RPROP", "None", "VTST patch (IOPT=8)",
        "Training optimizer for the PyAMFF neural network weights (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_MAXEPOCH"], "pyamff_opt", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_SWFTOL", "vtst", "neb_ts", "real", "[real] > 0",
        "0.05", "eV/Å", "VTST patch (IOPT=8)",
        "Force threshold below which VTST ML-PYAMFF (IOPT=8) switches from surrogate ML steps to direct LBFGS.",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_MAXMOVE", "PYAMFF_MAXITER"], "pyamff_swftol", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_MAXMOVE", "vtst", "neb_ts", "real", "[real] > 0",
        "0.5", "Å", "VTST patch (IOPT=8)",
        "Maximum total translation allowed per surrogate relaxation cycle on the PyAMFF PES (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_MAXITER", "PYAMFF_SWFTOL"], "pyamff_maxmove", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),
    (
        "PYAMFF_MAXITER", "vtst", "neb_ts", "integer", "[integer] > 0",
        "30", "None", "VTST patch (IOPT=8)",
        "Maximum relaxation steps performed on the PyAMFF surrogate PES before verifying with DFT (IOPT=8).",
        "Active only when IOPT=8.",
        ["IOPT", "PYAMFF_MAXMOVE"], "pyamff_maxiter", "https://theory.cm.utexas.edu/vtsttools/optimizers.html",
    ),

    # =========================================================================
    # COMPLETE VASPSOL (master & NLN_KAPPA_R2C535) + VASPSOL++ (ISOL=2) TAGS
    # =========================================================================
    (
        "LSOL", "vaspsol", "solvation", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VASPsol / VASPsol++ patch",
        "Master switch enabling VASPsol / VASPsol++ continuum implicit solvation.",
        "CRITICAL: Always converge vacuum WAVECAR first (LWAVE=.TRUE.), then restart with LSOL=.TRUE., ISTART=1, PREC=Accurate, and high ENCUT (>=450-500 eV) to resolve the cavitation grid cleanly!",
        ["EB_K", "TAU", "NC_K", "SIGMA_K", "LAMBDA_D_K", "ISOL", "LNLSOL", "ISTART"], "lsol", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "EB_K", "vaspsol", "solvation", "real", "[real] >= 1.0",
        "78.4 (water at 298 K)", "None (relative permittivity)", "VASPsol / VASPsol++ patch",
        "Bulk relative dielectric constant (static permittivity) of the implicit solvent (78.4=water, 37.5=acetonitrile, 46.7=DMSO, 24.5=ethanol).",
        "Some VASPsol++ builds/wrappers also accept EPS_BULK; verify which name your compiled solvation.F parses.",
        ["LSOL", "TAU", "LAMBDA_D_K", "EPS_BULK"], "eb_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "NC_K", "vaspsol", "solvation", "real", "[real] > 0",
        "0.0025 (ISOL=1 linear) | 0.015 (ISOL=2 VASPsol++)", "e/Å^3", "VASPsol / VASPsol++ patch",
        "Cutoff electron density defining the solute-solvent dielectric cavity boundary.",
        "CAUTION: Do NOT mix the nonlinear cutoff (0.015) with linear ionic screening (ISOL=1 / LAMBDA_D_K) — larger potentials will violate linear Poisson-Boltzmann assumptions!",
        ["LSOL", "SIGMA_K", "TAU", "ISOL"], "nc_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "SIGMA_K", "vaspsol", "solvation", "real", "[real] > 0",
        "0.6", "None", "VASPsol / VASPsol++ patch",
        "Width/smoothness parameter controlling the transition steepness of the dielectric cavity function.",
        "Leave at default 0.6 unless explicitly re-parameterizing a solvent model.",
        ["LSOL", "NC_K", "TAU"], "sigma_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "TAU", "vaspsol", "solvation", "real", "[real] >= 0",
        "5.25E-4 (ISOL=1) | 8.79E-4 (ISOL=2) | 9.23E-4 (NLN_KAPPA)", "eV/Å^2", "VASPsol / VASPsol++ patch",
        "Effective surface tension parameter for the cavitation free-energy term. Set TAU=0 to neglect cavitation energy.",
        "Cavitation forces require fine FFT grids (PREC=Accurate, high ENCUT). Setting TAU=0 eliminates cavitation grid noise for charged metallic slabs in electrocatalysis (very common practice — cite explicitly!).",
        ["LSOL", "NC_K", "EB_K", "PREC"], "tau", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "LAMBDA_D_K", "vaspsol", "solvation", "real", "[real] >= 0 (0 = off)",
        "0.0 (no ionic screening; 3.04 Å = 1 M 1:1 aqueous electrolyte at 298 K)", "Å", "VASPsol / VASPsol++ patch",
        "Debye screening length in Å for the linearized Poisson-Boltzmann implicit electrolyte model.",
        "ESSENTIAL for charged slabs (NELECT != neutral): provides counter-charge screening so cell energy doesn't diverge! Remember to extract FERMI_SHIFT from stdout and apply E_F + FERMI_SHIFT and Q*FERMI_SHIFT corrections!",
        ["LSOL", "NELECT", "EB_K", "C_MOLAR", "ISOL"], "lambda_d_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "EDIFFSOL", "vaspsol", "solvation", "real", "[real] > 0",
        "1E-8", "None", "VASPsol patch",
        "Convergence tolerance for the internal conjugate-gradient Poisson-Boltzmann solver inside VASPsol.",
        "Tighten only if Poisson-Boltzmann residual warnings appear in stdout.",
        ["LSOL", "EDIFF"], "ediffsol", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "LRHOB", "vaspsol", "solvation", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VASPsol / VASPsol++ patch",
        "Writes the solvent bound charge density to file `RHOB` (CHGCAR format).",
        "PERFORMANCE GOTCHA: VASPsol writes RHOB on EVERY SINGLE SCF iteration, severely slowing down large calculations! Always keep LRHOB=.FALSE. during relaxation and run a separate static single-point restart from WAVECAR if you want to visualize RHOB.",
        ["LSOL", "LRHOION"], "lrhob", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "LRHOION", "vaspsol", "solvation", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VASPsol patch",
        "Writes the ionic electrolyte screening charge density to file `RHOION` (CHGCAR format).",
        "Like LRHOB, only enable in a final static post-processing step to avoid heavy per-SCF disk I/O.",
        ["LSOL", "LRHOB", "LAMBDA_D_K"], "lrhoion", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "SIGMA_NC_K", "vaspsol", "solvation", "real", "[real] > 0",
        "0.6", "None", "VASPsol patch",
        "Width parameter for optional nuclear-core charge smoothing inside VASPsol (advanced solvation.F parameter).",
        "Advanced parameter — leave at default unless explicitly calibrating nuclear-core cavity terms.",
        ["LSOL", "SIGMA_RC_K", "CORE_C"], "sigma_nc_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "SIGMA_RC_K", "vaspsol", "solvation", "real_array", "[real array] (per POTCAR species)",
        "From POTCAR", "Å", "VASPsol patch",
        "Core-charge radius per species for VASPsol core-charge smoothing (advanced solvation.F parameter).",
        "Advanced parameter; length matches number of POTCAR species.",
        ["LSOL", "SIGMA_NC_K", "CORE_C"], "sigma_rc_k", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "CORE_C", "vaspsol", "solvation", "real_array", "[real array] (per POTCAR species)",
        "From POTCAR", "e", "VASPsol patch",
        "Core charge per species for VASPsol core-charge cavity terms (advanced solvation.F parameter).",
        "Advanced parameter.",
        ["LSOL", "SIGMA_RC_K"], "core_c", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "LJDFTX", "vaspsol", "solvation", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VASPsol patch",
        "Compatibility flag inside henniggroup/VASPsol for comparing/matching JDFTx cavity conventions.",
        "Leave .FALSE. for standard VASPsol workflows.",
        ["LSOL"], "ljdftx", "https://github.com/henniggroup/VASPsol",
    ),
    # Nonlinear VASPsol (NLN_KAPPA_R2C535 branch)
    (
        "LNLSOL", "vaspsol_pp", "solvation", "logical", ".TRUE. | .FALSE.",
        ".FALSE.", "None", "VASPsol NLN_KAPPA branch",
        "Enables the nonlinear continuum solvent & finite-size electrolyte model in the henniggroup/VASPsol `NLN_KAPPA_R2C535` branch.",
        "CRITICAL: When LNLSOL=.TRUE., you MUST explicitly set RION_K (ionic radii in Å)! Leaving RION_K at its huge default (~500 Å) causes the ionic screening energy to blow up!",
        ["LSOL", "NSOL_K", "EINFTY_K", "P0_K", "NION_COUNT_K", "NION_K", "ZION_K", "RION_K"], "lnlsol", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "NSOL_K", "vaspsol_pp", "solvation", "real", "[real] > 0",
        "55.35 (water at 298 K)", "mol/L", "VASPsol NLN_KAPPA branch",
        "Bulk molar concentration of the solvent molecules (55.35 mol/L for liquid water) for nonlinear dielectric saturation (LNLSOL=.TRUE.).",
        "Active with LNLSOL=.TRUE..",
        ["LNLSOL", "EINFTY_K", "P0_K", "EB_K"], "nsol_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "EINFTY_K", "vaspsol_pp", "solvation", "real", "[real] >= 1.0",
        "1.78 (water optical dielectric)", "None", "VASPsol NLN_KAPPA branch",
        "High-frequency (optical) relative dielectric permittivity of the solvent for nonlinear VASPsol (LNLSOL=.TRUE.).",
        "Active with LNLSOL=.TRUE..",
        ["LNLSOL", "EB_K", "NSOL_K", "P0_K"], "einfty_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "P0_K", "vaspsol_pp", "solvation", "real", "[real] >= 0",
        "2.3892 (water)", "Debye", "VASPsol NLN_KAPPA branch",
        "Effective permanent dipole moment of a solvent molecule in Debye for nonlinear dielectric response (LNLSOL=.TRUE.).",
        "Active with LNLSOL=.TRUE..",
        ["LNLSOL", "NSOL_K", "EINFTY_K"], "p0_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "NION_COUNT_K", "vaspsol_pp", "solvation", "integer", "[integer] >= 0",
        "0", "None", "VASPsol NLN_KAPPA branch",
        "Number of distinct electrolyte ion species (e.g. 2 for K+ and ClO4-) in nonlinear VASPsol (LNLSOL=.TRUE.).",
        "Must match the number of entries in NION_K, ZION_K, and RION_K.",
        ["LNLSOL", "NION_K", "ZION_K", "RION_K"], "nion_count_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "NION_K", "vaspsol_pp", "solvation", "real_array", "[real array] (NION_COUNT_K values)",
        "None", "mol/L", "VASPsol NLN_KAPPA branch",
        "Bulk molar concentration of each electrolyte ion species (e.g. `1.0 1.0`) in nonlinear VASPsol.",
        "Ensure overall bulk electroneutrality: sum(NION_K * ZION_K) = 0!",
        ["LNLSOL", "NION_COUNT_K", "ZION_K", "RION_K"], "nion_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "ZION_K", "vaspsol_pp", "solvation", "real_array", "[real array] (NION_COUNT_K values)",
        "None", "e", "VASPsol NLN_KAPPA branch",
        "Formal charge of each electrolyte ion species (e.g. `1 -1`) in nonlinear VASPsol.",
        "Ensure bulk electroneutrality: sum(NION_K * ZION_K) = 0!",
        ["LNLSOL", "NION_COUNT_K", "NION_K", "RION_K"], "zion_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    (
        "RION_K", "vaspsol_pp", "solvation", "real_array", "[real array] (NION_COUNT_K values)",
        "~500 (MUST BE SET EXPLICITLY!)", "Å", "VASPsol NLN_KAPPA branch",
        "Effective hydrated ionic radii in Å for each electrolyte ion species (e.g. `1.52 2.26` for K+/ClO4-) in nonlinear VASPsol.",
        "CRITICAL: Always set RION_K explicitly when LNLSOL=.TRUE. — leaving the default causes steric packing divergence!",
        ["LNLSOL", "NION_COUNT_K", "NION_K", "ZION_K"], "rion_k", "https://github.com/henniggroup/VASPsol/tree/NLN_KAPPA_R2C535",
    ),
    # VASPsol++ (ISOL=2 nonlocal/nonlinear framework)
    (
        "ISOL", "vaspsol_pp", "solvation", "integer (enum)", "1 | 2",
        "1", "None", "VASPsol++ patch",
        "Selects solvation model in VASPsol++: 1=classic linear/local VASPsol PCM, 2=VASPsol++ nonlocal & nonlinear implicit solvent/electrolyte model.",
        "Requires LSOL=.TRUE.. When ISOL=2 with mobile ions (C_MOLAR > 0), ALWAYS explicitly set R_ION (e.g. 4.0 Å)!",
        ["LSOL", "C_MOLAR", "R_ION", "R_SOLV", "EPS_BULK", "LNLION", "ZION"], "isol", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "C_MOLAR", "vaspsol_pp", "solvation", "real", "[real] >= 0",
        "0.0", "mol/L (M)", "VASPsol++ patch",
        "Bulk molar electrolyte concentration in VASPsol++ (ISOL=2), e.g., `C_MOLAR = 1.0` for 1 M electrolyte.",
        "Active with ISOL=2; pair with explicit R_ION (e.g. 4.0 Å) and ZION (default 1.0).",
        ["ISOL", "LSOL", "R_ION", "ZION", "LNLION"], "c_molar", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "R_ION", "vaspsol_pp", "solvation", "real", "[real] > 0",
        "R_SOLV (too small — set 2.0-4.0 Å explicitly!)", "Å", "VASPsol++ patch",
        "Effective solvated ionic radius in Å defining the ionic cavity and steric packing limit in VASPsol++ (ISOL=2).",
        "CRITICAL: Always set R_ION explicitly (typically 3.0-4.0 Å for hydrated aqueous ions) when ISOL=2 and C_MOLAR > 0!",
        ["ISOL", "C_MOLAR", "R_SOLV", "LNLION"], "r_ion", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "R_SOLV", "vaspsol_pp", "solvation", "real", "[real] > 0",
        "1.40 (water)", "Å", "VASPsol++ patch",
        "Effective solvent molecule radius in Å used to construct the nonlocal dielectric cavity in VASPsol++ (ISOL=2).",
        "Default 1.40 Å corresponds to water.",
        ["ISOL", "R_ION", "EPS_BULK"], "r_solv", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "EPS_BULK", "vaspsol_pp", "solvation", "real", "[real] >= 1.0",
        "78.4 (water)", "None", "VASPsol++ patch",
        "Bulk relative static permittivity (dielectric constant) of the solvent in VASPsol++ (alias/successor to EB_K in some VASPsol++ forks).",
        "Check your VASPsol++ build docs whether it parses EPS_BULK or EB_K — avoid specifying conflicting values for both.",
        ["ISOL", "EB_K", "EPS_INF", "LSOL"], "eps_bulk", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "EPS_INF", "vaspsol_pp", "solvation", "real", "[real] >= 1.0",
        "1.78 (water)", "None", "VASPsol++ patch",
        "Optical (high-frequency) relative dielectric constant of the solvent in VASPsol++.",
        "Used in nonlocal/nonlinear dielectric saturation models.",
        ["ISOL", "EPS_BULK", "EINFTY_K"], "eps_inf", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "LNLION", "vaspsol_pp", "solvation", "logical", ".TRUE. | .FALSE.",
        ".TRUE. (with ISOL=2)", "None", "VASPsol++ patch",
        "Enables nonlinear (size-modified Poisson-Boltzmann) ionic screening in VASPsol++ (ISOL=2).",
        "Keep .TRUE. with ISOL=2 and explicit R_ION for realistic electrical double-layer capacitance at high electrode potentials.",
        ["ISOL", "C_MOLAR", "R_ION", "ZION"], "lnlion", "https://github.com/henniggroup/VASPsol",
    ),
    (
        "ZION", "vaspsol_pp", "solvation", "real", "[real] > 0",
        "1.0", "e", "VASPsol++ patch",
        "Symmetric electrolyte ion valency (e.g. 1.0 for 1:1 NaCl/KClO4, 2.0 for 2:2) in VASPsol++ (ISOL=2).",
        "Active with ISOL=2 and C_MOLAR > 0.",
        ["ISOL", "C_MOLAR", "R_ION", "LNLION"], "zion", "https://github.com/henniggroup/VASPsol",
    ),
]


# ---------------------------------------------------------------------------
# Authoritative VASP / VTST / MLFF / VASPsol File Formats
# ---------------------------------------------------------------------------
VASP_FILES: list[tuple] = [
    ("INCAR", "input", "vasp", "Central calculation control file containing `TAG = VALUE` pairs.", "Case-insensitive tag names; comments start with `#` or `!`; multiple statements per line separated by `;`. Booleans use `.TRUE.` / `.FALSE.` (or `T`/`F`). Never include duplicate conflicting tags (VASP reads the first occurrence!).", "ENCUT,PREC,ISMEAR,IBRION,ISIF,NSW"),
    ("POSCAR", "input", "vasp", "Crystal/slab/molecule lattice vectors, species, and atomic coordinates (VASP 5+ format includes species line before counts).", "Line 1: comment; Line 2: universal scaling factor; Lines 3-5: lattice vectors a1,a2,a3; Line 6: element symbols (MUST match POTCAR order!); Line 7: atom counts; Optional Line 8: `Selective dynamics`; Coordinate mode: `Direct` (fractional) or `Cartesian` (Å). Optional T/F flags per coordinate for Selective Dynamics.", "ISIF,IBRION"),
    ("CONTCAR", "output", "vasp", "Updated atomic coordinates and lattice vectors written after every ionic/MD step in POSCAR format.", "On restart or moving to the next workflow stage, ALWAYS `cp CONTCAR POSCAR`! Also contains velocities after coordinates for MD restarts.", "IBRION,ISIF,NSW"),
    ("KPOINTS", "input", "vasp", "Brillouin-zone k-point sampling mesh, explicit weighted k-points, or Line-mode band-structure path.", "Automatic mesh: Line 1 comment, Line 2 `0`, Line 3 `Gamma` (strongly recommended for hexagonal/FCC/all cells!) or `Monkhorst-Pack`, Line 4 `N1 N2 N3`, Line 5 `0 0 0`. For slabs ALWAYS use `N1 N2 1`! Ignored if absent when `KSPACING` is set in INCAR; conversely, if KPOINTS exists, `KSPACING` is IGNORED!", "KSPACING,KGAMMA,ISMEAR,KPAR"),
    ("POTCAR", "input", "vasp", "Concatenated PAW pseudopotential datasets for each chemical species in the EXACT order listed in POSCAR.", "Create by concatenating individual element POTCARs in POSCAR species order (`cat Fe_pv/POTCAR O/POTCAR > POTCAR`). Verify order with `grep TITEL POTCAR` and check max `ENMAX` with `grep ENMAX POTCAR`! Use `lookup_paw_potential()` to pick recommended potpaw.64 variants.", "ENCUT,GGA,LDAUL"),
    ("CHGCAR", "input_output", "vasp", "Total charge density (and spin magnetization density for ISPIN=2 / 4-component for noncollinear) on the fine FFT grid.", "Written when `LCHARG = .TRUE.`. Read for non-SCF DOS/bands (`ICHARG = 11`) or charge restart (`ICHARG = 1`). Cannot be used alone for Bader partitioning without `AECCAR0`+`AECCAR2`!", "LCHARG,ICHARG,LAECHG"),
    ("WAVECAR", "input_output", "vasp", "Binary plane-wave coefficients (Kohn-Sham orbitals) for rapid restarts.", "Written when `LWAVE = .TRUE.`, read when `ISTART = 1` or `2`. Essential pre-convergence bridge before `LSOL=.TRUE.`, `LHFCALC=.TRUE.`, or `LDIPOL=.TRUE.`. Not portable between collinear `vasp_std` and noncollinear `vasp_ncl`!", "LWAVE,ISTART,LHFCALC,LSOL"),
    ("OUTCAR", "output", "vasp", "Comprehensive human-readable log of input echo, SCF steps, forces, stress, magnetization, frequencies, timings, and final energies.", "For total energy use `energy(sigma->0)` (or `TOTEN` for zero-smearing); check `entropy T*S` (<1 meV/atom), `external pressure`, `total drift` on forces, and `f  =` vs `f/i=` for vibrational frequencies.", "NWRITE,LORBIT"),
    ("OSZICAR", "output", "vasp", "Compact step-by-step summary of electronic SCF convergence and ionic energy/temperature/magnetization.", "Columns in ionic line: step, `F=` (free energy), `E0=` (energy extrapolated to sigma->0), `d E =` change, `mag=` total magnetic moment. Always check `E0` for ground-state energies.", "NELM,EDIFF,EDIFFG"),
    ("vasprun.xml", "output", "vasp", "Structured XML output containing full geometry trajectory, energies, forces, stresses, eigenvalues, DOS, and Hessian.", "Primary machine-readable file for `ase.io.read('vasprun.xml', index=':')`, pymatgen, Phonopy, and exporting VASP frames to MACE extxyz datasets.", "LORBIT,NEDOS,IBRION"),
    ("XDATCAR", "output", "vasp", "Compact atomic position trajectory across all ionic relaxation or AIMD/MLFF steps.", "In long MLFF MD (`ML_MODE=run`), control write frequency with `ML_OUTBLOCK` so XDATCAR doesn't explode disk usage.", "IBRION,NSW,NBLOCK,ML_OUTBLOCK"),
    ("DOSCAR", "output", "vasp", "Total density of states, integrated DOS, and (with LORBIT>=10) site/orbital-projected PDOS.", "Always generate with a dense k-mesh (`ICHARG=11`, `LORBIT=11`, `NEDOS=2001+`, `ISMEAR=-5` for bulk or `0` for slabs).", "LORBIT,NEDOS,EMIN,EMAX,ISMEAR"),
    ("EIGENVAL", "output", "vasp", "Kohn-Sham eigenvalues and occupancies at every k-point and band.", "Used to plot band structures and read band edges; align VBM/CBM using uniform-mesh Fermi level from Stage 1.", "ICHARG,NBANDS,ISMEAR"),
    ("PROCAR", "output", "vasp", "Site- and lm-orbital-projected wavefunction character per k-point and band (written when LORBIT>=10).", "Used for 'fat band' (orbital-projected band structure) plots.", "LORBIT"),
    ("LOCPOT", "output", "vasp", "3D local potential on the fine FFT grid (CHGCAR format).", "ALWAYS generate with `LVHAR = .TRUE.` (electrostatic ionic+Hartree ONLY) rather than `LVTOT = .TRUE.` (which includes slow-converging V_xc) for work functions and FNV charged-defect alignment!", "LVHAR,LVTOT,IDIPOL,LDIPOL"),
    ("ELFCAR", "output", "vasp", "3D Electron Localization Function (values 0 to 1) visualizing covalent bonds and lone pairs.", "Generated with `LELF = .TRUE.`. Remember: set `NCORE = 1` (omit NCORE/NPAR) when `LELF = .TRUE.`!", "LELF,NCORE"),
    ("AECCAR0", "output", "vasp", "All-electron core charge density on fine FFT grid (written when LAECHG=.TRUE.).", "Sum with `AECCAR2` (`chgsum.pl AECCAR0 AECCAR2`) to create reference grid for Henkelman Bader analysis (`bader CHGCAR -ref CHGCAR_sum`).", "LAECHG,NGXF,NGYF,NGZF"),
    ("AECCAR2", "output", "vasp", "All-electron valence charge density on fine FFT grid (written when LAECHG=.TRUE.).", "Used with `AECCAR0` for Bader charge analysis.", "LAECHG,LCHARG"),
    ("IBZKPT", "output", "vasp", "Irreducible Brillouin-zone k-points and weights actually used by VASP.", "Essential for HSE06/hybrid band structures: copy `IBZKPT` into `KPOINTS` and append high-symmetry path k-points with weight `0`!", "LHFCALC,ISYM"),
    ("ML_AB", "input", "mlff", "Input ab-initio training database for VASP MLFF (continue training, refit, or select).", "ALWAYS copy `ML_ABN -> ML_AB` before running `ML_MODE = refit` or continuing training!", "ML_LMLFF,ML_MODE,ML_ISTART"),
    ("ML_ABN", "output", "mlff", "Updated ab-initio training database written by VASP MLFF during training (`ML_MODE = train`).", "Contains all DFT reference structures, energies, forces, stresses, and local reference configs. Copy to `ML_AB` for Stage 2 refit!", "ML_LMLFF,ML_MODE,ML_MCONF"),
    ("ML_FF", "input", "mlff", "Input compiled VASP MLFF force-field file read during `ML_MODE = run` (`ML_ISTART = 2`).", "Copy `ML_FFN -> ML_FF` from your refit stage before running pure MLFF production MD!", "ML_LMLFF,ML_MODE,ML_LFAST"),
    ("ML_FFN", "output", "mlff", "Newly fitted VASP MLFF force-field file written during `ML_MODE = train` or `refit`.", "Copy to `ML_FF` before Stage 3 (`ML_MODE = run`). Refitted with `ML_MODE=refit` (`ML_LFAST=.TRUE.`) runs 10-50x faster!", "ML_LMLFF,ML_MODE,ML_LFAST"),
    ("ML_LOGFILE", "output", "mlff", "Step-by-step VASP MLFF training & inference log (Bayesian error BEEF, threshold CTIFOR, DFT call flags, RMSE).", "Primary diagnostic file for checking whether MLFF training has converged (DFT call rate dropping, force RMSE < 0.05-0.1 eV/Å).", "ML_LMLFF,ML_CTIFOR,ML_MODE"),
    ("MODECAR", "input", "vtst", "Initial normalized 3N displacement direction vector for VTST Dimer (`ICHAIN=2`) or Lanczos (`ICHAIN=3`).", "Generate from CI-NEB via `neb2dim.pl` or from an imaginary vibrational mode. On restart, copy `NEWMODECAR -> MODECAR`!", "ICHAIN,DDR,DROTMAX"),
    ("CENTCAR", "output", "vtst", "Updated center geometry of the VTST Dimer (`ICHAIN=2`) in POSCAR format.", "CRITICAL on Dimer restart: copy `CENTCAR -> POSCAR` (NOT CONTCAR!) AND `NEWMODECAR -> MODECAR`!", "ICHAIN,DDR"),
    ("NEWMODECAR", "output", "vtst", "Updated lowest-curvature tangent vector written by VTST Dimer (`ICHAIN=2`).", "Copy `NEWMODECAR -> MODECAR` on Dimer restart.", "ICHAIN,DROTMAX"),
    ("DIMCAR", "output", "vtst", "VTST Dimer convergence log showing step, force, torque, energy, curvature, and rotation angle.", "Convergence verified when curvature is negative, force < |EDIFFG|, and torque < DFNMIN.", "ICHAIN,DFNMIN,DFNMAX"),
    ("DISPLACECAR", "input", "vtst", "Per-atom displacement magnitudes for VTST Dynamical Matrix (`ICHAIN=1`, generated by `dymseldsp.pl`).", "Pair with `ICHAIN=1`, `IBRION=3`, `POTIM=0`, `EDIFF=1E-8`, `EDIFFG=-1E-8`, `NSW=DOF+1`.", "ICHAIN,IBRION,POTIM,NSW"),
    ("LANCAR", "output", "vtst", "Output log for VTST Lanczos (`ICHAIN=3`) containing Krylov matrix size, lowest eigenvalue, and eigenvector convergence.", "Generated when `ICHAIN=3`.", "ICHAIN,SNL,SDR,SLTOL"),
    ("RHOB", "output", "vaspsol", "Solvent bound charge density written by VASPsol when `LRHOB = .TRUE.` (CHGCAR format).", "WARNING: Written every single SCF step when enabled — only activate in a separate static post-step!", "LSOL,LRHOB"),
]


# ---------------------------------------------------------------------------
# Updated MACE Foundation Models, Calculators & VASP-to-MACE Registry
# ---------------------------------------------------------------------------
MACE_MODELS: list[tuple] = [
    (
        "mace-mpa-0", "foundation_model", "MACE Equivariant MPNN (MPtrj + sAlexandria, L=1/2, r_max=6.0 Å)",
        "89 elements (H-Pu, Materials Project + Alexandria PBE/PBE+U)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "MACE-MPA-0 (`medium-mpa-0`): Successor to MACE-MP-0 trained on MPtrj + subsampled Alexandria (sAlex, ~1.6M structures at Materials Project PBE/PBE+U level). Significantly improved forces, phonons, surfaces, and defect/vacancy accuracy over original MACE-MP-0. Top recommended default for materials & catalysis pre-relaxation and multi-head fine-tuning.",
        """from mace.calculators import mace_mp
from ase.optimize import BFGS
from ase.filters import FrechetCellFilter

calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float64", dispersion=False)
atoms.calc = calc
# For bulk crystals (NEVER use FrechetCellFilter on slabs!):
opt = BFGS(FrechetCellFilter(atoms))
opt.run(fmax=0.01)""",
    ),
    (
        "mace-omat-0", "foundation_model", "MACE Equivariant MPNN (OMat24 dataset, PBE/PBE+U, r_max=6.0 Å)",
        "89 elements (H-Pu, Meta OMat24 PBE/PBE+U)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "MACE-OMAT-0 (`medium-omat-0` / `small-omat-0`): Foundation model trained on Meta's Open Materials 2024 (OMat24) dataset (~100M+ inorganic DFT frames with diverse non-equilibrium rattled/AIMD structures, VASP PBE/PBE+U with potpaw.54). Outstanding force accuracy on strained, defective, high-temperature, and reactive inorganic structures. Note: OMat24 uses slightly different PBE POTCAR/energy reference conventions than MPtrj — check E0s alignment when comparing absolute energies.",
        """from mace.calculators import mace_mp

calc = mace_mp(model="medium-omat-0", device="cuda", default_dtype="float64", dispersion=False)
atoms.calc = calc
energy = atoms.get_potential_energy()
forces = atoms.get_forces()""",
    ),
    (
        "mace-mp-0b3", "foundation_model", "MACE Equivariant MPNN (MPtrj + improved high-pressure/short-range stability)",
        "89 elements (H-Pu, MPtrj PBE/PBE+U)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "MACE-MP-0b3 (`medium-0b3`): Updated MACE-MP-0b release with improved short-range pair repulsion (prevents atomic fusion in high-T MD/rough NEB) and improved phonon/high-pressure stability while staying strictly on MPtrj PBE/PBE+U reference energies.",
        """from mace.calculators import mace_mp

calc = mace_mp(model="medium-0b3", device="cuda", default_dtype="float64", dispersion=True)
atoms.calc = calc""",
    ),
    (
        "mace-mp-0b2", "foundation_model", "MACE Equivariant MPNN (MPtrj + improved pair repulsion)",
        "89 elements (H-Pu, MPtrj PBE/PBE+U)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "MACE-MP-0b2 (`medium-0b2` / `large-0b2`): Improved MACE-MP-0 variant with better short-range stability and phonon accuracy compared to original 2023 MACE-MP-0.",
        """from mace.calculators import mace_mp
calc = mace_mp(model="medium-0b2", device="cuda", default_dtype="float64")""",
    ),
    (
        "mace-mp-0", "foundation_model", "MACE Equivariant MPNN (original 2023 MPtrj foundation model)",
        "89 elements (H-Pu, MPtrj PBE/PBE+U)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "Original MACE-MP-0 foundation model family (`small`, `medium`, `large`) trained on Materials Project trajectories (MPtrj, ~1.58M PBE/PBE+U configurations). For new projects, prefer `medium-mpa-0`, `medium-omat-0`, or `medium-0b3`.",
        """from mace.calculators import mace_mp
calc = mace_mp(model="medium", device="cuda", default_dtype="float64", dispersion=True)""",
    ),
    (
        "small", "foundation_model", "MACE-MP-0 Small (L=0 invariant messages, fastest)",
        "89 elements (H-Pu)", "float32 (MD) / float64 (relax)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "Fastest MACE-MP-0 model (L=0 scalar messages). Ideal for rapid initial screening or long exploratory MD; use `medium-mpa-0` or `medium-omat-0` for production relaxations.",
        """from mace.calculators import mace_mp
calc = mace_mp(model="small", device="cuda", default_dtype="float32")""",
    ),
    (
        "medium", "foundation_model", "MACE-MP-0 Medium (L=1 equivariant messages, balanced)",
        "89 elements (H-Pu)", "float64 (relax) / float32 (MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "Balanced default MACE-MP-0 model (L=1). For higher accuracy in the same speed tier, pass `model='medium-mpa-0'` or `model='medium-omat-0'`.",
        """from mace.calculators import mace_mp
calc = mace_mp(model="medium", device="cuda", default_dtype="float64")""",
    ),
    (
        "large", "foundation_model", "MACE-MP-0 Large (L=2 equivariant messages, highest capacity)",
        "89 elements (H-Pu)", "float64", "6.0 Å",
        "https://github.com/ACEsuit/mace-foundations",
        "Highest-capacity original MACE-MP-0 model (L=2). Slower than medium; note that `medium-mpa-0` and `medium-omat-0` often outperform original `large` thanks to much larger training datasets.",
        """from mace.calculators import mace_mp
calc = mace_mp(model="large", device="cuda", default_dtype="float64")""",
    ),
    (
        "mace-off24", "foundation_model", "MACE-OFF24 Equivariant MPNN (wB97M-D3(BJ)/def2-TZVPPD organic/biomolecular)",
        "10 organic elements (H, C, N, O, F, P, S, Cl, Br, I)", "float64 (relax) / float32 (MD)", "5.0 Å",
        "https://github.com/ACEsuit/mace-off",
        "MACE-OFF24 (`medium` — updated organic force field): Trained on high-level hybrid meta-GGA wB97M-D3(BJ) DFT for neutral organic molecules, molecular crystals, liquid water, and biomolecules. Do NOT use for metals/inorganics (only 10 organic elements) and do NOT add extra `dispersion=True` (D3-BJ is already built into the wB97M-D3 training labels!).",
        """from mace.calculators import mace_off
calc = mace_off(model="medium", device="cuda", default_dtype="float64")
atoms.calc = calc""",
    ),
    (
        "mace-off23", "foundation_model", "MACE-OFF23 Equivariant MPNN (wB97M-D3(BJ)/def2-TZVPPD)",
        "10 organic elements (H, C, N, O, F, P, S, Cl, Br, I)", "float64 (relax) / float32 (MD)", "5.0 Å",
        "https://github.com/ACEsuit/mace-off",
        "MACE-OFF23 (`small`, `medium`, `large`): Transferable organic force field for closed-shell neutral organic molecules, condensed phases, and peptides. Dispersion is built-in (do not double-count D3).",
        """from mace.calculators import mace_off
calc = mace_off(model="medium", device="cuda", default_dtype="float64")""",
    ),
    (
        "mace_mp", "calculator", "Factory function: mace.calculators.mace_mp(...)",
        "89 elements (H-Pu)", "float64 (for relax) / float32 (for MD)", "6.0 Å",
        "https://github.com/ACEsuit/mace",
        "Convenience constructor downloading/loading MACE-MP / MACE-MPA / MACE-OMAT foundation models. Key args: `model` ('medium-mpa-0', 'medium-omat-0', 'medium-0b3', 'small', 'medium', 'large', or local path), `device` ('cuda'/'cpu'), `default_dtype` ('float64'/'float32'), `dispersion` (bool — adds torch-dftd3 D3-BJ!), `damping` ('bj'/'zero'), `dispersion_xc` ('pbe'), `enable_cueq` (bool — cuEquivariance GPU speedup).",
        """from mace.calculators import mace_mp

calc = mace_mp(
    model="medium-mpa-0",
    device="cuda",
    default_dtype="float64",
    dispersion=True,         # Adds D3-BJ via torch-dftd3 (matches VASP IVDW=12!)
    dispersion_xc="pbe",
    damping="bj",
    enable_cueq=False,       # Set True if cuequivariance-torch is installed on GPU
)""",
    ),
    (
        "MACECalculator", "calculator", "Core ASE Calculator: mace.calculators.MACECalculator",
        "Any elements in custom/fine-tuned model", "float64 (relax) / float32 (MD)", "Defined by checkpoint",
        "https://github.com/ACEsuit/mace",
        "Core ASE calculator for loading local custom-trained or VASP-fine-tuned `.model` checkpoints (or committees as a list of model paths for active-learning uncertainty!). Key args: `model_paths`, `device`, `default_dtype`, `head` (selects head name in multi-head fine-tuned models!), `enable_cueq` (bool).",
        """from mace.calculators import MACECalculator

# Single fine-tuned VASP model (with multi-head support):
calc = MACECalculator(
    model_paths="MACE_vasp_finetuned_stagetwo.model",
    device="cuda",
    default_dtype="float64",
    head="default",          # Name of your VASP DFT head in multi-head model
)
# Committee uncertainty (active learning): pass list of 3-4 checkpoints to model_paths!""",
    ),
    (
        "mace_run_train", "cli_tool", "MACE Training & Fine-Tuning CLI",
        "Custom dataset elements (extxyz)", "float64 / float32", "Typically 5.0-6.0 Å",
        "https://mace-docs.readthedocs.io/",
        "Official CLI for training MACE from scratch or fine-tuning a foundation model on VASP-labeled extxyz trajectories. Always use `REF_energy`, `REF_forces`, `REF_stress` keys (never raw `energy`/`forces`) and enable `--swa` (stage-two higher energy weighting) for accurate energies.",
        """mace_run_train \\
    --name="MACE_vasp_custom" \\
    --train_file="train.xyz" \\
    --valid_file="valid.xyz" \\
    --energy_key="REF_energy" \\
    --forces_key="REF_forces" \\
    --stress_key="REF_stress" \\
    --E0s="average" \\
    --model="MACE" \\
    --hidden_irreps="128x0e + 128x1o" \\
    --r_max=6.0 \\
    --batch_size=8 \\
    --max_num_epochs=200 \\
    --swa --start_swa=120 \\
    --ema --ema_decay=0.99 \\
    --default_dtype="float64" \\
    --device=cuda""",
    ),
    (
        "mace_finetune_multihead", "cli_tool", "Multi-Head Replay Fine-Tuning (VASP -> MACE Foundation)",
        "Foundation 89 elements + custom VASP DFT head", "float64 / float32", "6.0 Å (inherited from foundation)",
        "https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html",
        "Recommended way to fine-tune MACE-MPA-0 / MACE-MP-0b3 / MACE-OMAT-0 onto your exact VASP functional (e.g., RPBE-D3, r2SCAN, VASPsol, specific POTCARs) with only 50-500 VASP frames while preventing catastrophic forgetting via replay of the pretraining head.",
        """mace_run_train \\
    --name="MACE_vasp_rpbe_d3" \\
    --foundation_model="medium-mpa-0" \\
    --multiheads_finetuning=True \\
    --train_file="vasp_train.xyz" \\
    --valid_file="vasp_valid.xyz" \\
    --energy_key="REF_energy" \\
    --forces_key="REF_forces" \\
    --stress_key="REF_stress" \\
    --E0s="average" \\
    --lr=0.001 \\
    --forces_weight=100.0 \\
    --energy_weight=1.0 \\
    --stress_weight=10.0 \\
    --batch_size=4 \\
    --max_num_epochs=100 \\
    --ema --ema_decay=0.99 \\
    --default_dtype="float64" \\
    --device=cuda""",
    ),
    (
        "torch-dftd3", "extension", "PyTorch D3 Dispersion Add-On for MACE (`dispersion=True`)",
        "All elements supported by Grimme D3", "Matches MACE dtype", "95 Bohr (D3 cutoff)",
        "https://github.com/pfnet-research/torch-dftd3",
        "Adds differentiable Grimme DFT-D3 (BJ or zero damping) dispersion energy/forces/stresses on top of MACE-MP/MPA models via `mace_mp(..., dispersion=True, damping='bj', dispersion_xc='pbe')`. Matches VASP `IVDW=12` (PBE+D3-BJ)! Do NOT enable on MACE-OFF23/24 (already includes D3).",
        """# Install: pip install torch-dftd3
from mace.calculators import mace_mp
calc = mace_mp(model="medium-mpa-0", dispersion=True, dispersion_xc="pbe", damping="bj", default_dtype="float64")""",
    ),
    (
        "cuequivariance", "extension", "NVIDIA cuEquivariance Accelerated Tensor-Product Kernels for MACE",
        "All elements", "float32 / float64 (GPU)", "Inherited from model",
        "https://github.com/NVIDIA/cuEquivariance",
        "Drop-in CUDA kernel acceleration (`enable_cueq=True` in `mace_mp` / `MACECalculator` or `--enable_cueq=True` in `mace_run_train`) delivering 2-5x faster MACE inference and training on NVIDIA Ampere/Hopper/Blackwell GPUs with identical physics.",
        """# Install: pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12
from mace.calculators import mace_mp
calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float64", enable_cueq=True)""",
    ),
]


def seed_database(db_path: Path = DB_PATH) -> dict[str, int]:
    """Create schema and seed all curated VASP, VTST, VASPsol, MACE, and workflow data."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)

    # 1. Seed metadata
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {
        "server_name": "MCP_docs_VASP_MACE",
        "vasp_reference_version": "6.5.0",
        "vasp_min_baseline": "6.4.0",
        "ase_reference_version": "3.30.0",
        "mace_reference_version": "0.3.10+",
        "extensions_supported": "VASP 6.4-6.5, VASP MLFF, Henkelman VTST (all tools), VASPsol, VASPsol++",
        "last_seeded": now_iso,
    }
    for k, v in meta.items():
        cur.execute("INSERT OR REPLACE INTO db_metadata (key, value) VALUES (?, ?)", (k, v))

    # 2. Seed curated VASP / VTST / VASPsol / VASPsol++ / MLFF tags
    for row in CURATED_VASP_TAGS:
        (
            tag, source, category, data_type, allowed_values, default_val, units,
            min_ver, summary, warnings, related, ase_param, wiki_url,
        ) = row
        cur.execute(
            """
            INSERT INTO vasp_tags (
                tag, source, category, data_type, allowed_values, default_val, units,
                min_vasp_version, summary, full_wiki_text, warnings_gotchas, related_tags,
                ase_param, is_curated, wiki_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(tag) DO UPDATE SET
                source = excluded.source,
                category = excluded.category,
                data_type = excluded.data_type,
                allowed_values = excluded.allowed_values,
                default_val = excluded.default_val,
                units = excluded.units,
                min_vasp_version = excluded.min_vasp_version,
                summary = excluded.summary,
                warnings_gotchas = excluded.warnings_gotchas,
                related_tags = excluded.related_tags,
                ase_param = excluded.ase_param,
                is_curated = 1,
                wiki_url = excluded.wiki_url
            """,
            (
                tag.upper(), source, category, data_type, allowed_values, default_val, units,
                min_ver, summary, "", warnings, json.dumps(related), ase_param, wiki_url,
            ),
        )

    # 3. Seed VASP / VTST / MLFF / VASPsol files
    for fname, role, eco, summary, fmt, rel_tags in VASP_FILES:
        cur.execute(
            """
            INSERT OR REPLACE INTO vasp_files (filename, file_role, ecosystem, summary, format_notes, related_tags)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (fname, role, eco, summary, fmt, rel_tags),
        )

    # 4. Seed workflow blueprints & stages (idempotent rebuild)
    cur.execute("DELETE FROM workflow_stages")
    cur.execute("DELETE FROM workflow_blueprints")
    stage_count = 0
    for wf in WORKFLOW_BLUEPRINTS:
        cur.execute(
            """
            INSERT INTO workflow_blueprints (workflow_id, domain, title, summary, prerequisites)
            VALUES (?, ?, ?, ?, ?)
            """,
            (wf["workflow_id"], wf["domain"], wf["title"], wf["summary"], wf["prerequisites"]),
        )
        for st in wf["stages"]:
            cur.execute(
                """
                INSERT INTO workflow_stages (
                    workflow_id, stage_order, stage_name, vasp_binary, carry_over_files,
                    kpoints_guidance, required_tags, recommended_tags, forbidden_tags,
                    exit_criteria, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wf["workflow_id"],
                    st["stage_order"],
                    st["stage_name"],
                    st["vasp_binary"],
                    st["carry_over_files"],
                    st["kpoints_guidance"],
                    json.dumps(st["required_tags"]),
                    json.dumps(st["recommended_tags"]),
                    json.dumps(st["forbidden_tags"]),
                    st["exit_criteria"],
                    st["notes"],
                ),
            )
            stage_count += 1

    # 5. Seed updated MACE models
    for m in MACE_MODELS:
        cur.execute(
            """
            INSERT OR REPLACE INTO mace_models (
                model_name, model_type, architecture, elements, default_dtype,
                recommended_cutoff, url, description, usage_snippet
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            m,
        )

    # 6. Seed curated FTS5 guides (preserve any previously synced VASP Wiki How-To rows)
    cur.execute("DELETE FROM docs_fts WHERE section != 'VASP Wiki How-To'")
    for pkg, title, sec, content in CURATED_DOCS_FTS:
        cur.execute(
            "INSERT INTO docs_fts (package, title, section, content) VALUES (?, ?, ?, ?)",
            (pkg, title, sec, content.strip()),
        )

    # Also index workflow summaries & VTST/VASPsol tags into docs_fts for seamless search_docs discovery
    for wf in WORKFLOW_BLUEPRINTS:
        stage_names = "; ".join(f"Stage {s['stage_order']}: {s['stage_name']}" for s in wf["stages"])
        req_summary = ", ".join(
            sorted({k for s in wf["stages"] for k in s["required_tags"].keys()})
        )
        wf_text = (
            f"{wf['summary']}\nPrerequisites: {wf['prerequisites']}\n"
            f"Stages: {stage_names}\nKey tags: {req_summary}\n"
            f"Call get_workflow_blueprint('{wf['workflow_id']}') for full stage-by-stage INCAR tags."
        )
        pkg = "mace" if "mace" in wf["workflow_id"] else ("vtst" if "vtst" in wf["workflow_id"] else ("vaspsol" if "vaspsol" in wf["workflow_id"] else "vasp"))
        cur.execute(
            "INSERT INTO docs_fts (package, title, section, content) VALUES (?, ?, ?, ?)",
            (pkg, wf["title"], f"Workflow Blueprint ({wf['workflow_id']})", wf_text),
        )

    conn.commit()
    stats = {
        "curated_tags": len(CURATED_VASP_TAGS),
        "vasp_files": len(VASP_FILES),
        "workflows": len(WORKFLOW_BLUEPRINTS),
        "workflow_stages": stage_count,
        "mace_models": len(MACE_MODELS),
        "curated_fts_chunks": len(CURATED_DOCS_FTS) + len(WORKFLOW_BLUEPRINTS),
    }
    conn.close()
    return stats


if __name__ == "__main__":
    result = seed_database()
    print(f"Seeded {DB_PATH.name} successfully: {result}")
    print("Next step: run `uv run python sync_vasp_wiki.py` to ingest all 600+ official VASP Wiki tags & PAW tables.")
