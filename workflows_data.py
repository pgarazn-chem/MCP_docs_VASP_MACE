"""Structured multi-stage VASP & MACE workflow blueprints and curated FTS5 guides.

Covers all five requested computational domains:
  1. Catalysis, surfaces & adsorption (slab relax, gas-phase ref, freq/ZPE, VTST CI-NEB, VTST Dimer)
  2. Electrochemistry & solvated interfaces (VASPsol, VASPsol++ electrolyte, grand-canonical NELECT)
  3. Bulk crystals, magnetism & electronic structure (Pulay-free cell relax, DOS/PDOS, bands,
     DFT+U, SOC, HSE06 hybrid, r2SCAN meta-GGA)
  4. AIMD, VASP MLFF & MACE active learning (MACE->VASP pre-relax, AIMD NVT/NpT, VASP MLFF
     on-the-fly train/refit/run, VASP->MACE extxyz & multi-head fine-tuning)
  5. Defects, phonons & spectroscopy (charged defects, DFPT/FD phonons, Bader/ELF, work function)
"""

from __future__ import annotations

# Each workflow dict has:
#   workflow_id, domain, title, summary, prerequisites, stages: list[dict]
# Each stage dict has:
#   stage_order, stage_name, vasp_binary, carry_over_files, kpoints_guidance,
#   required_tags (dict), recommended_tags (dict), forbidden_tags (dict tag->reason),
#   exit_criteria, notes

WORKFLOW_BLUEPRINTS: list[dict] = [
    # =========================================================================
    # DOMAIN 1: CATALYSIS, SURFACES & ADSORPTION
    # =========================================================================
    {
        "workflow_id": "slab_relaxation_adsorption",
        "domain": "catalysis_surfaces",
        "title": "Surface Slab & Adsorbate Relaxation (with Dipole Correction)",
        "summary": "Multi-stage workflow for relaxing clean catalytic slabs and slab+adsorbate systems with selective dynamics, dispersion (D3-BJ), and asymmetric slab dipole correction.",
        "prerequisites": "Use >=15 Å vacuum along z, fix bottom 2-3 atomic layers via Selective Dynamics (F F F), and use identical ENCUT, PREC, XC, IVDW, and k-point density across clean slab, gas-phase adsorbate, and slab+adsorbate for accurate adsorption energies.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Optional MACE Pre-Relaxation (Fast Geometry Screening)",
                "vasp_binary": "python (MACE + ASE)",
                "carry_over_files": "Export relaxed POSCAR (preserve Selective Dynamics constraints via ase.constraints.FixAtoms).",
                "kpoints_guidance": "N/A (real-space MLIP)",
                "required_tags": {
                    "model": "mace-mpa-0 or mace-mp-0b3",
                    "default_dtype": "float64",
                    "dispersion": "True (D3-BJ if matching VASP IVDW=12)",
                    "fmax": "0.03 eV/A",
                },
                "recommended_tags": {"optimizer": "BFGS or FIRE"},
                "forbidden_tags": {"ExpCellFilter": "Never relax the vacuum z-axis of a slab!"},
                "exit_criteria": "Max force < 0.03 eV/Å on free atoms; inspect adsorbate binding mode before VASP.",
                "notes": "Saves 60-85% of VASP ionic steps on large catalytic slabs and adsorbate screening.",
            },
            {
                "stage_order": 2,
                "stage_name": "Coarse VASP Ionic Pre-Relaxation",
                "vasp_binary": "vasp_std (or vasp_gam for large Gamma-only supercells)",
                "carry_over_files": "Start from POSCAR (from MACE or initial build); save WAVECAR/CHGCAR if continuing directly.",
                "kpoints_guidance": "Monkhorst-Pack or Gamma-centered MxNx1 (ALWAYS 1 k-point along vacuum direction z).",
                "required_tags": {
                    "ISIF": "2 (ions only; NEVER 3 on a slab)",
                    "IBRION": "2 (CG; or 1 RMM-DIIS once near minimum)",
                    "NSW": "100-200",
                    "ENCUT": "450-500 (consistent across all adsorption references)",
                    "PREC": "Normal or Accurate",
                    "EDIFF": "1E-5",
                    "EDIFFG": "-0.05",
                    "ISMEAR": "1 (metals, SIGMA=0.1-0.2) or 0 (semiconductors/oxides, SIGMA=0.05)",
                    "SIGMA": "0.1 (metals) or 0.05 (insulators/molecules)",
                },
                "recommended_tags": {
                    "IVDW": "12 (DFT-D3 with Becke-Johnson damping for adsorption)",
                    "ALGO": "Fast (switch to Normal if SCF oscillates)",
                    "LREAL": "Auto (for large slabs > 30 atoms; switch to .FALSE. for final energy)",
                    "ISYM": "0 (safe when adsorbates break symmetry or dipole correction is on)",
                    "NCORE": "4 or 8 (match cores per node)",
                    "LWAVE": ".TRUE. (speeds up Stage 3)",
                    "LCHARG": ".TRUE.",
                },
                "forbidden_tags": {
                    "ISIF=3": "Collapses or stretches vacuum layer in slabs!",
                    "ISMEAR=-5": "Tetrahedron method is invalid for metallic forces/relaxation and fails on MxNx1 2D k-meshes!",
                },
                "exit_criteria": "Forces < 0.05 eV/Å, smooth electronic convergence in every ionic step.",
                "notes": "For magnetic metals (Fe, Co, Ni) or open-shell adsorbates (O2, OH, NO), set ISPIN=2 and explicit MAGMOM.",
            },
            {
                "stage_order": 3,
                "stage_name": "Fine VASP Relaxation + Asymmetric Dipole Correction",
                "vasp_binary": "vasp_std",
                "carry_over_files": "cp CONTCAR POSCAR; optionally keep WAVECAR (ISTART=1) and CHGCAR (ICHARG=1).",
                "kpoints_guidance": "Production Gamma-centered MxNx1 mesh (ensure k*a >= 30-40 Å for metals).",
                "required_tags": {
                    "ISIF": "2",
                    "IBRION": "1 (quasi-Newton RMM-DIIS, fast near minimum) or 2",
                    "POTIM": "0.2-0.5",
                    "NSW": "150",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE. (exact reciprocal-space projection for high accuracy)",
                    "EDIFF": "1E-6",
                    "EDIFFG": "-0.02 (or -0.01 for subsequent freq/NEB)",
                    "IDIPOL": "3 (for z-normal slab)",
                    "LDIPOL": ".TRUE. (essential for asymmetric adsorption)",
                },
                "recommended_tags": {
                    "DIPOL": "Center of mass of slab in fractional coords (e.g. 0.5 0.5 0.5)",
                    "LASPH": ".TRUE. (essential for oxides, d/f elements, meta-GGA, DFT+U)",
                    "ADDGRID": ".TRUE. (reduces egg-box noise on forces; test if needed)",
                    "ALGO": "Normal",
                    "LWAVE": ".TRUE. (if proceeding to VASPsol or static analysis)",
                    "LCHARG": ".TRUE.",
                },
                "forbidden_tags": {
                    "ISMEAR=-5": "Do not use during ionic relaxation or with 1 k-point along z.",
                    "LREAL=Auto": "Introduces ~meV/atom projection noise that hurts adsorption energy consistency.",
                },
                "exit_criteria": "All free-atom forces < |EDIFFG| (<= 0.02 eV/Å), electronic entropy T*S < 1 meV/atom.",
                "notes": "If LDIPOL=.TRUE. causes SCF oscillation on the first run, converge first with LDIPOL=.FALSE. and restart from WAVECAR/CHGCAR with LDIPOL=.TRUE..",
            },
        ],
    },
    {
        "workflow_id": "gas_phase_molecule",
        "domain": "catalysis_surfaces",
        "title": "Gas-Phase Reference Molecule (Adsorption Energy / Thermochemistry)",
        "summary": "Accurate isolated molecule calculation in a large asymmetric box with Gamma-only sampling and exact matching settings to slab calculations.",
        "prerequisites": "Place molecule in an orthorhombic box with slightly broken symmetry (e.g. 15 x 16 x 17 Å) so degenerate orbitals can split cleanly. Must use the EXACT SAME ENCUT, PREC, POTCAR, XC/GGA/METAGGA, IVDW, LASPH, and LREAL=.FALSE. as the slab!",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Gas-Phase Ionic Relaxation",
                "vasp_binary": "vasp_gam (Gamma-only binary is ~2x faster and uses half the memory)",
                "carry_over_files": "Initial molecule POSCAR in >=15 Å asymmetric box.",
                "kpoints_guidance": "Gamma-only: 1x1x1 (KPOINTS: Gamma / 1 1 1 / 0 0 0).",
                "required_tags": {
                    "ISMEAR": "0 (Gaussian smearing — MANDATORY for molecules)",
                    "SIGMA": "0.01 (small width so electronic entropy T*S -> 0)",
                    "ISIF": "2",
                    "IBRION": "2 (or 1)",
                    "NSW": "100",
                    "ISYM": "0 (prevents unphysical symmetry constraints on radicals/open-shell states)",
                    "LREAL": ".FALSE.",
                    "PREC": "Accurate",
                    "EDIFF": "1E-6",
                    "EDIFFG": "-0.01",
                },
                "recommended_tags": {
                    "ISPIN": "2 (mandatory for O2, NO, OH, H, CH3, radicals; safe to check for all molecules)",
                    "NUPDOWN": "Set if known spin multiplicity (e.g. NUPDOWN=2 for triplet O2, 1 for doublet OH)",
                    "IDIPOL": "4 (3D dipole correction for polar molecules like H2O, CO, NH3)",
                    "LDIPOL": ".TRUE. (for polar molecules)",
                    "IVDW": "Match slab exactly (e.g. 12)",
                },
                "forbidden_tags": {
                    "ISMEAR=1": "Methfessel-Paxton gives unphysical occupancies and wrong entropy for molecules!",
                    "ISMEAR=-5": "Tetrahedron method fails with 1x1x1 Gamma-only k-point!",
                    "ISIF=3": "Never relax box size of a gas-phase molecule!",
                },
                "exit_criteria": "Forces < 0.01 eV/Å, entropy T*S = 0.000 eV, verify spin magnetic moment matches ground state.",
                "notes": "Read 'energy(sigma->0)' from OUTCAR; with SIGMA=0.01 it matches TOTEN.",
            }
        ],
    },
    {
        "workflow_id": "vibrational_zpe_frequencies",
        "domain": "catalysis_surfaces",
        "title": "Vibrational Frequencies, ZPE & Transition-State Verification (IBRION=5)",
        "summary": "Finite-difference Hessian calculation for adsorbed species, gas-phase molecules, and verifying exactly one imaginary frequency at a VTST transition state.",
        "prerequisites": "Start from a tightly relaxed geometry (EDIFFG <= -0.01 eV/Å). For adsorbed species, freeze all slab atoms (F F F) and leave ONLY the adsorbate (and optionally active site atoms) free (T T T) via Selective Dynamics!",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Tight Geometry Tightening (if EDIFFG was > 0.01)",
                "vasp_binary": "vasp_std (or vasp_gam for molecules)",
                "carry_over_files": "CONTCAR -> POSCAR from previous relaxation.",
                "kpoints_guidance": "Same k-mesh as production relaxation.",
                "required_tags": {"EDIFF": "1E-7", "EDIFFG": "-0.01", "LREAL": ".FALSE.", "PREC": "Accurate", "ADDGRID": ".TRUE."},
                "recommended_tags": {"IBRION": "1", "POTIM": "0.2", "ISYM": "0"},
                "forbidden_tags": {"LREAL=Auto": "Egg-box noise creates spurious imaginary frequencies!"},
                "exit_criteria": "Max force <= 0.01 eV/Å.",
                "notes": "Skip if already relaxed to <= 0.01 eV/Å with EDIFF=1E-7 and LREAL=.FALSE..",
            },
            {
                "stage_order": 2,
                "stage_name": "Finite-Difference Hessian Calculation (IBRION=5)",
                "vasp_binary": "vasp_std (or vasp_gam for molecules)",
                "carry_over_files": "Tightly converged CONTCAR -> POSCAR (with Selective Dynamics locking slab atoms).",
                "kpoints_guidance": "Same k-mesh as geometry relaxation.",
                "required_tags": {
                    "IBRION": "5 (finite differences honoring Selective Dynamics; use 6 only for symmetry-reduced bulk without selective dynamics)",
                    "NFREE": "2 (central differences +/- POTIM; much more accurate than NFREE=1)",
                    "POTIM": "0.015 (Å displacement; 0.01-0.02 Å balances anharmonicity vs numerical noise)",
                    "NSW": "1 (any nonzero value; VASP computes 6*N_free displacements automatically)",
                    "EDIFF": "1E-7 (or 1E-8; loose EDIFF causes noisy Hessian and fake imaginary modes)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "ISYM": "0 (recommended for adsorbates and transition states)",
                },
                "recommended_tags": {
                    "ADDGRID": ".TRUE.",
                    "LASPH": ".TRUE.",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {
                    "LREAL=Auto": "Causes severe frequency errors and spurious imaginary modes!",
                    "IBRION=6": "Does NOT respect Selective Dynamics properly on slabs in many setups; use IBRION=5 for adsorbates.",
                    "NSW=0": "Disables ionic displacements; no frequencies will be computed!",
                },
                "exit_criteria": "Inspect OUTCAR 'f  =' vs 'f/i=': 0 imaginary modes for minima (ignoring small <50 cm^-1 frustrated translations/rotations), exactly 1 significant imaginary mode (typically >100i cm^-1) along reaction coordinate for a transition state.",
                "notes": "For VTST Dynamical Matrix (ICHAIN=1) with DISPLACECAR, set IBRION=3, POTIM=0, EDIFF=1E-8, EDIFFG=-1E-8, NSW=DOF+1 instead.",
            },
        ],
    },
    {
        "workflow_id": "vtst_cineb",
        "domain": "catalysis_surfaces",
        "title": "VTST Climbing-Image Nudged Elastic Band (CI-NEB)",
        "summary": "Two-stage VTST CI-NEB workflow (initial band relaxation -> climbing-image saddle-point convergence) using Henkelman force-based optimizers.",
        "prerequisites": "Requires VASP compiled with Henkelman VTST tools! Relax initial (00/POSCAR) and final (N+1/POSCAR) endpoints to <= 0.01 eV/Å using IDENTICAL INCAR/KPOINTS/POTCAR/cell. Generate intermediate images 01..NN via nebmake.pl or ASE IDPP interpolation (avoid linear atom clashes!). Copy endpoint OUTCARs into 00/ and N+1/.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Initial Elastic Band Pre-Convergence (LCLIMB=.FALSE., Quick-Min or FIRE)",
                "vasp_binary": "vasp_std (compiled with VTST; run on MPI ranks divisible by IMAGES!)",
                "carry_over_files": "Directories 00/, 01/, ..., (IMAGES+1)/ containing POSCARs; 00/OUTCAR and (IMAGES+1)/OUTCAR.",
                "kpoints_guidance": "Same k-mesh as endpoints (or slightly coarser in Stage 1 only if matching endpoints).",
                "required_tags": {
                    "ICHAIN": "0 (NEB)",
                    "IMAGES": "4-8 (number of intermediate images; total MPI cores MUST be a multiple of IMAGES)",
                    "SPRING": "-5.0 (negative value enables nudging)",
                    "LCLIMB": ".FALSE. (turn on in Stage 2 after band settles near MEP)",
                    "IBRION": "3 (MANDATORY when using VTST IOPT > 0)",
                    "POTIM": "0 (MANDATORY when using VTST IOPT > 0)",
                    "IOPT": "3 (Quick-Min) or 7 (FIRE — very robust for rough initial bands)",
                    "NSW": "100-150",
                    "EDIFF": "1E-5",
                    "EDIFFG": "-0.10 (or -0.05; MUST BE NEGATIVE!)",
                    "ISYM": "0",
                },
                "recommended_tags": {
                    "MAXMOVE": "0.1-0.2 (prevents atomic blow-up in rough paths)",
                    "TIMESTEP": "0.1 (for IOPT=3 or 7)",
                    "LREAL": ".FALSE. (or Auto in coarse Stage 1 only)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {
                    "IBRION=2": "VASP CG uses total energy line search, which is INCONSISTENT with projected NEB forces!",
                    "POTIM!=0": "When IOPT > 0, nonzero POTIM causes VASP and VTST to BOTH move atoms!",
                    "EDIFFG>0": "Positive EDIFFG checks energy differences, which is invalid for NEB forces!",
                },
                "exit_criteria": "Max perpendicular force on all images < 0.10 eV/Å and smooth energy profile along band.",
                "notes": "For solid-state phase transitions involving lattice changes, add LNEBCELL=.TRUE., ISIF=3, and IOPT=3 (SS-NEB).",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Climbing-Image Convergence (LCLIMB=.TRUE., LBFGS or FIRE)",
                "vasp_binary": "vasp_std (compiled with VTST)",
                "carry_over_files": "In each 01..NN directory: cp CONTCAR POSCAR (keep 00/ and N+1/ unchanged).",
                "kpoints_guidance": "Exact production k-mesh matching endpoints.",
                "required_tags": {
                    "ICHAIN": "0",
                    "IMAGES": "Same as Stage 1",
                    "SPRING": "-5.0",
                    "LCLIMB": ".TRUE. (drives highest-energy image to exact saddle point)",
                    "IBRION": "3",
                    "POTIM": "0",
                    "IOPT": "1 (LBFGS, fast near MEP) or 7 (FIRE, safest if LBFGS oscillates)",
                    "NSW": "200",
                    "EDIFF": "1E-6 (or 1E-7)",
                    "EDIFFG": "-0.03 (or -0.02 for publication accuracy)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "ISYM": "0",
                },
                "recommended_tags": {
                    "LGLOBAL": ".TRUE. (for IOPT=1 LBFGS global band optimization)",
                    "LAUTOSCALE": ".TRUE. (for IOPT=1)",
                    "MAXMOVE": "0.2",
                    "ILBFGSMEM": "20",
                },
                "forbidden_tags": {
                    "IBRION=2": "Never use VASP built-in CG with NEB/CI-NEB!",
                    "POTIM!=0": "Must remain 0 whenever IOPT > 0!",
                    "EDIFFG>0": "Must remain negative!",
                },
                "exit_criteria": "Max force on climbing image < 0.03 eV/Å. Follow up with IBRION=5 frequency check on the climbing image POSCAR to confirm exactly ONE imaginary frequency!",
                "notes": "If CI-NEB converges slowly near the saddle, extract the climbing image + tangent via neb2dim.pl and finish with VTST Dimer (vtst_dimer).",
            },
        ],
    },
    {
        "workflow_id": "vtst_dimer",
        "domain": "catalysis_surfaces",
        "title": "VTST Dimer Saddle-Point Refinement (ICHAIN=2)",
        "summary": "Single-image min-mode following transition-state search or refinement from a CI-NEB climbing image using Henkelman VTST Dimer.",
        "prerequisites": "Requires VASP compiled with VTST. Provide POSCAR (saddle guess or climbing image) and MODECAR (initial unit tangent vector, e.g. from neb2dim.pl or imaginary vibrational mode).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "VTST Dimer Saddle-Point Search",
                "vasp_binary": "vasp_std (compiled with VTST; single-image MPI job)",
                "carry_over_files": "POSCAR (saddle guess) + MODECAR (initial tangent vector; strongly recommended).",
                "kpoints_guidance": "Exact production k-mesh matching endpoints.",
                "required_tags": {
                    "ICHAIN": "2 (Dimer method)",
                    "IBRION": "3 (MANDATORY)",
                    "POTIM": "0 (MANDATORY)",
                    "IOPT": "2 (CG recommended for Dimer) or 1 (LBFGS) or 7 (FIRE)",
                    "NSW": "200-500",
                    "EDIFF": "1E-7 (tight SCF is critical for finite-difference dimer curvature!)",
                    "EDIFFG": "-0.02 (or -0.01; MUST BE NEGATIVE)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "ISYM": "0",
                },
                "recommended_tags": {
                    "DDR": "0.005 (dimer separation in Å; default 5E-3)",
                    "DROTMAX": "4-10 (max rotation steps per translation step)",
                    "DFNMIN": "0.01 (rotational force below which dimer does not rotate)",
                    "DFNMAX": "1.0 (rotational force stopping threshold)",
                    "MAXMOVE": "0.1-0.2",
                    "ADDGRID": ".TRUE.",
                },
                "forbidden_tags": {
                    "IBRION=2": "Incompatible with VTST Dimer!",
                    "POTIM!=0": "Must be 0 when IOPT > 0!",
                    "EDIFF=1E-4": "Too loose — curvature finite differences (DDR=0.005 Å) will be drowned in electronic noise!",
                    "LREAL=Auto": "Noise corrupts dimer rotation curvature!",
                },
                "exit_criteria": "DIMCAR shows negative curvature, torque < DFNMIN, and force < |EDIFFG|. Verify with IBRION=5 frequency calculation (exactly 1 imaginary mode) and optionally displace +/- along mode to verify endpoints.",
                "notes": "On restart, copy CENTCAR -> POSCAR and NEWMODECAR -> MODECAR! For Lanczos alternative, use ICHAIN=3 with SNL=20, SDR=0.001, SLTOL=0.01.",
            }
        ],
    },
    # =========================================================================
    # DOMAIN 2: ELECTROCHEMISTRY & SOLVATED INTERFACES
    # =========================================================================
    {
        "workflow_id": "vaspsol_implicit_solvation",
        "domain": "electrochemistry_solvation",
        "title": "VASPsol Implicit Solvation (Vacuum -> Solvated Restart Workflow)",
        "summary": "Authoritative two-stage workflow for classic VASPsol (linear polarizable continuum + optional linearized Poisson-Boltzmann Debye screening).",
        "prerequisites": "Requires VASP compiled with VASPsol patch (henniggroup/VASPsol). Always converge a vacuum WAVECAR first before turning on LSOL=.TRUE. to prevent cavitation SCF blow-ups.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Converged Vacuum Reference (Save WAVECAR)",
                "vasp_binary": "vasp_std (VASPsol build)",
                "carry_over_files": "Relaxed POSCAR (symmetric slab preferred for electrochemistry, or >=20 Å solvent region).",
                "kpoints_guidance": "Production k-mesh (MxNx1 for slabs, 1x1x1 for molecules).",
                "required_tags": {
                    "LSOL": ".FALSE.",
                    "LWAVE": ".TRUE. (MANDATORY for Stage 2 restart)",
                    "PREC": "Accurate (cavitation grid resolution requires Accurate)",
                    "ENCUT": ">= 450-500 (cavitation energy needs higher cutoff than bare vacuum!)",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {"LCHARG": ".TRUE.", "LASPH": ".TRUE.", "ALGO": "Normal"},
                "forbidden_tags": {"LWAVE=.FALSE.": "Starting VASPsol from random orbitals frequently fails to converge!"},
                "exit_criteria": "Converged vacuum WAVECAR and energy.",
                "notes": "Do not change ENCUT, PREC, NGX/NGY/NGZ, or KPOINTS between Stage 1 and Stage 2 so WAVECAR reads cleanly.",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Solvated Calculation (LSOL=.TRUE. from Vacuum WAVECAR)",
                "vasp_binary": "vasp_std (VASPsol build)",
                "carry_over_files": "Keep WAVECAR (and CONTCAR -> POSCAR) from Stage 1.",
                "kpoints_guidance": "Exact same k-mesh as Stage 1.",
                "required_tags": {
                    "LSOL": ".TRUE.",
                    "ISTART": "1 (read vacuum WAVECAR)",
                    "PREC": "Accurate",
                    "ENCUT": "Same high ENCUT as Stage 1 (>=450-500 eV)",
                    "LREAL": ".FALSE.",
                    "EB_K": "78.4 (water; change for other solvents, e.g. 37.5 MeCN, 46.7 DMSO)",
                    "TAU": "5.25E-4 (default water; set 0 to disable cavitation noise on rough grids)",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "LAMBDA_D_K": "3.04 (1 M monovalent aqueous electrolyte at 298 K; omit or 0 for pure neutral solvent)",
                    "NC_K": "0.0025 (classic VASPsol default)",
                    "SIGMA_K": "0.6 (classic VASPsol default)",
                    "ALGO": "Normal or All (switch to All if Normal oscillates with electrolyte)",
                    "NELM": "150",
                    "LRHOB": ".FALSE. (WARNING: LRHOB=.TRUE. writes RHOB on EVERY SCF step — only enable in a separate static post-step!)",
                },
                "forbidden_tags": {
                    "LRHOB=.TRUE. (during relaxation)": "Writes bound charge file every single SCF iteration, severely slowing down calculation!",
                    "PREC=Normal": "Coarse FFT grid causes severe noise in cavitation energy & forces!",
                },
                "exit_criteria": "Converged solvated SCF & forces; extract FERMI_SHIFT from stdout/vasp.out and apply electrostatic reference alignment (E_F_aligned = E_F + FERMI_SHIFT; energy correction Q * FERMI_SHIFT for charged cells!).",
                "notes": "Check that vacuum/solvent region is >= 20 Å so the electrostatic potential plateaus cleanly to zero (shifted by FERMI_SHIFT) in bulk electrolyte.",
            },
        ],
    },
    {
        "workflow_id": "vaspsol_pp_electrolyte",
        "domain": "electrochemistry_solvation",
        "title": "VASPsol++ / Nonlinear Implicit Electrolyte Workflow",
        "summary": "Nonlocal & nonlinear implicit solvent + finite-size electrolyte modeling with VASPsol++ (ISOL=2) or Hennig nonlinear branch (LNLSOL=.TRUE.).",
        "prerequisites": "Requires VASP compiled with VASPsol++ (ISOL=2) or nonlinear VASPsol (LNLSOL=.TRUE.). Verify which branch your binary was compiled from! Always restart from a converged vacuum WAVECAR.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Vacuum Pre-Convergence (Save WAVECAR)",
                "vasp_binary": "vasp_std (VASPsol++ build)",
                "carry_over_files": "Symmetric slab POSCAR with >=25 Å electrolyte spacing.",
                "kpoints_guidance": "Production k-mesh.",
                "required_tags": {"LSOL": ".FALSE.", "LWAVE": ".TRUE.", "PREC": "Accurate", "ENCUT": ">=500", "LREAL": ".FALSE.", "EDIFF": "1E-6"},
                "recommended_tags": {"ALGO": "Normal", "LASPH": ".TRUE."},
                "forbidden_tags": {"LWAVE=.FALSE.": "Always pre-converge WAVECAR in vacuum before nonlinear solvation!"},
                "exit_criteria": "Converged WAVECAR.",
                "notes": "Symmetric slabs (adsorbates on both faces) avoid dipole jumps across periodic boundaries when charging the electrode.",
            },
            {
                "stage_order": 2,
                "stage_name": "Nonlinear Implicit Electrolyte (VASPsol++ ISOL=2)",
                "vasp_binary": "vasp_std (VASPsol++ build)",
                "carry_over_files": "WAVECAR + POSCAR from Stage 1.",
                "kpoints_guidance": "Exact same k-mesh as Stage 1.",
                "required_tags": {
                    "LSOL": ".TRUE.",
                    "ISTART": "1",
                    "ISOL": "2 (VASPsol++ nonlinear/nonlocal electrolyte; or LNLSOL=.TRUE. in older NLN_KAPPA_R2C535 branch)",
                    "C_MOLAR": "1.0 (bulk electrolyte molarity in mol/L; in NLN_KAPPA branch use NION_COUNT_K / NION_K / ZION_K / RION_K)",
                    "R_ION": "4.0 (solvated ionic radius in Å — MUST set explicitly; default solvent radius is too small and causes blow-up!)",
                    "EPS_BULK": "78.4 (or EB_K=78.4 depending on build)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "LNLION": ".TRUE. (nonlinear ionic screening)",
                    "ZION": "1.0 (electrolyte valency)",
                    "R_SOLV": "1.40 (water radius in Å)",
                    "NC_K": "0.015 (VASPsol++ ISOL=2 default; vs 0.0025 for ISOL=1)",
                    "TAU": "8.79E-4 (VASPsol++ ISOL=2 default; vs 5.25E-4 for ISOL=1)",
                    "ALGO": "All or Damped (nonlinear Poisson-Boltzmann benefits from damped/all-bands electronic solver)",
                    "NELM": "200",
                },
                "forbidden_tags": {
                    "Missing R_ION / RION_K": "Without explicit finite ionic radius, nonlinear steric screening diverges at high surface charge!",
                    "IDIPOL/LDIPOL on charged cell": "Do NOT combine dipole correction with net charged electrolyte cells (NELECT != neutral)!",
                },
                "exit_criteria": "Converged SCF + smooth double-layer potential plateau in bulk electrolyte.",
                "notes": "In the older henniggroup NLN_KAPPA_R2C535 branch, use LNLSOL=.TRUE., NSOL_K=55.35, EINFTY_K=1.78, P0_K=2.3892, NION_COUNT_K=2, NION_K=1 1, ZION_K=1 -1, RION_K=1.52 2.26.",
            },
        ],
    },
    {
        "workflow_id": "grand_canonical_constant_potential",
        "domain": "electrochemistry_solvation",
        "title": "Grand-Canonical Constant-Potential Electrocatalysis (NELECT Sweep + VASPsol)",
        "summary": "Compute potential-dependent free energies G(U) by scanning net surface charge (NELECT) in implicit electrolyte and transforming to grand-canonical energy Omega(U).",
        "prerequisites": "Symmetric slab (>=25 Å electrolyte), VASPsol/VASPsol++ build with electrolyte screening (LAMBDA_D_K or ISOL=2/C_MOLAR) so counter-charge compensates non-neutral NELECT without artificial jellium background divergence.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Neutral Point-of-Zero-Charge (PZC) Solvated Calculation",
                "vasp_binary": "vasp_std (VASPsol build)",
                "carry_over_files": "Converged vacuum WAVECAR + symmetric slab POSCAR.",
                "kpoints_guidance": "Dense 2D k-mesh (Fermi level shifts are sensitive to k-point density!).",
                "required_tags": {
                    "LSOL": ".TRUE.",
                    "LAMBDA_D_K": "3.04 (or ISOL=2 + C_MOLAR=1.0 + R_ION=4.0)",
                    "ISTART": "1",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                    "LWAVE": ".TRUE.",
                },
                "recommended_tags": {"ALGO": "Normal", "ISMEAR": "1", "SIGMA": "0.1", "LVHAR": ".TRUE. (verify flat bulk electrolyte potential)"},
                "forbidden_tags": {"LDIPOL=.TRUE.": "Do not use dipole correction with charged electrolyte cells."},
                "exit_criteria": "Record neutral NELECT_0, E_F, FERMI_SHIFT, and U_PZC = (-E_F - FERMI_SHIFT - Phi_SHE) / e (e.g., Phi_SHE ~ 4.44-4.60 V depending on benchmark).",
                "notes": "Verify planar-averaged LOCPOT (with LVHAR=.TRUE.) is flat in the middle of the electrolyte region.",
            },
            {
                "stage_order": 2,
                "stage_name": "Charge Scan (NELECT = NELECT_0 + dQ) & Grand-Canonical Legendre Transform",
                "vasp_binary": "vasp_std (VASPsol build)",
                "carry_over_files": "Copy Stage 1 WAVECAR & POSCAR into folders for dQ in [-1.5, -1.0, -0.5, 0.0, +0.5, +1.0, +1.5] e.",
                "kpoints_guidance": "Exact same dense k-mesh as Stage 1.",
                "required_tags": {
                    "NELECT": "NELECT_0 + dQ (positive dQ = more electrons = more negative/cathodic potential!)",
                    "LSOL": ".TRUE.",
                    "LAMBDA_D_K": "3.04 (MUST have electrolyte screening active so counterions neutralize dQ!)",
                    "ISTART": "1",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "IBRION": "2 (or 1) if relaxing geometry at each charge state",
                    "EDIFFG": "-0.02",
                    "ALGO": "All (more stable for strongly charged slabs)",
                    "NELM": "200",
                },
                "forbidden_tags": {
                    "LAMBDA_D_K=0": "Charging a slab in pure dielectric without electrolyte screening leaves a uniform jellium background that diverges with vacuum thickness!",
                    "LDIPOL=.TRUE.": "Incompatible with net charged electrolyte cells.",
                },
                "exit_criteria": "For each charge q = -(NELECT - NELECT_0), compute corrected potential Phi = -(E_F + FERMI_SHIFT)/e and grand-canonical energy Omega(U) = E_corr(q) - dN_e * (E_F_abs) = E_VASP + dQ * FERMI_SHIFT - dN_e * mu_e(U), then fit quadratic C(U-U_PZC)^2.",
                "notes": "Double-check sign convention of FERMI_SHIFT in your exact VASPsol version by comparing E_F against the bulk electrolyte plateau of planar-averaged LOCPOT (LVHAR=.TRUE.)!",
            },
        ],
    },
    # =========================================================================
    # DOMAIN 3: BULK CRYSTALS, MAGNETISM & ELECTRONIC STRUCTURE
    # =========================================================================
    {
        "workflow_id": "bulk_cell_relaxation",
        "domain": "bulk_electronic",
        "title": "Pulay-Free Bulk Cell + Ion Relaxation -> Static SCF",
        "summary": "Two-step ISIF=3 cell+ion relaxation with elevated ENCUT (>= 1.3x max ENMAX) followed by a clean final static SCF run with tetrahedron smearing.",
        "prerequisites": "Check max ENMAX across all species in POTCAR via lookup_paw_potential(). Set ENCUT >= 1.3 * max(ENMAX) (typically >= 520 eV for oxides/nitrides) to eliminate Pulay stress errors.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Initial Cell + Ion Relaxation (ISIF=3)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Initial bulk POSCAR.",
                "kpoints_guidance": "Gamma-centered mesh with k*a >= 30 Å (insulators) or >= 45 Å (metals); or KSPACING=0.20-0.25 with KGAMMA=.TRUE..",
                "required_tags": {
                    "ISIF": "3 (relax positions, cell shape, and volume)",
                    "IBRION": "2 (CG — safest when volume changes significantly)",
                    "NSW": "100",
                    "ENCUT": ">= 1.3 * max(ENMAX) (MANDATORY to suppress Pulay stress!)",
                    "PREC": "Accurate",
                    "EDIFF": "1E-6",
                    "EDIFFG": "-0.01 (or -0.02)",
                    "ISMEAR": "0 (SIGMA=0.05 for insulators/semiconductors) or 1 (SIGMA=0.1-0.2 for metals)",
                    "LREAL": ".FALSE. (always exact projection for bulk cells!)",
                },
                "recommended_tags": {
                    "LASPH": ".TRUE.",
                    "ADDGRID": ".TRUE.",
                    "ALGO": "Normal",
                    "ISPIN": "2 (for magnetic/open-shell transition metals; set MAGMOM)",
                },
                "forbidden_tags": {
                    "ISMEAR=-5": "Tetrahedron method can give inaccurate forces for metals during ionic relaxation.",
                    "LREAL=Auto": "Introduces stress tensor noise that corrupts lattice constants!",
                },
                "exit_criteria": "Forces < 0.01 eV/Å, external pressure < 0.5 kB.",
                "notes": "Because plane-wave basis set is fixed at the initial cell volume in VASP, ALWAYS do Stage 2 restart from CONTCAR if volume changed by > 2%!",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Re-Relaxation on Updated Plane-Wave Basis",
                "vasp_binary": "vasp_std",
                "carry_over_files": "cp CONTCAR POSCAR; remove old WAVECAR (plane-wave basis changed!).",
                "kpoints_guidance": "Exact same k-mesh as Stage 1.",
                "required_tags": {
                    "ISIF": "3",
                    "IBRION": "2 (or 1)",
                    "NSW": "60",
                    "ENCUT": "Same >= 1.3 * max(ENMAX)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-7",
                    "EDIFFG": "-0.005 (or -0.01)",
                },
                "recommended_tags": {"LASPH": ".TRUE.", "ADDGRID": ".TRUE."},
                "forbidden_tags": {"ISTART=1 (after large volume jump)": "Old WAVECAR basis mismatch slows or distorts convergence; start fresh or verify."},
                "exit_criteria": "Converges in 1-3 ionic steps with negligible volume drift (<0.1%) and pressure < 0.2 kB.",
                "notes": "This second ISIF=3 pass completely eliminates residual Pulay stress from basis-set volume change.",
            },
            {
                "stage_order": 3,
                "stage_name": "Stage 3: Final Static Single-Point SCF (Tetrahedron Method)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "cp CONTCAR POSCAR (remove old WAVECAR/CHGCAR).",
                "kpoints_guidance": "Same or denser Gamma-centered k-mesh (>= 4 irreducible k-points required for ISMEAR=-5!).",
                "required_tags": {
                    "NSW": "0",
                    "IBRION": "-1",
                    "ISMEAR": "-5 (Blöchl tetrahedron method — gold standard for total energy & DOS)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-7",
                    "LCHARG": ".TRUE. (save CHGCAR for DOS/Bands)",
                    "LWAVE": ".TRUE. (optional, for HSE06/SOC/optics restarts)",
                },
                "recommended_tags": {"LASPH": ".TRUE.", "LORBIT": "11 (projected DOS/magnetization)"},
                "forbidden_tags": {"ISMEAR=-5 with <4 k-points": "VASP crashes if k-mesh cannot form tetrahedra!"},
                "exit_criteria": "Clean static total energy, converged CHGCAR/WAVECAR ready for electronic structure post-processing.",
                "notes": "Use this Stage 3 energy for formation energies, convex hulls, and phase stability.",
            },
        ],
    },
    {
        "workflow_id": "dos_pdos",
        "domain": "bulk_electronic",
        "title": "Density of States & Projected DOS (DOS / PDOS)",
        "summary": "Two-stage workflow: self-consistent CHGCAR generation followed by dense non-SCF (ICHARG=11) tetrahedron DOS with site/orbital projection (LORBIT=11).",
        "prerequisites": "Start from a fully relaxed bulk or slab POSCAR.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Self-Consistent Charge Density (CHGCAR)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Relaxed POSCAR.",
                "kpoints_guidance": "Standard converged Gamma-centered k-mesh.",
                "required_tags": {"NSW": "0", "IBRION": "-1", "LCHARG": ".TRUE.", "PREC": "Accurate", "LREAL": ".FALSE.", "EDIFF": "1E-6"},
                "recommended_tags": {"ISMEAR": "-5 (bulk) or 0 (2D/slab)", "LASPH": ".TRUE.", "LWAVE": ".FALSE."},
                "forbidden_tags": {"LCHARG=.FALSE.": "Stage 2 requires CHGCAR!"},
                "exit_criteria": "Converged CHGCAR written.",
                "notes": "Ensure the exact same ENCUT, PREC, NGX/NGY/NGZ, ISPIN, and LASPH are used in Stage 2.",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Non-SCF Dense-Mesh DOS / PDOS (ICHARG=11)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Copy POSCAR + CHGCAR from Stage 1.",
                "kpoints_guidance": "Dense Gamma-centered mesh (~2x denser in each periodic direction than Stage 1).",
                "required_tags": {
                    "ICHARG": "11 (read fixed CHGCAR, non-SCF)",
                    "NSW": "0",
                    "IBRION": "-1",
                    "ISMEAR": "-5 (3D bulk; use ISMEAR=0, SIGMA=0.05 for 2D slabs/molecules with 1 k-point along vacuum)",
                    "LORBIT": "11 (lm-decomposed PDOS in DOSCAR and PROCAR; no RWIGS needed for PAW)",
                    "NEDOS": "2001-3001 (high energy grid resolution)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                },
                "recommended_tags": {
                    "EMIN": "Explicit min energy (e.g. -15)",
                    "EMAX": "Explicit max energy (e.g. +10)",
                    "NBANDS": "Increase ~20-30% above default to capture conduction states",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {
                    "NSW>0": "NEVER run ionic relaxation with ICHARG=11 (fixed charge density)!",
                    "LHFCALC=.TRUE. with ICHARG=11": "Hybrid functionals CANNOT use ICHARG=11! Use zero-weight k-points in a single SCF instead!",
                },
                "exit_criteria": "Smooth DOSCAR / vasprun.xml; check integrated DOS against NELECT and verify Fermi level.",
                "notes": "For 2D slabs where k_z=1, ISMEAR=-5 fails; use ISMEAR=0 with small SIGMA=0.05 instead.",
            },
        ],
    },
    {
        "workflow_id": "band_structure",
        "domain": "bulk_electronic",
        "title": "Electronic Band Structure (Standard DFT & Hybrid Zero-Weight Note)",
        "summary": "Standard two-step PBE/GGA/meta-GGA band structure along high-symmetry k-path using CHGCAR + ICHARG=11 + Line-mode KPOINTS.",
        "prerequisites": "Standardize primitive cell first (e.g., via spglib/Seek-path/ASE cell.bandpath) so high-symmetry k-path coordinates match the exact cell orientation!",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Self-Consistent Charge Density on Uniform Mesh",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Standardized primitive POSCAR.",
                "kpoints_guidance": "Uniform converged Gamma-centered k-mesh.",
                "required_tags": {"NSW": "0", "IBRION": "-1", "LCHARG": ".TRUE.", "PREC": "Accurate", "EDIFF": "1E-7", "LREAL": ".FALSE."},
                "recommended_tags": {"ISMEAR": "-5 (or 0)", "LASPH": ".TRUE.", "LORBIT": "11"},
                "forbidden_tags": {"LCHARG=.FALSE.": "Stage 2 needs CHGCAR."},
                "exit_criteria": "Converged CHGCAR.",
                "notes": "For hybrid functionals (HSE06/PBE0), save WAVECAR (LWAVE=.TRUE.) and use zero-weight k-points in Stage 2 with ICHARG=0/ISTART=1 instead of ICHARG=11!",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Non-SCF High-Symmetry Line-Mode Band Structure",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Copy POSCAR + CHGCAR from Stage 1; replace KPOINTS with Line-mode high-symmetry path.",
                "kpoints_guidance": "KPOINTS in Line-mode (Reciprocal) with 20-40 points per segment along Seek-path/Brillouin-zone path.",
                "required_tags": {
                    "ICHARG": "11 (non-SCF for GGA/LDA/meta-GGA)",
                    "NSW": "0",
                    "IBRION": "-1",
                    "ISMEAR": "0 (Gaussian — MANDATORY for Line-mode KPOINTS!)",
                    "SIGMA": "0.05",
                    "LORBIT": "11 (for orbital-projected 'fat bands' in PROCAR)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                },
                "recommended_tags": {"NBANDS": "Increase ~20-30% for conduction bands", "LWAVE": ".FALSE.", "LCHARG": ".FALSE."},
                "forbidden_tags": {
                    "ISMEAR=-5": "Tetrahedron method CRASHES on 1D Line-mode k-paths!",
                    "ICHARG=11 with LHFCALC=.TRUE.": "Hybrids require zero-weight k-points in a single SCF run (never ICHARG=11)!",
                },
                "exit_criteria": "Clean eigenvalues in EIGENVAL and vasprun.xml; align Fermi energy from Stage 1 uniform mesh (NOT Stage 2 line-mode!).",
                "notes": "Always take E_Fermi from Stage 1 (uniform k-mesh), because a 1D k-path does not sample the Brillouin zone volume.",
            },
        ],
    },
    {
        "workflow_id": "dft_plus_u",
        "domain": "bulk_electronic",
        "title": "Spin-Polarized DFT+U (Dudarev Approach for Transition-Metal Oxides / f-Electrons)",
        "summary": "Authoritative Dudarev DFT+U setup with proper LMAXMIX, LASPH, initial magnetic ordering, and U-ramping tips to avoid metastable electronic states.",
        "prerequisites": "Know species ordering in POSCAR/POTCAR (LDAUL/LDAUU/LDAUJ arrays MUST match the exact species order in POTCAR!).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "DFT+U Spin-Polarized Relaxation / SCF",
                "vasp_binary": "vasp_std",
                "carry_over_files": "POSCAR with exact known species order.",
                "kpoints_guidance": "Converged Gamma-centered k-mesh.",
                "required_tags": {
                    "ISPIN": "2",
                    "MAGMOM": "Explicit initial spin ordering (e.g. AFM/FM, slightly oversized like 4.0-5.0 for Fe/Co/Mn)",
                    "LDAU": ".TRUE.",
                    "LDAUTYPE": "2 (Dudarev simplified rotationally invariant U_eff = U - J)",
                    "LDAUL": "One integer per POTCAR species (-1=none, 2=d-electrons, 3=f-electrons)",
                    "LDAUU": "One float per POTCAR species (e.g. 5.3 0.0 for Fe O)",
                    "LDAUJ": "One float per POTCAR species (all 0.0 when using Dudarev U_eff)",
                    "LMAXMIX": "4 (for d-electrons) or 6 (for f-electrons) — MANDATORY!",
                    "LASPH": ".TRUE. (MANDATORY for accurate PAW on-site +U energies!)",
                },
                "recommended_tags": {
                    "LDAUPRINT": "1 or 2 (print occupation matrices to OUTCAR to check metastable states)",
                    "ALGO": "Normal or All (avoid Fast if SCF oscillates)",
                    "AMIX": "0.2",
                    "BMIX": "0.0001",
                    "AMIX_MAG": "0.8",
                    "BMIX_MAG": "0.0001",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "forbidden_tags": {
                    "LMAXMIX=2 (default)": "Omits d/f PAW charge-density components in mixing, causing wrong energies & SCF failure!",
                    "LASPH=.FALSE.": "Neglects non-spherical PAW contributions — large errors in +U energies and magnetic moments!",
                },
                "exit_criteria": "Verify final atomic magnetic moments in OUTCAR (magnetization x/y/z) and occupation matrices match physical oxidation/spin state.",
                "notes": "In ASE Vasp(...), pass `ldau=True, ldautype=2, ldau_luj={'Fe': {'L': 2, 'U': 5.3, 'J': 0.0}, 'O': {'L': -1, 'U': 0.0, 'J': 0.0}}` so ASE maps species order automatically!",
            }
        ],
    },
    {
        "workflow_id": "spin_orbit_coupling",
        "domain": "bulk_electronic",
        "title": "Noncollinear Magnetism & Spin-Orbit Coupling (SOC / MAE)",
        "summary": "Two-stage collinear -> noncollinear SOC workflow using vasp_ncl, with exact SAXIS and MAGMOM 3-vector formatting.",
        "prerequisites": "Requires the noncollinear VASP binary `vasp_ncl`! `vasp_std` CANNOT run LSORBIT=.TRUE.!",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Collinear Pre-Convergence (Save CHGCAR)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Relaxed POSCAR.",
                "kpoints_guidance": "Dense Gamma-centered k-mesh (especially for MAE!).",
                "required_tags": {"ISPIN": "2", "LCHARG": ".TRUE.", "PREC": "Accurate", "LREAL": ".FALSE.", "EDIFF": "1E-7", "LASPH": ".TRUE."},
                "recommended_tags": {"LMAXMIX": "4 (d) or 6 (f)", "ISYM": "0 (or -1)"},
                "forbidden_tags": {"LSORBIT=.TRUE. in vasp_std": "Will fail immediately — use vasp_ncl in Stage 2."},
                "exit_criteria": "Converged collinear CHGCAR.",
                "notes": "Note: WAVECAR from collinear vasp_std CANNOT be read by vasp_ncl; only CHGCAR is portable (or start fresh with ISTART=0 in vasp_ncl).",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Noncollinear SOC Calculation (vasp_ncl)",
                "vasp_binary": "vasp_ncl (MANDATORY!)",
                "carry_over_files": "POSCAR (+ collinear CHGCAR if running non-SCF MAE with ICHARG=11, or fresh SCF with ICHARG=2).",
                "kpoints_guidance": "Very dense k-mesh for MAE; NO symmetry reduction!",
                "required_tags": {
                    "LSORBIT": ".TRUE.",
                    "LNONCOLLINEAR": ".TRUE. (automatically set by LSORBIT, explicit is best)",
                    "ISYM": "-1 (or 0; symmetry MUST be switched off for SOC!)",
                    "MAGMOM": "3*N_atoms entries (mx my mz for EVERY atom, e.g. 0 0 3.0 0 0 0.0)",
                    "SAXIS": "Quantization axis vector (e.g. 0 0 1 for z, 1 0 0 for x)",
                    "GGA_COMPAT": ".FALSE. (restores full lattice symmetry for GGA gradient corrections)",
                    "LASPH": ".TRUE.",
                    "LMAXMIX": "4 (d) or 6 (f)",
                    "PREC": "Accurate",
                    "EDIFF": "1E-7 (1E-8 for MAE)",
                },
                "recommended_tags": {"NBANDS": "At least 2x collinear NBANDS (spinors double the bands!)", "ALGO": "Normal"},
                "forbidden_tags": {
                    "vasp_std binary": "SOC requires vasp_ncl!",
                    "ISYM=2": "Symmetry breaks spin-orbit coupling degeneracies and gives wrong MAE!",
                    "Scalar MAGMOM (N_atoms)": "Noncollinear MAGMOM MUST have 3*N_atoms values!",
                },
                "exit_criteria": "Converged spinor SCF; for MAE compare total energies across SAXIS orientations (e.g. 0 0 1 vs 1 0 0) at identical k-mesh, NBANDS, and ISYM=-1.",
                "notes": "Always set ISPIN=1 (or omit ISPIN) when LNONCOLLINEAR=.TRUE. — VASP ignores ISPIN=2 in noncollinear mode.",
            },
        ],
    },
    {
        "workflow_id": "hybrid_hse06",
        "domain": "bulk_electronic",
        "title": "Screened Hybrid Functional (HSE06 / PBE0) Two-Stage Workflow",
        "summary": "Pre-converge orbitals with PBE (save WAVECAR), then switch on exact exchange (LHFCALC=.TRUE.) with ALGO=All/Damped and zero-weight k-points for band structures.",
        "prerequisites": "Do NOT use soft (_s) POTCARs for hybrid functionals! Standard or _h/_GW PAW potentials are required.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: PBE Orbital Pre-Convergence (Save WAVECAR)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Relaxed POSCAR.",
                "kpoints_guidance": "Gamma-centered mesh (MUST be Gamma-centered for Fock exchange downsampling NKRED!).",
                "required_tags": {
                    "LHFCALC": ".FALSE.",
                    "LWAVE": ".TRUE. (MANDATORY — cuts HSE06 SCF time by 3-5x!)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {"ALGO": "Normal", "LASPH": ".TRUE.", "KPAR": "Match k-points / nodes"},
                "forbidden_tags": {"LWAVE=.FALSE.": "Starting HSE06 without PBE WAVECAR is extremely slow and often diverges!"},
                "exit_criteria": "Converged PBE WAVECAR.",
                "notes": "Keep ENCUT, PREC, KPOINTS, and NBANDS identical between Stage 1 and Stage 2.",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: HSE06 Screened Hybrid SCF / Relaxation",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Keep WAVECAR + POSCAR from Stage 1.",
                "kpoints_guidance": "Exact same Gamma-centered mesh as Stage 1 (add zero-weight k-points here for HSE06 band structure!).",
                "required_tags": {
                    "LHFCALC": ".TRUE.",
                    "HFSCREEN": "0.2 (HSE06 screening parameter in Å^-1; set 0.0 for PBE0)",
                    "AEXX": "0.25 (25% exact exchange)",
                    "ALGO": "All (semiconductors/insulators) or Damped (small-gap/metals, with TIME=0.4)",
                    "ISTART": "1 (read PBE WAVECAR)",
                    "PRECFOCK": "Normal (production) or Fast (for screening/relaxation)",
                    "LASPH": ".TRUE.",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "TIME": "0.4 (step size for ALGO=All/Damped; reduce to 0.2 if oscillating)",
                    "NKRED": "2 (optional Fock k-grid downsampling if k-mesh is even, speeds up 4-8x; test accuracy!)",
                    "ISMEAR": "0 (SIGMA=0.05)",
                },
                "forbidden_tags": {
                    "ALGO=Fast": "RMM-DIIS (ALGO=Fast/VeryFast) is UNSTABLE with Hartree-Fock exact exchange!",
                    "ICHARG=11": "Hybrids depend on orbitals (WAVECAR), NOT just CHGCAR — NEVER use ICHARG=11 for HSE06 bands/DOS!",
                    "Soft _s POTCARs": "VASP Wiki warns against _s potentials for HF/hybrid functionals!",
                },
                "exit_criteria": "Converged HSE06 total energy / band gap; for HSE06 band structure append k-path points with weight=0 to the uniform IBZKPT mesh in a single SCF.",
                "notes": "For HSE06 band structures, copy IBZKPT from Stage 1, append high-symmetry path k-points with weight 0, and run Stage 2 with ISTART=1, LHFCALC=.TRUE., ALGO=All/Damped.",
            },
        ],
    },
    {
        "workflow_id": "metagga_r2scan",
        "domain": "bulk_electronic",
        "title": "r2SCAN Meta-GGA Workflow (VASP 6.2+)",
        "summary": "Numerically well-behaved meta-GGA (r2SCAN) with mandatory LASPH, KPAR/ALGO tuning, and optional r2SCAN+rVV10 dispersion.",
        "prerequisites": "Requires VASP >= 6.2 for METAGGA=R2SCAN (VASP 6.4+ recommended). Always use standard or hard PAW potentials (NOT _s).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "PBE Pre-Convergence (Optional but Recommended for Difficult Systems)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "POSCAR.",
                "kpoints_guidance": "Converged Gamma-centered k-mesh.",
                "required_tags": {"LWAVE": ".TRUE.", "PREC": "Accurate", "EDIFF": "1E-5"},
                "recommended_tags": {"ALGO": "Normal"},
                "forbidden_tags": {},
                "exit_criteria": "Converged PBE WAVECAR.",
                "notes": "r2SCAN converges much more cleanly than original SCAN, so direct start often works, but PBE WAVECAR helps on magnetic oxides.",
            },
            {
                "stage_order": 2,
                "stage_name": "r2SCAN Production SCF / Relaxation",
                "vasp_binary": "vasp_std",
                "carry_over_files": "POSCAR (+ optional WAVECAR from Stage 1).",
                "kpoints_guidance": "Converged Gamma-centered k-mesh.",
                "required_tags": {
                    "METAGGA": "R2SCAN (VASP 6.2+)",
                    "LASPH": ".TRUE. (MANDATORY for all meta-GGAs!)",
                    "ALGO": "All (most robust for meta-GGA; Normal also works for metals)",
                    "PREC": "Accurate",
                    "ENCUT": ">= 520 (or >= 1.3 * max ENMAX; meta-GGAs need dense grids)",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "ADDGRID": ".TRUE. (improves kinetic energy density grid)",
                    "LMIXTAU": ".TRUE. (helps SCF convergence for meta-GGA)",
                    "LUSE_VDW": ".TRUE. (only if adding rVV10 nonlocal vdW with BPARAM=11.95, CPARAM=0.0093)",
                    "KSPACING": "0.22 (if not using KPOINTS file)",
                },
                "forbidden_tags": {
                    "LASPH=.FALSE.": "Meta-GGA kinetic energy density requires aspherical PAW terms — omitting LASPH causes major errors!",
                    "IVDW=11 or 12 (unmodified)": "Standard PBE D3 parameters are NOT tuned for r2SCAN; use r2SCAN+rVV10 (BPARAM=11.95) or IVDW=13 (DFT-D4 in VASP 6.4+)!",
                    "ALGO=Fast": "Frequently fails or oscillates with meta-GGAs!",
                },
                "exit_criteria": "Clean monotonic SCF convergence and accurate energies/forces.",
                "notes": "r2SCAN eliminates the grid-sensitivity egg-box instabilities of original SCAN while retaining its accuracy.",
            },
        ],
    },
    # =========================================================================
    # DOMAIN 4: AIMD, VASP MLFF & MACE ACTIVE LEARNING
    # =========================================================================
    {
        "workflow_id": "mace_to_vasp_prerelax",
        "domain": "aimd_mlff_mace",
        "title": "MACE Foundation Pre-Relaxation -> VASP DFT Refinement",
        "summary": "Hybrid MLIP+DFT pipeline: screen/pre-relax structures with MACE (float64) in seconds, then refine forces/energies with authoritative VASP DFT.",
        "prerequisites": "Install optional `mace-torch` (or run on GPU node). Match dispersion physics (e.g. MACE `dispersion=True` D3-BJ <-> VASP `IVDW=12`).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: MACE Foundation Model Pre-Relaxation (ASE)",
                "vasp_binary": "python (ASE + MACE)",
                "carry_over_files": "Input CIF/POSCAR -> writes `prerelaxed.vasp`.",
                "kpoints_guidance": "N/A (MACE MLIP)",
                "required_tags": {
                    "model": "mace-mpa-0 (MPA-0, PBE/PBE+U MPtrj+sAlex) or mace-omat-0 (OMat24) or mace-mp-0b3",
                    "default_dtype": "float64 (MANDATORY for geometry optimization stability!)",
                    "dispersion": "True (D3-BJ if target VASP uses IVDW=12; False if matching pure PBE/PBE+U)",
                    "filter": "FrechetCellFilter (bulk) or None + FixAtoms (slabs)",
                    "fmax": "0.02-0.03 eV/A",
                },
                "recommended_tags": {"optimizer": "BFGS or LBFGS", "enable_cueq": "True (if cuEquivariance installed on NVIDIA GPU)"},
                "forbidden_tags": {"default_dtype='float32' for relaxation": "Causes BFGS line-search stalls and noisy Hessian near fmax < 0.05 eV/Å!"},
                "exit_criteria": "MACE forces < 0.02-0.03 eV/Å; sanity-check bond lengths & cell volume.",
                "notes": "Remember MACE-MP/MPA models were trained on Materials Project PBE(+U) settings (ENCUT=520 eV); absolute total energies have a species-dependent offset vs raw VASP — always recompute final VASP DFT energies consistently!",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: VASP DFT Final Refinement (IBRION=1 Quasi-Newton)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Use `prerelaxed.vasp` as VASP POSCAR (preserve Selective Dynamics if slab).",
                "kpoints_guidance": "Production Gamma-centered k-mesh.",
                "required_tags": {
                    "IBRION": "1 (RMM-DIIS quasi-Newton is blazing fast when starting close to DFT minimum!)",
                    "POTIM": "0.3-0.5",
                    "ISIF": "2 (slabs/fixed cell) or 3 (bulk with ENCUT >= 1.3*ENMAX)",
                    "NSW": "60",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                    "EDIFFG": "-0.01 (or -0.02)",
                },
                "recommended_tags": {"LASPH": ".TRUE.", "IVDW": "12 (if matching D3-BJ)", "ALGO": "Normal"},
                "forbidden_tags": {"IBRION=1 when starting far from minimum": "If initial VASP max force > 0.5 eV/Å, run 10 steps of IBRION=2 first."},
                "exit_criteria": "Typically converges in 5-15 VASP ionic steps instead of 60-150.",
                "notes": "If VASP and MACE forces disagree strongly (>0.5 eV/Å) on your chemistry (e.g., unusual oxidation states, electrochemistry, specific functional), collect VASP frames to fine-tune MACE (see vasp_to_mace_finetuning).",
            },
        ],
    },
    {
        "workflow_id": "aimd_nvt_npt",
        "domain": "aimd_mlff_mace",
        "title": "Ab Initio Molecular Dynamics (AIMD: NVT Nose-Hoover / Langevin & NpT)",
        "summary": "Production AIMD setup for liquids, interfaces, and solid-state diffusion with proper timestep, thermostat, ISYM=0, and energy drift monitoring.",
        "prerequisites": "Start from a well-relaxed supercell (typically >= 8-10 Å per lattice vector so Gamma-only sampling is justified). Use tritium mass (3.0 amu) for H only if studying thermodynamics (NOT H-diffusion kinetics) to allow larger POTIM.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Equilibration & Production AIMD (NVT or NpT)",
                "vasp_binary": "vasp_gam (supercell Gamma-only) or vasp_std",
                "carry_over_files": "Relaxed supercell POSCAR.",
                "kpoints_guidance": "Gamma-only (1x1x1) for large supercells (>=10 Å), or small Gamma-centered mesh for metals.",
                "required_tags": {
                    "IBRION": "0 (Molecular Dynamics)",
                    "NSW": "2000-10000 (number of MD steps)",
                    "POTIM": "0.5 (with H atoms) or 1.0-2.0 (heavy atoms only; in fs)",
                    "TEBEG": "Target temperature in K (e.g. 300)",
                    "TEEND": "Target temperature in K (same as TEBEG for constant T)",
                    "MDALGO": "2 (Nose-Hoover NVT) or 3 (Langevin NVT/NpT)",
                    "ISYM": "0 (MANDATORY for MD!)",
                    "ISIF": "2 (NVT) or 3 (NpT with MDALGO=3 + LANGEVIN_GAMMA + LANGEVIN_GAMMA_L + PMASS)",
                    "EDIFF": "1E-5 (or 1E-6 to prevent energy drift)",
                },
                "recommended_tags": {
                    "SMASS": "0 (Nose-Hoover thermostat when MDALGO=2; >=0 gives Nose mass)",
                    "LANGEVIN_GAMMA": "5.0-10.0 per species (in ps^-1 when MDALGO=3)",
                    "LANGEVIN_GAMMA_L": "10.0 (lattice friction when MDALGO=3 + ISIF=3 NpT)",
                    "PMASS": "1000 (lattice fictitious mass for NpT)",
                    "PSTRESS": "0.0 (target pressure in kB for NpT)",
                    "ALGO": "Fast or VeryFast (test stability; use Normal if SCF slips)",
                    "NELMIN": "4 (prevents premature SCF exit & energy drift)",
                    "LREAL": "Auto (large supercells; use .FALSE. if small)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                    "NBLOCK": "1",
                    "ISMEAR": "0 (SIGMA=0.05)",
                },
                "forbidden_tags": {
                    "ISYM=2": "Symmetry constraints break MD ergodicity and cause crashes!",
                    "ISIF=3 with MDALGO=2": "Nose-Hoover (MDALGO=2) does NOT support NpT! Use MDALGO=3 (Langevin + Parrinello-Rahman) for NpT!",
                    "POTIM>=2.0 with H atoms": "Causes energy blow-up and broken O-H / C-H bonds!",
                },
                "exit_criteria": "Monitor T, total energy drift (OSZICAR), and radial distribution / MSD from XDATCAR/vasprun.xml.",
                "notes": "For long timescales (ns) or large cells, switch to VASP MLFF on-the-fly training (vasp_mlff_onthefly) or export AIMD frames to train MACE!",
            }
        ],
    },
    {
        "workflow_id": "vasp_mlff_onthefly",
        "domain": "aimd_mlff_mace",
        "title": "VASP On-the-Fly Machine Learning Force Field (MLFF: Train -> Refit -> Run)",
        "summary": "Complete three-stage VASP 6.3-6.5 MLFF pipeline: on-the-fly Bayesian active learning during MD, fast force-field refitting (ML_MODE=refit), and pure ML production MD (ML_MODE=run).",
        "prerequisites": "Requires VASP >= 6.3 (VASP 6.4+ strongly recommended for clean `ML_MODE` meta-tag and fast `refit` / `run` kernels!).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: On-the-Fly Active-Learning Training (ML_MODE=train)",
                "vasp_binary": "vasp_std (or vasp_gam; VASP >= 6.3, ideally >= 6.4)",
                "carry_over_files": "Supercell POSCAR (if continuing previous training, copy ML_ABN -> ML_AB and set ML_MODE=train with ML_ISTART=1).",
                "kpoints_guidance": "Production DFT k-mesh matching your target accuracy (EVERY DFT call during active learning must have consistent ENCUT/PREC/k-mesh!).",
                "required_tags": {
                    "ML_LMLFF": ".TRUE. (enables VASP MLFF)",
                    "ML_MODE": "train (VASP 6.4+ meta-tag; equivalent to ML_ISTART=0 from scratch or 1 continuing ML_AB)",
                    "IBRION": "0 (MD)",
                    "MDALGO": "3 (Langevin NVT/NpT) or 2 (Nose-Hoover)",
                    "NSW": "5000-20000",
                    "POTIM": "0.5-1.5 (fs; <=0.5-1.0 with H)",
                    "TEBEG": "Start T (e.g. 300 K; ramp TEEND ~ 1.2-1.5x target T for broader phase-space sampling!)",
                    "TEEND": "End T (e.g. 500-800 K for training robustness)",
                    "ISYM": "0",
                    "PREC": "Accurate",
                    "ENCUT": "Production cutoff (>=1.3*ENMAX if NpT ISIF=3!)",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {
                    "ML_MB": "2000-4000 (max local reference configs per species; increase if memory allows)",
                    "ML_MCONF": "1500-3000 (max training structures)",
                    "ML_RCUT1": "8.0 (radial descriptor cutoff in Å; default 8.0)",
                    "ML_RCUT2": "5.0 (angular descriptor cutoff in Å; default 5.0)",
                    "ML_WTIFOR": "1.0 (force weight; increase to 2-10 if forces need extra weight)",
                    "ML_WTSIF": "1.0 (stress weight; important for NpT/elastic properties)",
                    "ML_WTOTEN": "1.0 (energy weight)",
                    "ML_OUTBLOCK": "1 (frequency of trajectory output)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {
                    "Changing ENCUT/POTCAR/k-mesh when merging ML_AB": "Inconsistent DFT reference energies/forces corrupt the Bayesian regression!",
                    "ISYM=2": "Must be 0 for MD/MLFF!",
                },
                "exit_criteria": "Check ML_LOGFILE: Bayesian error (BEEF) stabilizes below threshold (ML_CTIFOR), DFT call rate drops to <1%, and RMSE on forces < 0.05-0.10 eV/Å. Output is ML_ABN.",
                "notes": "You can also convert VASP ML_ABN / vasprun.xml DFT configurations directly into extxyz to train/fine-tune an equivariant MACE model!",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Refit Fast Production Force Field (ML_MODE=refit)",
                "vasp_binary": "vasp_std (VASP 6.4+)",
                "carry_over_files": "cp ML_ABN ML_AB; keep POSCAR/POTCAR.",
                "kpoints_guidance": "Minimal (no DFT calls are executed during refit!).",
                "required_tags": {
                    "ML_LMLFF": ".TRUE.",
                    "ML_MODE": "refit (builds fast-execution ML_FFN without uncertainty arrays — 10-50x faster in Stage 3!)",
                },
                "recommended_tags": {
                    "ML_LFAST": ".TRUE. (enabled automatically by ML_MODE=refit in VASP 6.4+)",
                    "ML_WTIFOR": "1.0",
                    "ML_WTSIF": "1.0",
                    "ML_WTOTEN": "1.0",
                },
                "forbidden_tags": {"Forgetting cp ML_ABN ML_AB": "VASP reads ML_AB (NOT ML_ABN)!"},
                "exit_criteria": "Generates fast ML_FFN file in seconds-to-minutes; check RMSE summary in ML_LOGFILE.",
                "notes": "Use ML_MODE=refitbayesian instead if you still want Bayesian error estimates during ML_MODE=run.",
            },
            {
                "stage_order": 3,
                "stage_name": "Stage 3: Pure MLFF Production MD / Relaxation (ML_MODE=run)",
                "vasp_binary": "vasp_std (VASP 6.4+)",
                "carry_over_files": "cp ML_FFN ML_FF; large production supercell POSCAR + POTCAR.",
                "kpoints_guidance": "Gamma-only (ignored for ML forces, no DFT executed).",
                "required_tags": {
                    "ML_LMLFF": ".TRUE.",
                    "ML_MODE": "run (equivalent to ML_ISTART=2; zero DFT calls!)",
                    "IBRION": "0 (MD) or 2 (MLFF ionic relaxation)",
                    "NSW": "100000+ (nanosecond-scale MD)",
                    "POTIM": "0.5-1.0",
                    "MDALGO": "3 (or 2)",
                    "TEBEG": "Production T",
                    "TEEND": "Production T",
                    "ISYM": "0",
                },
                "recommended_tags": {
                    "ML_OUTBLOCK": "50 or 100 (reduces huge XDATCAR/OUTCAR disk I/O during 100k+ steps!)",
                    "ML_OUTPUT_MODE": "0 (suppresses redundant outputs)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {"Forgetting cp ML_FFN ML_FF": "VASP reads ML_FF (NOT ML_FFN)!"},
                "exit_criteria": "Nanosecond production trajectory; periodically validate sampled snapshots with single-point DFT!",
                "notes": "If your refit used ML_MODE=refitbayesian, monitor BEEF in ML_LOGFILE to detect out-of-distribution configurations.",
            },
        ],
    },
    {
        "workflow_id": "vasp_to_mace_finetuning",
        "domain": "aimd_mlff_mace",
        "title": "VASP Dataset Generation -> MACE Fine-Tuning (Multi-Head Replay / From Scratch)",
        "summary": "End-to-end active-learning loop: generate strictly consistent VASP DFT labels, convert vasprun.xml/OUTCAR to extxyz with exact E0s, and fine-tune MACE-MP/MPA foundation models without catastrophic forgetting.",
        "prerequisites": "EVERY VASP training frame MUST use the exact same ENCUT, PREC, POTCAR, XC/IVDW, LASPH, and consistent k-point spacing (e.g. KSPACING=0.20-0.25) so energies/forces/stresses lie on a single smooth PES!",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Consistent VASP Single-Point Labeling of Sampled Structures",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Diverse POSCAR snapshots (rattled minima, AIMD/MACE-MD frames, surfaces, transition states).",
                "kpoints_guidance": "Use KSPACING=0.20-0.25 with KGAMMA=.TRUE. (automatically keeps k-density consistent across varying cell sizes!).",
                "required_tags": {
                    "NSW": "0",
                    "IBRION": "-1",
                    "PREC": "Accurate",
                    "ENCUT": "Fixed across ALL cells (e.g. 520 eV)",
                    "LREAL": ".FALSE. (MANDATORY — LREAL=Auto causes discontinuous PES across cell sizes!)",
                    "EDIFF": "1E-6 (or 1E-7 for clean force labels)",
                    "ISYM": "0",
                    "LASPH": ".TRUE.",
                },
                "recommended_tags": {
                    "KSPACING": "0.22 (consistent reciprocal density across supercells)",
                    "KGAMMA": ".TRUE.",
                    "ISMEAR": "0 (SIGMA=0.05) or 1 (metals)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                },
                "forbidden_tags": {
                    "LREAL=Auto": "Breaks energy/force consistency between small and large training cells!",
                    "Varying ENCUT or POTCAR": "Creates unlearnable energy offsets between structures!",
                },
                "exit_criteria": "All frames converged electronically; also run isolated single-atom VASP boxes (15x16x17 Å, ISPIN=2, ISMEAR=0, SIGMA=0.01, Gamma-only) with identical ENCUT/XC to compute exact isolated-atom E0s!",
                "notes": "Extract frames with `ase.io.read('vasprun.xml', index=':')` — rename info['REF_energy'], arrays['REF_forces'], info['REF_stress'] (note: VASP stress in ASE is eV/Å^3, Voigt 6-component or 3x3; MACE expects standard ASE stress sign convention!).",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: MACE Fine-Tuning (Multi-Head Replay Recommended)",
                "vasp_binary": "mace_run_train (GPU)",
                "carry_over_files": "train.xyz, valid.xyz (extxyz with REF_energy, REF_forces, REF_stress) + optional isolated-atom E0s.",
                "kpoints_guidance": "N/A (MACE training)",
                "required_tags": {
                    "--foundation_model": "medium-mpa-0 (or mace-omat-0 / medium-0b3)",
                    "--multiheads_finetuning": "True (prevents catastrophic forgetting by replaying foundation MPtrj head alongside your VASP DFT head!)",
                    "--train_file": "train.xyz",
                    "--valid_file": "valid.xyz",
                    "--energy_key": "REF_energy (avoid colliding with ASE 'energy' key!)",
                    "--forces_key": "REF_forces",
                    "--stress_key": "REF_stress (if periodic cells included)",
                    "--E0s": "average or isolated-atom JSON dict matching your exact VASP XC/POTCAR",
                },
                "recommended_tags": {
                    "--lr": "0.001 (lower LR for fine-tuning than 0.01 from-scratch)",
                    "--forces_weight": "100.0",
                    "--energy_weight": "1.0",
                    "--stress_weight": "10.0",
                    "--ema": "True",
                    "--ema_decay": "0.99",
                    "--default_dtype": "float64 (or float32 for speed, float64 for best force accuracy)",
                    "--device": "cuda",
                },
                "forbidden_tags": {
                    "Mixing PBE and PBE+U/r2SCAN in same head": "Use separate heads or strictly identical VASP functional settings!",
                    "Using key name 'energy'/'forces' in extxyz": "ASE overwrites 'energy'/'forces' with SinglePointCalculator on read/write — always prefix with REF_!",
                },
                "exit_criteria": "Validation force RMSE < 15-30 meV/Å and energy RMSE < 2-5 meV/atom; run 2-3 active-learning rounds on MACE-MD high-uncertainty frames (committee disagreement).",
                "notes": "When using a multi-head fine-tuned model in ASE, specify `head='default'` (your fine-tuned VASP head name) in `MACECalculator(model_paths=..., head=...)`!",
            },
        ],
    },
    # =========================================================================
    # DOMAIN 5: DEFECTS, PHONONS & SPECTROSCOPY
    # =========================================================================
    {
        "workflow_id": "charged_point_defect",
        "domain": "defects_phonons_spectroscopy",
        "title": "Charged Point Defect in Semiconductors/Insulators (Freysoldt FNV Ready)",
        "summary": "Supercell charged defect relaxation & static reference aligned for finite-size electrostatic correction (FNV / Kumagai-Oba).",
        "prerequisites": "Build a large roughly cubic supercell (>= 10-12 Å in every direction, >= 64-200 atoms) from the relaxed bulk cell (DO NOT relax the defect supercell lattice!). Compute pristine bulk static dielectric tensor (LEPSILON=.TRUE.) for FNV correction.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Pristine Host Supercell Reference (Identical Cell & Mesh)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Pristine host supercell POSCAR.",
                "kpoints_guidance": "Gamma-centered 2x2x2 (or denser; MUST match defect supercell exactly!).",
                "required_tags": {
                    "NSW": "0",
                    "IBRION": "-1",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                    "LVHAR": ".TRUE. (writes electrostatic LOCPOT for FNV potential alignment!)",
                },
                "recommended_tags": {"ISPIN": "2", "LASPH": ".TRUE.", "ISMEAR": "0", "SIGMA": "0.05"},
                "forbidden_tags": {"LVTOT=.TRUE. instead of LVHAR=.TRUE.": "LVTOT includes V_xc; FNV alignment requires electrostatic potential only (LVHAR=.TRUE.)!"},
                "exit_criteria": "Pristine total energy, VBM eigenvalue, and LOCPOT.",
                "notes": "Also compute host dielectric constant separately (LEPSILON=.TRUE. + IBRION=8 for electronic + ionic epsilon_0).",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2: Charged Defect Ionic Relaxation (Fixed Cell, ISIF=2)",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Defect supercell POSCAR (rattle nearest-neighbor atoms by ~0.05-0.1 Å to break Jahn-Teller symmetry!).",
                "kpoints_guidance": "Exact same k-mesh as Stage 1.",
                "required_tags": {
                    "NELECT": "NELECT_neutral - q (e.g. for +2 charge state, REMOVE 2 electrons: NELECT = NELECT_neutral - 2!)",
                    "ISIF": "2 (NEVER ISIF=3 for a defect supercell!)",
                    "IBRION": "2",
                    "NSW": "150",
                    "ISPIN": "2 (defects frequently have unpaired spins!)",
                    "ISYM": "0 (allows Jahn-Teller distortion!)",
                    "ISMEAR": "0",
                    "SIGMA": "0.05",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                    "EDIFFG": "-0.02",
                    "LVHAR": ".TRUE. (needed for FNV alignment)",
                },
                "recommended_tags": {"LASPH": ".TRUE.", "ALGO": "Normal or All", "NUPDOWN": "Test spin states if ambiguous"},
                "forbidden_tags": {
                    "ISIF=3": "Changing cell volume breaks finite-size defect formation energy formalism!",
                    "IDIPOL/LDIPOL": "Do NOT mix VASP dipole/monopole corrections with FNV/Kumagai post-processing (double-counting!).",
                },
                "exit_criteria": "Forces < 0.02 eV/Å; apply FNV or Kumagai-Oba correction (e.g. doped / pymatgen) using pristine & defect LOCPOT / OUTCAR electrostatic potentials.",
                "notes": "Watch NELECT sign carefully: positive defect charge q=+1 means 1 FEWER electron (NELECT = N_0 - 1).",
            },
        ],
    },
    {
        "workflow_id": "phonons_dfpt_fd",
        "domain": "defects_phonons_spectroscopy",
        "title": "Phonons & Born Effective Charges (DFPT IBRION=8 or Finite Displacements)",
        "summary": "Authoritative setup for crystal phonon dispersions (DFPT IBRION=8 or Phonopy finite displacements) and LO-TO splitting via LEPSILON=.TRUE..",
        "prerequisites": "Start from an ultra-tightly relaxed primitive cell (EDIFF=1E-8, EDIFFG=-1E-3 eV/Å, ISIF=3 with ENCUT >= 1.3*ENMAX and zero Pulay stress!).",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Stage 1: Ultra-Tight Primitive Cell Relaxation",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Primitive bulk POSCAR.",
                "kpoints_guidance": "Dense Gamma-centered k-mesh.",
                "required_tags": {
                    "ISIF": "3",
                    "IBRION": "2",
                    "ENCUT": ">= 1.3 * max(ENMAX)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "ADDGRID": ".TRUE.",
                    "EDIFF": "1E-8",
                    "EDIFFG": "-0.001",
                },
                "recommended_tags": {"LASPH": ".TRUE."},
                "forbidden_tags": {"LREAL=Auto": "Destroys acoustic sum rule and causes imaginary acoustic modes!"},
                "exit_criteria": "Forces < 0.001 eV/Å, external stress < 0.1 kB.",
                "notes": "Re-run once from CONTCAR to ensure zero Pulay stress.",
            },
            {
                "stage_order": 2,
                "stage_name": "Stage 2A: Supercell DFPT (IBRION=8) OR Finite-Displacement Force Runs",
                "vasp_binary": "vasp_std",
                "carry_over_files": "2x2x2 or 3x3x3 supercell POSCAR (from relaxed primitive cell).",
                "kpoints_guidance": "Folded Gamma-centered k-mesh matching primitive density.",
                "required_tags": {
                    "IBRION": "8 (DFPT with symmetry — OR NSW=0, IBRION=-1 for each Phonopy displaced supercell)",
                    "NSW": "1 (for IBRION=8; 0 for Phonopy single-point displacements)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE. (STRICTLY MANDATORY!)",
                    "ADDGRID": ".TRUE.",
                    "EDIFF": "1E-8",
                    "LASPH": ".TRUE.",
                },
                "recommended_tags": {
                    "LEPSILON": ".TRUE. (on primitive cell separately for Born effective charges & dielectric tensor for LO-TO splitting!)",
                    "LWAVE": ".FALSE.",
                    "LCHARG": ".FALSE.",
                    "ISMEAR": "0 (SIGMA=0.05) or -5 (if insulating)",
                },
                "forbidden_tags": {
                    "LREAL=Auto": "Causes severe imaginary acoustic branches!",
                    "NPAR!=number_of_cores / NCORE>1 with IBRION=8 (older VASP)": "VASP DFPT (IBRION=8) is incompatible with NPAR/NCORE parallelization over bands in many builds — omit NCORE/NPAR (use KPAR instead)!",
                },
                "exit_criteria": "Check acoustic modes at Gamma -> 0 THz; extract force constants from vasprun.xml.",
                "notes": "For polar semiconductors/oxides, always compute Born effective charges (LEPSILON=.TRUE., IBRION=-1/8 on the primitive cell) to include non-analytical LO-TO correction.",
            },
        ],
    },
    {
        "workflow_id": "bader_charge_elf",
        "domain": "defects_phonons_spectroscopy",
        "title": "Bader Charge Analysis & Electron Localization Function (LAECHG / LELF)",
        "summary": "All-electron charge density reconstruction (AECCAR0 + AECCAR2) on a fine FFT grid for accurate Henkelman Bader partitioning and ELF visualization.",
        "prerequisites": "Start from a converged relaxed POSCAR. Requires Henkelman `chgsum.pl` + `bader` utility for post-processing.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Static Fine-Grid All-Electron Charge + ELF Run",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Converged POSCAR.",
                "kpoints_guidance": "Production Gamma-centered k-mesh.",
                "required_tags": {
                    "NSW": "0",
                    "IBRION": "-1",
                    "LAECHG": ".TRUE. (writes AECCAR0 core + AECCAR1 + AECCAR2 valence densities!)",
                    "LCHARG": ".TRUE. (writes CHGCAR)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                    "NGXF/NGYF/NGZF": "Increase ~1.5-2x above default fine FFT grid to converge core-charge integration!",
                },
                "recommended_tags": {
                    "LELF": ".TRUE. (writes ELFCAR; NOTE: requires NPAR=number_of_cores / omit NCORE in older VASP, works with NCORE=1!)",
                    "LASPH": ".TRUE.",
                    "LWAVE": ".FALSE.",
                },
                "forbidden_tags": {
                    "NCORE>1 with LELF=.TRUE.": "VASP disables or crashes on LELF=.TRUE. when NCORE > 1 (set NCORE=1 or run LELF separately)!",
                    "Running bader on CHGCAR alone without AECCAR0+AECCAR2": "Pseudopotential CHGCAR lacks core maxima, causing catastrophic Bader partitioning errors!",
                },
                "exit_criteria": "Sum core+valence via `chgsum.pl AECCAR0 AECCAR2` -> `bader CHGCAR -ref CHGCAR_sum`; verify total integrated electrons matches NELECT within <0.01 e (if not, increase NGXF/NGYF/NGZF!).",
                "notes": "Wait: check `OUTCAR` for default NGXF/NGYF/NGZF first, then double them in INCAR if Bader electron sum deviates from NELECT.",
            }
        ],
    },
    {
        "workflow_id": "work_function_locpot",
        "domain": "defects_phonons_spectroscopy",
        "title": "Surface Work Function & Planar-Averaged Electrostatic Potential (LVHAR)",
        "summary": "Accurate electrostatic vacuum level extraction using LVHAR=.TRUE. (NOT LVTOT!) with dipole correction on asymmetric slabs.",
        "prerequisites": "Relaxed slab POSCAR with >= 15-20 Å vacuum along z.",
        "stages": [
            {
                "stage_order": 1,
                "stage_name": "Static Electrostatic Potential (LOCPOT) Calculation",
                "vasp_binary": "vasp_std",
                "carry_over_files": "Relaxed slab POSCAR.",
                "kpoints_guidance": "Dense 2D Gamma-centered MxNx1 k-mesh (Fermi level convergence is critical for work function!).",
                "required_tags": {
                    "NSW": "0",
                    "IBRION": "-1",
                    "LVHAR": ".TRUE. (writes ionic + Hartree electrostatic potential ONLY to LOCPOT — MANDATORY!)",
                    "IDIPOL": "3 (z-normal slab)",
                    "LDIPOL": ".TRUE. (separates top and bottom surface vacuum levels for asymmetric slabs!)",
                    "PREC": "Accurate",
                    "LREAL": ".FALSE.",
                    "EDIFF": "1E-6",
                },
                "recommended_tags": {"DIPOL": "Slab center of mass in fractional coordinates", "LASPH": ".TRUE.", "LWAVE": ".FALSE.", "LCHARG": ".FALSE."},
                "forbidden_tags": {
                    "LVTOT=.TRUE. instead of LVHAR=.TRUE.": "LVTOT includes exchange-correlation potential V_xc, which converges very slowly in vacuum and contaminates the vacuum level!",
                },
                "exit_criteria": "Plot xy-averaged LOCPOT(z); verify flat vacuum plateau (slope = 0); Work function Phi = V_vacuum - E_Fermi.",
                "notes": "With LDIPOL=.TRUE. on an asymmetric slab, you will see a sharp dipole step in the middle of the vacuum — read V_vacuum on the plateau facing the specific surface side of interest!",
            }
        ],
    },
]


# Curated high-signal documentation guides for SQLite FTS5 search
CURATED_DOCS_FTS: list[tuple[str, str, str, str]] = [
    (
        "vasp",
        "VASP SCF Convergence Troubleshooting Playbook",
        "Electronic Convergence",
        """When VASP electronic SCF oscillates or fails to converge (NELM reached):
1. Switch ALGO: ALGO=Fast (Davidson + RMM-DIIS) is aggressive and often fails on transition-metal oxides, slabs with adsorbates, hybrids, or magnetic systems. Switch to `ALGO = Normal` (blocked Davidson) or `ALGO = All` (conjugate gradient, very robust; tune `TIME = 0.4` or `0.2`) or `ALGO = Damped`.
2. Charge-sloshing in slabs / large cells / metals: Reduce linear mixing `AMIX = 0.2`, `BMIX = 0.0001` (Kerker damping off/minimal for slabs/molecules), and for spin-polarized systems `AMIX_MAG = 0.8`, `BMIX_MAG = 0.0001`, plus `MAXMIX = 40` (or `-45`).
3. Smearing mismatch: Never use `ISMEAR = -5` for molecules/slabs or relaxations. For metals use `ISMEAR = 1` (`SIGMA = 0.1-0.2`); for semiconductors/insulators/molecules use `ISMEAR = 0` (`SIGMA = 0.05` or `0.01`). Check `entropy T*S` in OUTCAR (< 1 meV/atom).
4. `EDDDAV: Call to ZHEGV failed` / `ZBRENT: fatal error`: Often caused by overlapping atoms in POSCAR, too large `POTIM`, or `ALGO=Fast`. Check interatomic distances, switch `ALGO = Normal`, reduce `POTIM = 0.1-0.2`, or restart from CONTCAR with `IBRION = 2`.
5. Pre-converge in stages: For `LDIPOL = .TRUE.`, `LSOL = .TRUE.`, `LHFCALC = .TRUE.`, or `METAGGA = R2SCAN`, converge a clean PBE vacuum `WAVECAR` first (`LWAVE = .TRUE.`) and restart with `ISTART = 1`.""",
    ),
    (
        "vasp",
        "VASP Parallelization Accuracy & Speed Guide (NCORE, NPAR, KPAR)",
        "Parallelization",
        """VASP parallelization tags do NOT change physics (except rare incompatibilities) but strongly affect performance and crashes:
- `KPAR`: Parallelizes over k-points (most efficient scaling!). Set `KPAR` to a divisor of both total MPI ranks AND irreducible k-points (e.g., `KPAR = 2` or `4`).
- `NCORE`: Number of MPI ranks working on a single orbital (preferred over legacy `NPAR`; `NPAR = N_ranks / (KPAR * NCORE)`). Set `NCORE = 4` to `16` on CPUs (typically cores per socket or NUMA domain; `NCORE = 1` on GPUs / OpenACC!).
- NEVER set both `NCORE` and `NPAR` simultaneously!
- Critical incompatibilities:
  * `IBRION = 8` (DFPT) and `LEPSILON = .TRUE.` / `LRPA = .TRUE.` / `LELF = .TRUE.`: Incompatible with `NCORE > 1` in many VASP builds -> set `NCORE = 1` (omit `NCORE`/`NPAR`, keep `KPAR`).
  * `IMAGES > 0` (NEB/CI-NEB): Total MPI ranks MUST be an exact multiple of `IMAGES`.""",
    ),
    (
        "vasp",
        "VASP 6.4 / 6.5 vs VASP 5.4.4 Key Differences & Breaking Changes",
        "Version Compatibility",
        """Key INCAR and feature differences between VASP 5.4.4 and VASP 6.4/6.5:
- **Machine Learning Force Fields (`ML_*`)**: Introduced in VASP 6.3; unified `ML_MODE = train | refit | refitbayesian | run | select` and fast kernel `ML_LFAST` added in VASP 6.4+. Completely absent in VASP 5.4.4.
- **Meta-GGAs (`METAGGA = R2SCAN`)**: Added in VASP 6.2+; `R2SCAN` replaces numerically noisy `SCAN`.
- **DFT-D4 (`IVDW = 13`)**: Added in VASP 6.4+ (requires libdftd4 compiled in).
- **Fermi Energy (`EFERMI = MIDGAP`)**: Added in VASP 6.4+ to cleanly place Fermi level at mid-gap for insulators/semiconductors.
- **HDF5 output (`LH5 = .TRUE.`)**: Native `vaspout.h5` output introduced in VASP 6.3/6.4+.
- **Phonon dispersion (`LPHON_DISPERSION`, `PHON_NSTRUCT`)**: VASP 6.4+ native electron-phonon/phonon tooling.
- **Updated PAW Recommendations (`potpaw.64`)**: VASP Wiki updated recommended PBE potentials to include semicore states for `Be_sv`, `Mg_pv`, `Fe_pv`, `Co_pv`, `Ni_pv`, `Cu_pv`, `Re_pv`, `Os_pv`, and trivalent `Eu_3`, `Yb_3`.""",
    ),
    (
        "ase",
        "ASE Vasp Calculator Authoritative Guide & Common Pitfalls",
        "ASE-VASP Interface",
        """How `ase.calculators.vasp.Vasp` translates Python keyword arguments to VASP INCAR/KPOINTS/POTCAR:
- All standard INCAR tags are passed as **lowercase** kwargs: `encut=520`, `ismear=0`, `sigma=0.05`, `ediff=1e-6`, `ibrion=2`, `isif=2`, `nsw=100`, `prec='Accurate'`, `lreal='Auto'` or `lreal=False`.
- **Special ASE kwargs (NOT raw INCAR tags!):**
  * `xc='PBE'` (or `'RPBE'`, `'PBEsol'`, `'SCAN'`, `'HSE06'`, `'optB86b-vdW'`): Automatically sets `GGA`/`METAGGA`/`LHFCALC`/`LUSE_VDW` AND chooses `potpaw_PBE` vs `potpaw_LDA`. Do NOT simultaneously pass conflicting `gga=...` unless intentional!
  * `setups='recommended'` (or `'minimal'` or dict `{'Fe': '_pv', 'O': ''}`): Selects PAW POTCAR variants from `$VASP_PP_PATH`. Always verify `setups` against the latest VASP Wiki `potpaw.64` recommendations!
  * `pp_version`: Selects versioned POTCAR directory (`potpaw_PBE.64` vs `potpaw_PBE.54`, also via `$VASP_PP_VERSION` in ASE 3.30+).
  * `kpts=(4, 4, 1)` + `gamma=True`: Generates KPOINTS file (do NOT also set `kspacing` unless `kpts=None`!).
  * `ldau_luj={'Fe': {'L': 2, 'U': 5.3, 'J': 0.0}}`: Automatically builds `LDAUL`, `LDAUU`, `LDAUJ` in exact POTCAR species order!
  * `lreal`: Pass Python `False` for `LREAL = .FALSE.`, or string `'Auto'` for `LREAL = Auto` (NEVER pass `lreal=True` when you meant `'Auto'`!).
  * `command`: Override VASP executable (`'mpirun -np 16 vasp_std'`, or `vasp_gam` / `vasp_ncl`).
  * `txt='vasp.out'`: Redirects VASP stdout.
- **ASE VTST check (ASE 3.30+):** Passing `ichain > 0` automatically sets `ibrion=3`, `potim=0.0`, warns if `iopt` is unset, and raises `RuntimeError` if `ediffg` is not negative!""",
    ),
    (
        "vtst",
        "Henkelman VTST Tools Complete INCAR & Script Reference",
        "Transition State Tools",
        """Henkelman VTST (Transition State Tools for VASP) adds force-based optimizers (`IOPT`), Climbing-Image NEB (`ICHAIN=0, LCLIMB=.TRUE.`), Solid-State NEB (`LNEBCELL=.TRUE.`), Dynamical Matrix (`ICHAIN=1`), Dimer (`ICHAIN=2`), and Lanczos (`ICHAIN=3`).
**Golden Rules for VTST Accuracy:**
1. Whenever `IOPT > 0`, you MUST set `IBRION = 3` and `POTIM = 0` so VASP does not apply its own integrator on top of VTST!
2. `EDIFFG` MUST be negative (force criterion in eV/Å, e.g. `-0.03` or `-0.01`), NEVER positive!
3. Choose `IOPT` wisely: `IOPT=7` (FIRE) or `IOPT=3` (Quick-Min) for rough initial bands/high forces; `IOPT=1` (LBFGS) for smooth NEB refinement; `IOPT=2` (force-based CG) for Dimer/Lanczos near saddle points; `IOPT=8` for ML-PYAMFF surrogate optimization.
4. For Dimer (`ICHAIN=2`) and Lanczos (`ICHAIN=3`), set tight `EDIFF = 1E-7` or `1E-8` and `LREAL = .FALSE.` because finite-difference curvature evaluations (`DDR = 0.005` Å, `SDR = 0.001` Å) are highly sensitive to electronic noise.
5. On Dimer restart: ALWAYS copy `CENTCAR -> POSCAR` and `NEWMODECAR -> MODECAR`.""",
    ),
    (
        "vaspsol",
        "VASPsol vs VASPsol++ Parameter Comparison & Electrostatic Alignment",
        "Implicit Solvation",
        """Classic **VASPsol** (`henniggroup/VASPsol` master) vs **Nonlinear VASPsol** (`NLN_KAPPA_R2C535`) vs **VASPsol++** (`ISOL=2`):
- **Classic VASPsol (Linear PCM + Linearized Poisson-Boltzmann):**
  `LSOL = .TRUE.`, `EB_K = 78.4` (water dielectric), `NC_K = 0.0025`, `SIGMA_K = 0.6`, `TAU = 5.25E-4` (surface tension eV/Å^2), `LAMBDA_D_K = 3.04` (Debye length in Å for 1M 1:1 electrolyte at 298 K; omit/0 for pure solvent).
- **VASPsol++ (Nonlocal/Nonlinear Electrolyte, `ISOL = 2`):**
  `LSOL = .TRUE.`, `ISOL = 2`, `C_MOLAR = 1.0` (mol/L), `R_ION = 4.0` (Å, MUST specify explicitly!), `EPS_BULK = 78.4` (or `EB_K`), `R_SOLV = 1.40`, `NC_K = 0.015`, `TAU = 8.79E-4`, `LNLION = .TRUE.`, `ZION = 1.0`.
- **Nonlinear VASPsol (`NLN_KAPPA_R2C535` branch):**
  `LSOL = .TRUE.`, `LNLSOL = .TRUE.`, `NSOL_K = 55.35`, `EINFTY_K = 1.78`, `P0_K = 2.3892`, `NION_COUNT_K = 2`, `NION_K = 1 1`, `ZION_K = 1 -1`, `RION_K = 1.52 2.26`.
- **Critical Accuracy Rules:**
  1. Always converge vacuum first (`LWAVE = .TRUE.`) and restart solvation with `ISTART = 1`.
  2. Always use `PREC = Accurate` and high `ENCUT` (>=450-500 eV) so cavitation grids don't create force noise.
  3. Never leave `LRHOB = .TRUE.` on during relaxation (writes `RHOB` every single SCF iteration!).
  4. Apply `FERMI_SHIFT` alignment to `E_F` and `Q * FERMI_SHIFT` energy correction for net-charged cells!""",
    ),
    (
        "mace",
        "VASP to MACE Training, Fine-Tuning & Unit/E0 Alignment Guide",
        "VASP-MACE Bridge",
        """Best practices for converting VASP calculations into MACE training/fine-tuning datasets and combining MACE with VASP:
1. **Strict VASP DFT Consistency:** Every VASP frame in a MACE training head MUST share identical `ENCUT`, `PREC=Accurate`, `LREAL=.FALSE.`, `POTCAR` set, `XC`/`IVDW`, `LASPH=.TRUE.`, and consistent k-point density (`KSPACING=0.20-0.25`, `KGAMMA=.TRUE.`).
2. **Converting VASP -> extxyz safely with ASE:**
   ```python
   from ase.io import read, write
   frames = read('vasprun.xml', index=':')  # or OUTCAR
   for atoms in frames:
       atoms.info['REF_energy'] = atoms.get_potential_energy()
       atoms.arrays['REF_forces'] = atoms.get_forces()
       atoms.info['REF_stress'] = atoms.get_stress(voigt=False)  # or voigt=True (eV/A^3)
       atoms.calc = None
   write('train.xyz', frames)
   ```
   Always rename keys to `REF_energy`, `REF_forces`, `REF_stress` and clear `atoms.calc = None` so ASE does not overwrite labels!
3. **E0s Alignment:** Compute isolated-atom VASP energies in a 15x16x17 Å box (`ISPIN=2`, `ISMEAR=0`, `SIGMA=0.01`, Gamma-only) with the EXACT same `ENCUT`/`POTCAR`/`XC`, or use `--E0s=average` when fine-tuning.
4. **Multi-Head Replay Fine-Tuning:** Prefer `--foundation_model="medium-mpa-0"` with `--multiheads_finetuning=True` and `--lr=0.001` so the fine-tuned model retains broad physical stability from MPtrj while reaching DFT accuracy (<15-25 meV/Å) on your specific VASP functional (e.g. RPBE-D3, r2SCAN, VASPsol).
5. **Precision Rule:** Always use `default_dtype='float64'` for MACE geometry relaxations, phonons, and NEB; `float32` (optionally with `enable_cueq=True`) is appropriate for long MD sampling.""",
    ),
]
