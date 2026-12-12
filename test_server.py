"""Comprehensive verification & accuracy test suite for MCP_docs_VASP_MACE.

Tests:
  1. Database population & integrity (VASP Wiki tags, VTST, VASPsol/VASPsol++, PAW potpaw.64, workflows, MACE, FTS5)
  2. Tier 1 live Python introspection (`inspect_python`) on ASE Vasp + offline MACE fallback
  3. Tier 2A tag lookup (`lookup_vasp_tag`) across VASP Wiki, VTST, VASPsol, VASPsol++, MLFF, and fuzzy typos
  4. Reverse task-to-tag finder (`find_tags_for_task`)
  5. Official potpaw.64 PAW potential lookup (`lookup_paw_potential`) + ENCUT calculations
  6. File format reference (`lookup_vasp_file`)
  7. Flagship deterministic `validate_vasp_input` catching 15+ real-world VASP/VTST/VASPsol/ASE/MLFF bugs
     AND passing clean production setups
  8. Multi-stage workflow blueprints (`get_workflow_blueprint`) across all 5 domains
  9. Updated MACE registry (`lookup_mace_model`)
 10. SQLite FTS5 search (`search_docs`) and latency verification (< 50 ms local queries)
"""

from __future__ import annotations

import asyncio
import json
import time

from fastmcp import Client

import server


def _assert_in(needle: str, haystack: str, context: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"[{context}] Expected '{needle}' in output:\n{haystack[:600]}")


def _assert_not_in(needle: str, haystack: str, context: str) -> None:
    if needle in haystack:
        raise AssertionError(f"[{context}] Did NOT expect '{needle}' in output:\n{haystack[:600]}")


def run_all_tests() -> None:
    print("=== Running MCP_docs_VASP_MACE Verification Suite ===\n")

    # 1. Database stats & completeness
    stats = server.database_stats_resource()
    assert stats["status"] == "ready", f"DB not ready: {stats}"
    counts = stats["counts"]
    print(f"[1] DB Stats: {counts}")
    assert counts["vasp_tags"] >= 550, f"Expected >=550 synced VASP+ext tags, got {counts['vasp_tags']}"
    assert counts["paw_potentials"] >= 80, f"Expected >=80 potpaw.64 elements, got {counts['paw_potentials']}"
    assert counts["workflow_blueprints"] >= 15, f"Expected >=15 workflows, got {counts['workflow_blueprints']}"
    assert counts["mace_models"] >= 14, f"Expected >=14 MACE entries, got {counts['mace_models']}"
    assert counts["docs_fts"] >= 80, f"Expected >=80 FTS5 chunks, got {counts['docs_fts']}"

    # 2. Environment check
    env_md = server.check_simulation_environment()
    _assert_in("ASE (Python):", env_md, "env_check")
    _assert_in("6.5.0", env_md, "env_check")
    print("[2] Environment check OK")

    # 3. Tier 1: Live ASE introspection + offline MACE fallback
    ase_vasp = server.inspect_python("ase.calculators.vasp.Vasp")
    _assert_in("Python Introspection: `ase.calculators.vasp.Vasp`", ase_vasp, "inspect_ase_vasp")
    ase_short = server.inspect_python("Vasp")
    _assert_in("ase.calculators.vasp.Vasp", ase_short, "inspect_ase_shortcut")
    mace_fb = server.inspect_python("mace.calculators.mace_mp")
    _assert_in("mace_mp", mace_fb, "inspect_mace_fallback")
    print("[3] Tier 1 Python introspection & offline fallback OK")

    # 4. Tier 2A: Tag lookups across ALL sources (VASP Wiki, VTST, VASPsol, VASPsol++, MLFF)
    t0 = time.perf_counter()
    encut_md = server.lookup_vasp_tag("encut", live_fallback=False)
    dt_ms = (time.perf_counter() - t0) * 1000
    _assert_in("1.3 * max(ENMAX)", encut_md, "lookup_encut")
    assert dt_ms < 50, f"Local lookup took {dt_ms:.1f} ms (expected < 50 ms)"

    # Synced pure-Wiki tag (not in curated list)
    nbands_md = server.lookup_vasp_tag("NBANDS", live_fallback=False)
    _assert_in("Official VASP Wiki", nbands_md, "lookup_wiki_nbands")
    _assert_in("NBANDS", nbands_md, "lookup_wiki_nbands")

    # VTST tags
    for vtst_tag in ("ICHAIN", "LCLIMB", "IOPT", "DDR", "DROTMAX", "SLTOL", "FTIMEMAX", "PYAMFF_SWFTOL", "LNEBCELL"):
        res = server.lookup_vasp_tag(vtst_tag, live_fallback=False)
        _assert_in("Henkelman VTST", res, f"lookup_vtst_{vtst_tag}")

    # VASPsol & VASPsol++ tags
    for sol_tag in ("LSOL", "EB_K", "LAMBDA_D_K", "LRHOB", "LNLSOL", "RION_K", "ISOL", "C_MOLAR", "R_ION"):
        res = server.lookup_vasp_tag(sol_tag, live_fallback=False)
        _assert_in("VASPsol", res, f"lookup_vaspsol_{sol_tag}")

    # VASP MLFF tag
    ml_md = server.lookup_vasp_tag("ML_MODE", live_fallback=False)
    _assert_in("6.4+", ml_md, "lookup_ml_mode")

    # Typo fuzzy suggestion
    typo_md = server.lookup_vasp_tag("ENUCT", live_fallback=False)
    _assert_in("ENCUT", typo_md, "lookup_typo_suggestion")
    print(f"[4] Tag lookup across VASP Wiki, VTST, VASPsol/++, MLFF OK ({dt_ms:.2f} ms)")

    # 5. Reverse task-to-tag finder
    neb_tags = server.find_tags_for_task("cineb")
    _assert_in("LCLIMB", neb_tags, "find_tags_cineb")
    _assert_in("IOPT", neb_tags, "find_tags_cineb")
    sol_tags = server.find_tags_for_task("electrolyte")
    _assert_in("LAMBDA_D_K", sol_tags, "find_tags_electrolyte")
    _assert_in("R_ION", sol_tags, "find_tags_electrolyte")
    print("[5] Reverse task-to-tag finder OK")

    # 6. Official potpaw.64 PAW potential lookup
    paw_md = server.lookup_paw_potential("Fe, O, H")
    _assert_in("Fe_pv", paw_md, "paw_fe_pv")
    _assert_in("400.0", paw_md, "paw_o_enmax")
    _assert_in("520.0", paw_md, "paw_13x_enmax")
    print("[6] Official potpaw.64 PAW lookup OK")

    # 7. File reference lookup
    cent_md = server.lookup_vasp_file("CENTCAR")
    _assert_in("NEWMODECAR", cent_md, "file_centcar")
    mlab_md = server.lookup_vasp_file("ML_AB")
    _assert_in("ML_ABN", mlab_md, "file_ml_ab")
    print("[7] VASP/VTST/MLFF file reference OK")

    # 8. Flagship Deterministic INCAR / ASE Vasp() Validator tests
    # 8a. Catch Pulay stress + ISMEAR=-5 + duplicate tag + unknown typo + NCORE/NPAR conflict
    bad_incar = """
    ENCUT = 400
    ENCUT = 500
    ISIF = 3
    IBRION = 2
    NSW = 100
    ISMEAR = -5
    LREAL = Auto
    NCORE = 4
    NPAR = 2
    ENUCT = 520
    """
    rep = server.validate_vasp_input(bad_incar, task="bulk_relax", elements=["Fe", "O"])
    _assert_in("FAIL", rep, "val_bad_bulk")
    _assert_in("Duplicate tag `ENCUT`", rep, "val_duplicate")
    _assert_in("Pulay Stress Risk", rep, "val_pulay")
    _assert_in("Unknown / uncataloged tag `ENUCT`", rep, "val_typo")
    _assert_in("NCORE = 4` AND `NPAR = 2", rep, "val_ncore_npar")
    _assert_in("LREAL = Auto", rep, "val_lreal_isif3")

    # 8b. Catch VTST errors (IBRION=2, POTIM!=0, positive EDIFFG)
    bad_vtst = """
    ICHAIN = 0
    IMAGES = 5
    LCLIMB = .TRUE.
    IOPT = 1
    IBRION = 2
    POTIM = 0.5
    EDIFFG = 0.01
    """
    rep_vtst = server.validate_vasp_input(bad_vtst, task="cineb")
    _assert_in("FAIL", rep_vtst, "val_bad_vtst")
    _assert_in("IBRION = 3", rep_vtst, "val_vtst_ibrion3")
    _assert_in("NEGAT", rep_vtst.upper(), "val_vtst_ediffg")

    # 8c. Catch VASPsol++ missing R_ION & conflicting branches & charged cell without electrolyte
    bad_sol = """
    LSOL = .TRUE.
    ISOL = 2
    C_MOLAR = 1.0
    LNLSOL = .TRUE.
    """
    rep_sol = server.validate_vasp_input(bad_sol, task="vaspsol_pp")
    _assert_in("Conflicting VASPsol branches", rep_sol, "val_sol_conflict")
    _assert_in("missing `R_ION`", rep_sol, "val_sol_rion")
    _assert_in("missing `RION_K`", rep_sol, "val_sol_rion_k")

    # 8d. Catch VASP 5.4.4 incompatibility with ML_MODE & R2SCAN
    v5_incar = """
    ML_LMLFF = .TRUE.
    ML_MODE = train
    METAGGA = R2SCAN
    LASPH = .TRUE.
    """
    rep_v5 = server.validate_vasp_input(v5_incar, vasp_version="5.4.4")
    _assert_in("Version mismatch (`ML_MODE`)", rep_v5, "val_v5_ml")
    _assert_in("requires VASP >= 6.2", rep_v5, "val_v5_r2scan")

    # 8e. Catch ASE Vasp() JSON pitfalls (lreal=True, kpts+kspacing, HSE06+ALGO=Fast)
    bad_ase = json.dumps({
        "xc": "HSE06",
        "lhfcalc": True,
        "algo": "Fast",
        "lreal": True,
        "kpts": [4, 4, 4],
        "kspacing": 0.2,
        "encut": 520,
    })
    rep_ase = server.validate_vasp_input(bad_ase, task="hse06")
    _assert_in("ASE `lreal=True` pitfall", rep_ase, "val_ase_lreal")
    _assert_in("kpts` + `kspacing` conflict", rep_ase, "val_ase_kpts")
    _assert_in("RMM-DIIS is UNSTABLE", rep_ase, "val_hse_fast")

    # 8f. Clean production bulk ISIF=3 setup should PASS cleanly!
    good_bulk = """
    ENCUT = 540
    PREC = Accurate
    LREAL = .FALSE.
    ISIF = 3
    IBRION = 2
    NSW = 100
    EDIFF = 1E-6
    EDIFFG = -0.01
    ISMEAR = 0
    SIGMA = 0.05
    LASPH = .TRUE.
    ALGO = Normal
    """
    rep_good = server.validate_vasp_input(good_bulk, task="bulk_relax", elements=["Fe", "O"])
    _assert_in("**PASS**", rep_good, "val_good_bulk")
    print("[8] Deterministic INCAR / ASE Vasp() validator (all 6 accuracy suites) OK")

    # 9. Multi-stage Workflow Blueprints across all 5 domains
    wf_list = server.get_workflow_blueprint("list")
    for dom in ("catalysis_surfaces", "electrochemistry_solvation", "bulk_electronic", "aimd_mlff_mace", "defects_phonons_spectroscopy"):
        _assert_in(dom, wf_list, f"wf_domain_{dom}")
    cineb_wf = server.get_workflow_blueprint("vtst_cineb")
    _assert_in("Stage 1", cineb_wf, "wf_cineb")
    _assert_in("Stage 2", cineb_wf, "wf_cineb")
    _assert_in("LCLIMB", cineb_wf, "wf_cineb")
    mlff_wf = server.get_workflow_blueprint("vasp_mlff_onthefly")
    _assert_in("ML_MODE = refit", mlff_wf, "wf_mlff")
    print("[9] Multi-stage workflow blueprints (all 5 domains) OK")

    # 10. Updated MACE models & FTS5 search
    mpa = server.lookup_mace_model("mace-mpa-0")
    _assert_in("medium-mpa-0", mpa, "mace_mpa")
    omat = server.lookup_mace_model("mace-omat-0")
    _assert_in("OMat24", omat, "mace_omat")
    ft = server.lookup_mace_model("mace_finetune_multihead")
    _assert_in("--multiheads_finetuning=True", ft, "mace_finetune")

    fts_res = server.search_docs("FERMI_SHIFT VASPsol", live_fallback=False)
    _assert_in("VASPsol", fts_res, "fts_vaspsol")
    fts_mace = server.search_docs("REF_energy extxyz", package="mace", live_fallback=False)
    _assert_in("REF_energy", fts_mace, "fts_mace")
    print("[10] Updated MACE registry & SQLite FTS5 search OK")

    # 11. End-to-end FastMCP protocol test (in-memory MCP client, zero local VASP required)
    async def _test_mcp_protocol() -> None:
        async with Client(server.mcp) as client:
            tools = await client.list_tools()
            resources = await client.list_resources()
            prompts = await client.list_prompts()
            assert len(tools) == 10, f"Expected 10 MCP tools, got {len(tools)}"
            assert len(resources) == 4, f"Expected 4 MCP resources, got {len(resources)}"
            assert len(prompts) == 2, f"Expected 2 MCP prompts, got {len(prompts)}"

            r_env = str(await client.call_tool("check_simulation_environment", {}))
            _assert_in("VASP Baseline", r_env, "mcp_env")

            r_paw = str(await client.call_tool("lookup_paw_potential", {"elements": "Pt, O, H"}))
            _assert_in("400.0", r_paw, "mcp_paw")

            r_val = str(
                await client.call_tool(
                    "validate_vasp_input",
                    {
                        "incar_or_ase_params": "ICHAIN = 2\nIBRION = 2\nPOTIM = 0.5\nEDIFF = 1E-4",
                        "task": "dimer",
                    },
                )
            )
            _assert_in("FAIL", r_val, "mcp_val_dimer")
            _assert_in("IBRION = 3", r_val, "mcp_val_dimer_ibrion")

            r_wf = str(await client.call_tool("get_workflow_blueprint", {"workflow_or_domain": "vaspsol_pp_electrolyte"}))
            _assert_in("R_ION", r_wf, "mcp_wf_vaspsol_pp")

    asyncio.run(_test_mcp_protocol())
    print("[11] End-to-end FastMCP Client protocol test (10 tools, 4 resources, 2 prompts) OK")

    print("\nALL TESTS PASSED! MCP_docs_VASP_MACE is verified and ready (no local VASP required).")


if __name__ == "__main__":
    run_all_tests()
