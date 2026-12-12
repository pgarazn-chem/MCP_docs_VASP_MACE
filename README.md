# `MCP_docs_VASP_MACE` — Accuracy-First FastMCP Server for VASP, MACE & ASE

An authoritative Model Context Protocol (MCP) server built with [FastMCP](https://gofastmcp.com/) designed to eliminate LLM hallucinations when authoring, iterating, and validating **VASP (6.4–6.5)**, **Henkelman VTST Tools**, **VASPsol / VASPsol++**, **VASP on-the-fly MLFF**, **MACE**, and **ASE** simulation workflows.

---

## Architecture: Hybrid Official Snapshot + Live VASP Wiki Fallback + Deterministic Validation

1. **Tier 1 — Live Python Introspection (`inspect_python`)**
   - Dynamically inspects `ase` (e.g., `ase.calculators.vasp.Vasp`, `ase.filters.FrechetCellFilter`, `ase.io.vasp`) and `mace` via Python `inspect`/`importlib`, with automatic offline fallback to the local MACE registry.
2. **Tier 2A — Authoritative VASP + Extensions Catalog (`lookup_vasp_tag`, `find_tags_for_task`, `lookup_paw_potential`, `lookup_vasp_file`)**
   - Pre-synced from the official VASP Wiki MediaWiki API (`vasp.at/wiki/api.php`) — parsing `{{TAGDEF}}`, `{{DEF}}`, `{{NB}}` warnings, and the official `potpaw.64` Recommended PAW Potentials table.
   - Layered with curated accuracy overlays and complete parameter tables for **all Henkelman VTST Tools** (CI-NEB, SS-NEB, Dimer, Lanczos, Dynamical Matrix, `IOPT=0..8` including FIRE & ML-PYAMFF), **VASPsol** (`master` + `NLN_KAPPA_R2C535`), **VASPsol++** (`ISOL=2`), and **VASP 6.3–6.5 MLFF**.
   - Automatic live VASP Wiki API fallback on cache miss (`live_fallback=True`), caching fetched pages locally.
3. **Tier 2B — Deterministic Accuracy Auditor & Multi-Stage Blueprints (`validate_vasp_input`, `get_workflow_blueprint`)**
   - **`validate_vasp_input`**: Parses raw `INCAR` blocks OR JSON dictionaries of ASE `Vasp(...)` kwargs; catches misspelled/hallucinated tags, duplicate INCAR lines, VASP 5.4.4 vs 6.4/6.5 incompatibilities, invalid enums, `ENMAX`/Pulay stress under-cutoffs (using `potpaw.64`), and 30+ cross-tag physics/VTST/VASPsol/MLFF/ASE conflicts.
   - **`get_workflow_blueprint`**: 23 complete multi-stage iteration blueprints across all 5 computational domains (catalysis/surfaces/VTST, electrochemistry/VASPsol/VASPsol++, bulk/magnetism/hybrids/r2SCAN, AIMD/VASP MLFF/MACE active learning, defects/phonons/Bader/work function).
4. **Tier 2C — Updated MACE Registry (`lookup_mace_model`)**
   - Covers `mace-mpa-0`, `mace-omat-0`, `mace-mp-0b3`, `mace-mp-0b2`, `mace-mp-0`, `mace-off24`, `mace-off23`, `mace_mp`, `MACECalculator`, `mace_run_train`, `mace_finetune_multihead`, `torch-dftd3`, and `cuequivariance`.
5. **Tier 3 — SQLite FTS5 Search (`search_docs`)**
   - BM25 full-text search across curated guides, workflow blueprints, and synced VASP Wiki How-To pages, with optional live VASP Wiki search fallback.

---

## Setup & Refreshing the VASP Wiki Snapshot

Managed with [`uv`](https://github.com/astral-sh/uv):

```powershell
# 1. Install dependencies (fastmcp, ase, packaging; mace-torch is optional)
uv sync

# (Optional) Include live MACE PyTorch inference dependencies
uv sync --extra mace

# 2. Seed schema, curated overlays, VTST, VASPsol/VASPsol++, workflows & MACE registry
uv run python seed_data.py

# 3. Sync all official VASP Wiki INCAR tags, potpaw.64 PAW tables & How-To guides
uv run python sync_vasp_wiki.py

# 4. Run the automated verification test suite
uv run python test_server.py
```

---

## MCP Client Configuration

Add `MCP_docs_VASP_MACE` to your MCP client settings (Antigravity, Claude Desktop, Cursor, etc.):

```json
{
  "mcpServers": {
    "vasp-mace-docs": {
      "command": "uv",
      "args": [
        "--directory",
        "c:/Users/User/Documents/MCP_Docs_ASE_VASP",
        "run",
        "server.py"
      ]
    }
  }
}
```
