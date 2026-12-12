"""Official VASP Wiki MediaWiki API sync and live-fetch module.

Fetches and parses authoritative documentation directly from https://www.vasp.at/wiki/api.php:
  1. All pages in Category:INCAR_tag (structured {{TAGDEF}}, {{DEF}}, {{NB}} warnings,
     related {{TAG}} references, version notes, and clean Markdown text).
  2. Official Recommended_pseudopotentials (potpaw.64 PBE standard & GW tables with ENMAX and valency).
  3. Key Category:Howto, Category:Input_files, and Category:Output_files guides into SQLite FTS5.

Also exposes `fetch_live_vasp_wiki_tag()` and `search_live_vasp_wiki()` for the server's
hybrid online fallback when a tag or topic is not yet in the local snapshot.

Usage:
    uv run python sync_vasp_wiki.py [--tags-only] [--limit N]
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).parent / "vasp_mace_docs.db"
VASP_WIKI_API = "https://www.vasp.at/wiki/api.php"
VASP_WIKI_BASE = "https://www.vasp.at/wiki/index.php/"
USER_AGENT = "MCP-Docs-VASP-MACE/0.1 (Scientific Documentation MCP; polite batched sync)"


# ---------------------------------------------------------------------------
# MediaWiki API HTTP helpers
# ---------------------------------------------------------------------------
def _api_get(params: dict[str, Any], timeout: float = 20.0, retries: int = 3) -> dict[str, Any]:
    """Perform a polite GET request against the VASP Wiki MediaWiki API."""
    query_params = {"format": "json", "formatversion": "2", **params}
    url = f"{VASP_WIKI_API}?{urllib.parse.urlencode(query_params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"VASP Wiki API request failed after {retries} attempts: {last_err}")


def fetch_category_members(category_title: str, limit: Optional[int] = None) -> list[str]:
    """Return all page titles belonging to a VASP Wiki category (namespace 0 only)."""
    titles: list[str] = []
    cmcontinue: Optional[str] = None

    while True:
        params: dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category_title,
            "cmnamespace": "0",
            "cmlimit": "500",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue

        data = _api_get(params)
        members = data.get("query", {}).get("categorymembers", [])
        for m in members:
            title = m.get("title", "").strip()
            if title:
                titles.append(title)
                if limit and len(titles) >= limit:
                    return titles[:limit]

        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break

    return titles


def fetch_pages_wikitext(titles: list[str], batch_size: int = 40) -> dict[str, dict[str, Any]]:
    """Batch-fetch wikitext and categories for a list of VASP Wiki titles."""
    results: dict[str, dict[str, Any]] = {}

    for i in range(0, len(titles), batch_size):
        batch = titles[i : i + batch_size]
        params = {
            "action": "query",
            "prop": "revisions|categories",
            "rvprop": "content",
            "rvslots": "main",
            "cllimit": "max",
            "redirects": "1",
            "titles": "|".join(batch),
        }
        data = _api_get(params)
        pages = data.get("query", {}).get("pages", [])
        for page in pages:
            if page.get("missing"):
                continue
            title = page.get("title", "").strip()
            revs = page.get("revisions", [])
            if not title or not revs:
                continue
            content = revs[0].get("slots", {}).get("main", {}).get("content", "")
            cats = [
                c.get("title", "").replace("Category:", "").strip()
                for c in page.get("categories", [])
            ]
            results[title] = {"title": title, "wikitext": content, "categories": cats}

        if i + batch_size < len(titles):
            time.sleep(0.15)  # Polite pacing

    return results


# ---------------------------------------------------------------------------
# Wikitext parsers (TAGDEF, DEF, NB warnings, clean Markdown)
# ---------------------------------------------------------------------------
def _extract_balanced_templates(text: str, template_names: tuple[str, ...]) -> list[tuple[str, str]]:
    """Extract balanced MediaWiki templates like {{TAGDEF|...}} or {{NB|mind|...}}."""
    found: list[tuple[str, str]] = []
    pattern = re.compile(r"\{\{\s*(" + "|".join(re.escape(n) for n in template_names) + r")\s*\|", re.IGNORECASE)
    pos = 0
    while True:
        match = pattern.search(text, pos)
        if not match:
            break
        tname = match.group(1).upper()
        start_inner = match.end()
        depth = 2
        idx = start_inner
        n = len(text)
        while idx < n and depth > 0:
            if text[idx : idx + 2] == "{{":
                depth += 2
                idx += 2
            elif text[idx : idx + 2] == "}}":
                depth -= 2
                idx += 2
            else:
                idx += 1
        if depth == 0:
            inner = text[start_inner : idx - 2]
            found.append((tname, inner))
            pos = idx
        else:
            pos = start_inner
    return found


def _split_top_level_pipes(inner: str) -> list[str]:
    """Split MediaWiki template arguments on top-level '|' (ignoring nested {{...}} / [[...]])."""
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(inner)
    while i < n:
        two = inner[i : i + 2]
        if two == "{{":
            brace_depth += 1
            buf.append(two)
            i += 2
        elif two == "}}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(two)
            i += 2
        elif two == "[[":
            bracket_depth += 1
            buf.append(two)
            i += 2
        elif two == "]]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(two)
            i += 2
        elif inner[i] == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(inner[i])
            i += 1
    parts.append("".join(buf).strip())
    return parts


def clean_wikitext(raw: str) -> str:
    """Convert VASP Wiki MediaWiki markup into clean, readable Markdown."""
    if not raw:
        return ""
    s = raw

    # Remove HTML comments, categories, and citation templates
    s = re.sub(r"<!--[\s\S]*?-->", "", s)
    s = re.sub(r"\[\[Category:[^\]]+\]\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{cite\|[^}]+\}\}", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{!\}\}", "|", s)

    # Convert {{TAG|NAME|val|op=...}} -> `NAME = val` or `NAME`
    def _repl_tag(m: re.Match[str]) -> str:
        parts = [p.strip() for p in m.group(1).split("|") if p.strip() and not p.strip().startswith("op=")]
        if len(parts) >= 2:
            return f"`{parts[0]}={parts[1]}`"
        return f"`{parts[0]}`" if parts else ""

    s = re.sub(r"\{\{TAG\|([^}]+)\}\}", _repl_tag, s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{TAGBL\|([^}]+)\}\}", _repl_tag, s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{FILE\|([^}|]+)(?:\|[^}]*)?\}\}", r"`\1`", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{sc\|([^}]+)\}\}", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{code\|([^}]+)\}\}", r"`\1`", s, flags=re.IGNORECASE)

    # Convert {{NB|type|body}} into readable callout
    for tname, inner in _extract_balanced_templates(s, ("NB",)):
        parts = _split_top_level_pipes(inner)
        if len(parts) >= 2:
            kind = parts[0].strip().upper()
            body = " ".join(parts[1:]).strip()
            orig = f"{{{{{tname}|{inner}}}}}"
            s = s.replace(orig, f"\n> **{kind}:** {body}\n")

    # Strip remaining TAGDEF/DEF header templates (we store them structurally)
    for tname, inner in _extract_balanced_templates(s, ("TAGDEF", "DEF")):
        orig_re = re.compile(r"\{\{\s*" + re.escape(tname) + r"\s*\|" + re.escape(inner) + r"\}\}", re.IGNORECASE)
        s = orig_re.sub("", s, count=1)

    # Convert MediaWiki headings ==Title== -> ## Title
    s = re.sub(r"^====\s*(.+?)\s*====\s*$", r"#### \1", s, flags=re.MULTILINE)
    s = re.sub(r"^===\s*(.+?)\s*===\s*$", r"### \1", s, flags=re.MULTILINE)
    s = re.sub(r"^==\s*(.+?)\s*==\s*$", r"## \1", s, flags=re.MULTILINE)

    # Convert links [[Target|Label]] -> Label and [[Target]] -> Target
    s = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", s)

    # Bold / italic / math / sub / sup / pre
    s = re.sub(r"'''([^']+)'''", r"**\1**", s)
    s = re.sub(r"''([^']+)''", r"*\1*", s)
    s = re.sub(r"<math>([\s\S]*?)</math>", lambda m: f"`{m.group(1).strip()}`", s, flags=re.IGNORECASE)
    s = re.sub(r"<code>([\s\S]*?)</code>", lambda m: f"`{m.group(1).strip()}`", s, flags=re.IGNORECASE)
    s = re.sub(r"<pre>([\s\S]*?)</pre>", lambda m: f"\n```\n{m.group(1).strip()}\n```\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</?(?:sub|sup|span|div|center|nowiki|onlyinclude|includeonly)[^>]*>", "", s, flags=re.IGNORECASE)

    # Clean up remaining unknown small templates {{...}} safely
    s = re.sub(r"\{\{[^{}]+\}\}", "", s)
    s = re.sub(r"^----\s*$", "", s, flags=re.MULTILINE)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def infer_data_type(allowed_raw: str) -> str:
    """Infer VASP INCAR tag data type from {{TAGDEF}} specification."""
    low = allowed_raw.lower()
    if ".true." in low or ".false." in low or "[logical]" in low:
        return "logical"
    if "[real array]" in low or "real array" in low or "[real] [real]" in low:
        return "real_array"
    if "[integer array]" in low or "integer array" in low or "[integer] [integer]" in low:
        return "integer_array"
    if "[real]" in low:
        return "real"
    if "[integer]" in low:
        return "integer"
    if "[string]" in low:
        return "string"
    if "|" in allowed_raw:
        tokens = [t.strip() for t in allowed_raw.split("|") if t.strip()]
        if tokens and all(re.fullmatch(r"-?\d+", t) for t in tokens):
            return "integer (enum)"
        return "string (enum)"
    return "string"


def infer_category(tag: str, wiki_categories: list[str], wikitext: str) -> str:
    """Classify a VASP tag into a clean functional category."""
    t = tag.upper()
    cats_low = " ".join(c.lower() for c in wiki_categories)

    if t.startswith("ML_") or "machine-learned force fields" in cats_low:
        return "mlff"
    if t.startswith("LDAU") or t in {"LMAXMIX"} or "dft+u" in cats_low:
        return "dft_u"
    if t in {"IVDW", "LUSE_VDW", "BPARAM", "CPARAM", "AGGAC", "ZAB_VDW"} or t.startswith("VDW_") or "van der waals" in cats_low:
        return "vdw"
    if t in {"LHFCALC", "HFSCREEN", "AEXX", "PRECFOCK", "NKRED", "NKREDX", "NKREDY", "NKREDZ", "TIME", "LHFONE", "LSUBROT", "ALGO"} and (
        t != "ALGO"
    ) or "hybrid functionals" in cats_low:
        return "hybrid"
    if t in {"GGA", "METAGGA", "LASPH", "LMIXTAU", "XC", "XC_C"} or "exchange-correlation" in cats_low:
        return "xc_functional"
    if t in {"ISMEAR", "SIGMA", "FERWE", "FERDO", "SMEARINGS", "EFERMI"} or "smearing" in cats_low:
        return "smearing"
    if t in {"IBRION", "ISIF", "NSW", "EDIFFG", "POTIM", "NFREE", "IMAGES", "SPRING", "LCLIMB", "PSTRESS", "ADDGRID"} or "ionic minimization" in cats_low:
        return "ionic_relaxation"
    if t in {"MDALGO", "TEBEG", "TEEND", "SMASS", "ANDERSEN_PROB", "LANGEVIN_GAMMA", "LANGEVIN_GAMMA_L", "PMASS", "NBLOCK", "KBLOCK"} or "molecular dynamics" in cats_low:
        return "aimd"
    if t in {"ISPIN", "MAGMOM", "LSORBIT", "LNONCOLLINEAR", "SAXIS", "NUPDOWN", "LORBMOM", "I_CONSTRAINED_M", "LAMBDA", "M_CONSTR"} or "magnetism" in cats_low:
        return "magnetism_soc"
    if t in {"KSPACING", "KGAMMA", "KPAR"} or "k-points" in cats_low:
        return "kpoints"
    if t in {"NCORE", "NPAR", "KPAR", "LPLANE", "NSIM", "LSCALU", "LSCALAPACK", "NIMAGES"} or "parallelization" in cats_low:
        return "parallelization"
    if t in {"IDIPOL", "LDIPOL", "DIPOL", "EFIELD", "EPSILON", "NELECT", "MONO_DIPOLE"} or "electrostatics" in cats_low:
        return "electrostatics"
    if t in {"ISYM", "SYMPREC"} or "symmetry" in cats_low:
        return "symmetry"
    if t in {"LEPSILON", "LOPTICS", "LRPA", "LCALCEPS", "LCALCPOL", "CSHIFT", "NEDOS", "EMIN", "EMAX", "LORBIT", "LPARD", "NBMOD", "EINT", "IBAND", "KPUSE"}:
        if t in {"NEDOS", "EMIN", "EMAX", "LORBIT", "LPARD", "NBMOD", "EINT", "IBAND", "KPUSE"}:
            return "dos_bands"
        return "optics_dielectric"
    if "phonons" in cats_low or "linear response" in cats_low or t in {"LEPSILON", "LPHON_DISPERSION", "PHON_NSTRUCT"}:
        return "phonons_dfpt"
    if "gw" in cats_low or "bse" in cats_low or "many-body" in cats_low or t.startswith("NOMEGA") or t.startswith("NBANDSGW"):
        return "many_body_gw"
    if t in {"LWAVE", "LCHARG", "LAECHG", "LVHAR", "LVTOT", "LELF", "LH5", "LWAVEDER", "NWRITE"}:
        return "output_files"
    if t in {"ENCUT", "PREC", "ALGO", "NELM", "NELMIN", "NELMDL", "EDIFF", "LREAL", "ISTART", "ICHARG", "INIWAV", "AMIX", "BMIX", "AMIX_MAG", "BMIX_MAG", "IMIX", "MAXMIX", "NBANDS", "ENAUG", "ROPT", "IALGO"}:
        return "electronic_scf"
    return "general"


def infer_min_version(tag: str, wikitext: str) -> str:
    """Detect VASP version availability notices in wikitext."""
    t = tag.upper()
    # Explicit "available as of VASP 6.x" or "VASP.6.x"
    m = re.search(r"(?:available\s+(?:as\s+of|since|from)|introduced\s+in|added\s+in)\s+VASP[\s.]*([56]\.\d+(?:\.\d+)?)", wikitext, re.IGNORECASE)
    if m:
        return f"{m.group(1)}+"
    if t.startswith("ML_"):
        return "6.3+"
    if t in {"EFERMI", "LH5", "LPHON_DISPERSION", "PHON_NSTRUCT", "LVEL"}:
        return "6.4+"
    return "5.4+"


def parse_incar_tag_page(title: str, wikitext: str, categories: list[str]) -> dict[str, Any]:
    """Parse a VASP Wiki INCAR tag page into a structured dictionary."""
    # MediaWiki stores underscores as spaces in page titles (e.g. 'ML LMLFF' -> 'ML_LMLFF')
    tag = re.sub(r"\s+", "_", title.strip()).upper()

    # 1. Extract {{TAGDEF|TAG|allowed|default}}
    tagdefs = _extract_balanced_templates(wikitext, ("TAGDEF",))
    allowed_values = ""
    default_val = ""
    if tagdefs:
        parts = _split_top_level_pipes(tagdefs[0][1])
        if parts and parts[0].strip():
            cand = re.sub(r"[^A-Za-z0-9_]", "", parts[0].strip()).upper()
            if cand and len(cand) <= 40:
                tag = cand
        if len(parts) >= 2:
            allowed_values = clean_wikitext(parts[1]).replace("`", "")
        if len(parts) >= 3 and parts[2].strip():
            default_val = clean_wikitext(parts[2]).replace("`", "")

    # 2. Extract {{DEF|TAG|default|condition}} (may have multiple conditional defaults)
    defs = _extract_balanced_templates(wikitext, ("DEF",))
    def_lines: list[str] = []
    for _, inner in defs:
        parts = _split_top_level_pipes(inner)
        if len(parts) >= 2:
            dval = clean_wikitext(parts[1]).strip()
            cond = clean_wikitext(parts[2]).strip() if len(parts) >= 3 and parts[2].strip() else ""
            if dval:
                def_lines.append(f"{dval} ({cond})" if cond else dval)
    if def_lines:
        default_val = "; ".join(def_lines)
    if not default_val:
        default_val = "See VASP Wiki"

    data_type = infer_data_type(allowed_values or wikitext[:400])

    # 3. Extract {{NB|mind/warning/important|...}} callouts
    warnings: list[str] = []
    for _, inner in _extract_balanced_templates(wikitext, ("NB",)):
        parts = _split_top_level_pipes(inner)
        if len(parts) >= 2:
            nb_type = parts[0].strip().lower()
            nb_body = clean_wikitext(" ".join(parts[1:])).strip()
            if nb_body and nb_type in ("mind", "warning", "important", "tip"):
                warnings.append(f"[{nb_type.upper()}] {nb_body}")
    warnings_text = "\n".join(warnings[:6])

    # 4. Extract related {{TAG|...}} mentions
    raw_related = re.findall(r"\{\{TAG\|([A-Z0-9_]+)", wikitext)
    related_unique = sorted({r.upper() for r in raw_related if r.upper() != tag})[:20]

    # 5. Clean full prose and summary
    full_md = clean_wikitext(wikitext)
    # Remove leading "Description:" prefix for cleaner summary
    summary_src = re.sub(r"^Description:\s*", "", full_md, flags=re.IGNORECASE).strip()
    paragraphs = [p.strip() for p in summary_src.split("\n\n") if p.strip() and not p.strip().startswith("#")]
    summary = "\n\n".join(paragraphs[:2])
    if len(summary) > 750:
        summary = summary[:747].rsplit(" ", 1)[0] + "..."

    # Units hint
    units = "None"
    unit_match = re.search(r"\bin\s+(eV(?:/[ÅA])?|eV|Å|Angstrom|fs|kB|kBar|Ry|Hartree|Bohr|μB)\b", summary, re.IGNORECASE)
    if unit_match:
        units = unit_match.group(1)

    return {
        "tag": tag,
        "source": "vasp_wiki",
        "category": infer_category(tag, categories, wikitext),
        "data_type": data_type,
        "allowed_values": allowed_values or data_type,
        "default_val": default_val,
        "units": units,
        "min_vasp_version": infer_min_version(tag, wikitext),
        "summary": summary or f"Official VASP INCAR tag `{tag}`.",
        "full_wiki_text": full_md[:8500],
        "warnings_gotchas": warnings_text,
        "related_tags": json.dumps(related_unique),
        "wiki_url": f"{VASP_WIKI_BASE}{urllib.parse.quote(title.replace(' ', '_'))}",
    }


# ---------------------------------------------------------------------------
# Official Recommended PAW Potentials Parser (potpaw.64 PBE)
# ---------------------------------------------------------------------------
def parse_recommended_paw_table(wikitext: str) -> dict[str, dict[str, Any]]:
    """Parse VASP Wiki Recommended_pseudopotentials (potpaw.64 PBE standard, GW, hard)."""
    elements: dict[str, dict[str, Any]] = {}

    # Isolate the potpaw.64, PBE section (stop before potpaw.64, LDA or Previous recommendations)
    pbe_start = wikitext.find("=== potpaw.64, PBE ===")
    if pbe_start == -1:
        pbe_start = wikitext.find("potpaw.64, PBE")
    if pbe_start == -1:
        return elements

    pbe_end = wikitext.find("=== potpaw.64, LDA ===", pbe_start)
    if pbe_end == -1:
        pbe_end = wikitext.find("== Previous recommendations ==", pbe_start)
    pbe_section = wikitext[pbe_start : pbe_end if pbe_end != -1 else len(wikitext)]

    # Split into tables and inspect caption/header
    tables = re.findall(r"\{\|[\s\S]*?\|\}", pbe_section)
    for tbl in tables:
        low_tbl = tbl.lower()
        is_gw = "gw" in low_tbl and "standard potentials" not in low_tbl
        is_ref = "reference" in low_tbl or "hard" in low_tbl
        is_std = "standard potentials" in low_tbl

        for row in tbl.split("|-"):
            # Match rows like: | Fe || Fe_pv || 14 || 293.2 || {{SHA|...}}
            cells_line = None
            for line in row.splitlines():
                stripped = line.strip()
                if stripped.startswith("|") and not stripped.startswith("|+") and not stripped.startswith("|}") and "||" in stripped:
                    cells_line = stripped[1:].strip()
                    break
            if not cells_line:
                continue
            cols = [c.strip() for c in cells_line.split("||")]
            if len(cols) < 4:
                continue
            elem = re.sub(r"[^A-Za-z]", "", cols[0])
            pot = re.sub(r"<[^>]+>", "", cols[1]).strip()
            val_str = re.sub(r"[^0-9.]", "", cols[2])
            enmax_str = re.sub(r"[^0-9.]", "", cols[3])
            if not elem or len(elem) > 2 or not pot:
                continue

            valency = int(float(val_str)) if val_str else None
            enmax = float(enmax_str) if enmax_str else None

            entry = elements.setdefault(
                elem,
                {
                    "element": elem,
                    "recommended_potcar": pot,
                    "valency": valency,
                    "enmax_ev": enmax,
                    "gw_potcar": None,
                    "gw_enmax_ev": None,
                    "ref_potcar": None,
                    "potpaw_set": "potpaw.64 (PBE)",
                    "notes": "",
                },
            )
            if is_std:
                entry["recommended_potcar"] = pot
                entry["valency"] = valency
                entry["enmax_ev"] = enmax
            elif is_gw:
                entry["gw_potcar"] = pot
                entry["gw_enmax_ev"] = enmax
            elif is_ref:
                entry["ref_potcar"] = pot

    return elements


# ---------------------------------------------------------------------------
# Live single-tag fallback & live search (imported by server.py)
# ---------------------------------------------------------------------------
def fetch_live_vasp_wiki_tag(tag: str, db_path: Optional[Path] = DB_PATH) -> Optional[dict[str, Any]]:
    """Fetch a single INCAR tag directly from VASP Wiki API and optionally cache it in SQLite."""
    clean_tag = tag.strip().upper()
    if not clean_tag:
        return None
    try:
        pages = fetch_pages_wikitext([clean_tag], batch_size=1)
        if not pages:
            # Try MediaWiki search to resolve casing/aliases
            search_res = _api_get(
                {"action": "query", "list": "search", "srsearch": f"intitle:{clean_tag}", "srlimit": "3"},
                timeout=8.0,
                retries=2,
            )
            hits = search_res.get("query", {}).get("search", [])
            exact = [h["title"] for h in hits if h["title"].upper().replace(" ", "_") == clean_tag]
            if exact:
                pages = fetch_pages_wikitext([exact[0]], batch_size=1)
        if not pages:
            return None

        _, page_data = next(iter(pages.items()))
        parsed = parse_incar_tag_page(page_data["title"], page_data["wikitext"], page_data["categories"])

        if db_path and db_path.exists():
            try:
                conn = sqlite3.connect(db_path)
                _upsert_wiki_tag(conn, parsed)
                conn.commit()
                conn.close()
            except Exception:
                pass
        return parsed
    except Exception:
        return None


def search_live_vasp_wiki(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Perform a lightweight live search against VASP Wiki API as fallback."""
    try:
        data = _api_get(
            {"action": "query", "list": "search", "srsearch": query.strip(), "srlimit": str(limit)},
            timeout=8.0,
            retries=2,
        )
        out: list[dict[str, str]] = []
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
            out.append(
                {
                    "title": title,
                    "snippet": snippet,
                    "url": f"{VASP_WIKI_BASE}{urllib.parse.quote(title.replace(' ', '_'))}",
                }
            )
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# SQLite Upsert & Full Sync Runner
# ---------------------------------------------------------------------------
def _upsert_wiki_tag(conn: sqlite3.Connection, parsed: dict[str, Any]) -> None:
    """Insert or update a VASP Wiki tag while preserving curated accuracy overlays."""
    cur = conn.cursor()
    cur.execute(
        "SELECT is_curated, warnings_gotchas, ase_param, category, summary FROM vasp_tags WHERE tag = ?",
        (parsed["tag"],),
    )
    existing = cur.fetchone()

    if existing and existing[0] == 1:
        # Preserve curated overlays (warnings, ase_param, category, curated summary),
        # while enriching with fresh official full_wiki_text, allowed_values, default_val, wiki_url, related_tags.
        cur_warnings = existing[1] or ""
        wiki_warnings = parsed["warnings_gotchas"] or ""
        merged_warnings = cur_warnings
        if wiki_warnings and wiki_warnings[:60] not in cur_warnings:
            merged_warnings = (cur_warnings + "\n\n" + wiki_warnings).strip() if cur_warnings else wiki_warnings

        cur.execute(
            """
            UPDATE vasp_tags
            SET full_wiki_text = ?,
                wiki_url = ?,
                related_tags = CASE WHEN related_tags IS NULL OR related_tags = '' OR related_tags = '[]' THEN ? ELSE related_tags END,
                allowed_values = CASE WHEN allowed_values IS NULL OR allowed_values = '' THEN ? ELSE allowed_values END,
                default_val = CASE WHEN default_val IS NULL OR default_val = '' OR default_val = 'See VASP Wiki' THEN ? ELSE default_val END,
                warnings_gotchas = ?
            WHERE tag = ?
            """,
            (
                parsed["full_wiki_text"],
                parsed["wiki_url"],
                parsed["related_tags"],
                parsed["allowed_values"],
                parsed["default_val"],
                merged_warnings,
                parsed["tag"],
            ),
        )
    else:
        cur.execute(
            """
            INSERT INTO vasp_tags (
                tag, source, category, data_type, allowed_values, default_val, units,
                min_vasp_version, summary, full_wiki_text, warnings_gotchas, related_tags,
                ase_param, is_curated, wiki_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(tag) DO UPDATE SET
                category = excluded.category,
                data_type = excluded.data_type,
                allowed_values = excluded.allowed_values,
                default_val = excluded.default_val,
                units = excluded.units,
                min_vasp_version = excluded.min_vasp_version,
                summary = excluded.summary,
                full_wiki_text = excluded.full_wiki_text,
                warnings_gotchas = excluded.warnings_gotchas,
                related_tags = excluded.related_tags,
                wiki_url = excluded.wiki_url
            """,
            (
                parsed["tag"],
                parsed["source"],
                parsed["category"],
                parsed["data_type"],
                parsed["allowed_values"],
                parsed["default_val"],
                parsed["units"],
                parsed["min_vasp_version"],
                parsed["summary"],
                parsed["full_wiki_text"],
                parsed["warnings_gotchas"],
                parsed["related_tags"],
                parsed["tag"].lower(),
                parsed["wiki_url"],
            ),
        )


def sync_all(db_path: Path = DB_PATH, tags_only: bool = False, limit: Optional[int] = None) -> dict[str, int]:
    """Run full official VASP Wiki sync into the local SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at '{db_path}'. Run seed_data.py first to create schema.")

    conn = sqlite3.connect(db_path)
    stats = {"incar_tags_synced": 0, "paw_elements_synced": 0, "howto_chunks_synced": 0}

    # 1. Sync all Category:INCAR_tag pages
    print("[1/3] Fetching Category:INCAR_tag titles from VASP Wiki...")
    tag_titles = fetch_category_members("Category:INCAR_tag", limit=limit)
    print(f"      Found {len(tag_titles)} official INCAR tag pages. Downloading in batches...")
    pages = fetch_pages_wikitext(tag_titles, batch_size=40)

    for title, pdata in pages.items():
        # Skip non-tag meta/overview pages (actual INCAR tags have TAGDEF/DEF or uppercase/underscore tokens)
        if not re.fullmatch(r"[A-Za-z0-9_ -]+", title):
            continue
        if "list of" in title.lower() or "overview" in title.lower():
            continue
        parsed = parse_incar_tag_page(title, pdata["wikitext"], pdata["categories"])
        _upsert_wiki_tag(conn, parsed)
        stats["incar_tags_synced"] += 1

    conn.commit()
    print(f"      Synced {stats['incar_tags_synced']} official VASP INCAR tags.")

    # 2. Sync official Recommended_pseudopotentials (potpaw.64 PBE)
    print("[2/3] Fetching Recommended_pseudopotentials (potpaw.64 PBE)...")
    paw_pages = fetch_pages_wikitext(["Recommended_pseudopotentials"], batch_size=1)
    if paw_pages:
        _, paw_data = next(iter(paw_pages.items()))
        paw_map = parse_recommended_paw_table(paw_data["wikitext"])
        cur = conn.cursor()
        for elem, entry in paw_map.items():
            cur.execute(
                """
                INSERT INTO paw_potentials (
                    element, recommended_potcar, valency, enmax_ev,
                    gw_potcar, gw_enmax_ev, ref_potcar, potpaw_set, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(element) DO UPDATE SET
                    recommended_potcar = excluded.recommended_potcar,
                    valency = excluded.valency,
                    enmax_ev = excluded.enmax_ev,
                    gw_potcar = COALESCE(excluded.gw_potcar, paw_potentials.gw_potcar),
                    gw_enmax_ev = COALESCE(excluded.gw_enmax_ev, paw_potentials.gw_enmax_ev),
                    ref_potcar = COALESCE(excluded.ref_potcar, paw_potentials.ref_potcar),
                    potpaw_set = excluded.potpaw_set
                """,
                (
                    entry["element"],
                    entry["recommended_potcar"],
                    entry["valency"],
                    entry["enmax_ev"],
                    entry["gw_potcar"],
                    entry["gw_enmax_ev"],
                    entry["ref_potcar"],
                    entry["potpaw_set"],
                    entry["notes"],
                ),
            )
            stats["paw_elements_synced"] += 1
        conn.commit()
        print(f"      Synced {stats['paw_elements_synced']} elements from official potpaw.64 PAW tables.")

    # 3. Sync Category:Howto guides into docs_fts (preserving curated docs)
    if not tags_only:
        print("[3/3] Fetching VASP Wiki Category:Howto pages into FTS5 index...")
        howto_titles = fetch_category_members("Category:Howto", limit=limit or 100)
        howto_pages = fetch_pages_wikitext(howto_titles, batch_size=35)
        cur = conn.cursor()
        # Remove previously synced wiki howto chunks so re-syncing is idempotent
        cur.execute("DELETE FROM docs_fts WHERE section = 'VASP Wiki How-To'")
        for title, pdata in howto_pages.items():
            cleaned = clean_wikitext(pdata["wikitext"])
            if len(cleaned) < 80:
                continue
            url = f"{VASP_WIKI_BASE}{urllib.parse.quote(title.replace(' ', '_'))}"
            chunk = f"{cleaned[:3200]}\n\nSource: {url}"
            cur.execute(
                "INSERT INTO docs_fts (package, title, section, content) VALUES (?, ?, ?, ?)",
                ("vasp", title, "VASP Wiki How-To", chunk),
            )
            stats["howto_chunks_synced"] += 1
        conn.commit()
        print(f"      Indexed {stats['howto_chunks_synced']} VASP Wiki How-To guides in FTS5.")

    # Update metadata timestamp
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO db_metadata (key, value) VALUES (?, ?)",
        ("last_wiki_sync", now_iso),
    )
    cur.execute(
        "INSERT OR REPLACE INTO db_metadata (key, value) VALUES (?, ?)",
        ("wiki_tags_synced", str(stats["incar_tags_synced"])),
    )
    conn.commit()
    conn.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync official VASP Wiki documentation into local SQLite DB.")
    parser.add_argument("--tags-only", action="store_true", help="Sync only INCAR tags and PAW potentials (skip How-To FTS).")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of pages fetched (for quick testing).")
    args = parser.parse_args()
    result = sync_all(tags_only=args.tags_only, limit=args.limit)
    print(f"Sync complete: {result}")
