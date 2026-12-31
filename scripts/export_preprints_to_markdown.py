"""
Export all latest EN & JA preprints in Altena-Works/research to clean,
search-optimized GitHub-Flavored Markdown (.md) with YAML frontmatter,
and build a unified root INDEX.md (including all Lean 4 theorem identifiers).

- Uses direct HTML->Markdown conversion for self-contained HTML builders
  (fourd, local-intervention-4d, prompt0-reversible-control).
- Uses PyMuPDF structured block + table + heading extraction for PDF-only
  topics (negative-space, rper, hierarchical-session-memory, closed-loop-rsi,
  phase-cp-ecpbc), preserving GFM tables and clean headings.
"""
from __future__ import annotations

import html as html_lib
from html.parser import HTMLParser
import importlib.util
from pathlib import Path
import re
import pymupdf

ROOT = Path(__file__).resolve().parent.parent

TOPICS = [
    {
        "topic": "negative-space",
        "version": "v0.8",
        "en_pdf": "Negative_Space_v0_8_en.pdf",
        "ja_pdf": "Negative_Space_v0_8_ja.pdf",
        "keywords": ["negative-space", "subtractive-adaptation", "w-axis", "behavioral-control", "lean4"],
    },
    {
        "topic": "rper",
        "version": "v0.3",
        "en_pdf": "RPER_v0_3_en.pdf",
        "ja_pdf": "RPER_v0_3_ja.pdf",
        "keywords": ["rper", "2d-paged-retrieval", "envelope-pruning", "kv-cache", "provenance", "revocation", "lean4"],
    },
    {
        "topic": "hierarchical-session-memory",
        "version": "v0.3",
        "en_pdf": "Hierarchical_Session_Memory_v0_3_en.pdf",
        "ja_pdf": "Hierarchical_Session_Memory_v0_3_ja.pdf",
        "keywords": ["hierarchical-session-memory", "2d-memory", "lossless-history", "retrieval", "lean4"],
    },
    {
        "topic": "closed-loop-rsi",
        "version": "v0.2",
        "en_pdf": "Closed_Loop_RSI_v0_2_en.pdf",
        "ja_pdf": "Closed_Loop_RSI_v0_2_ja.pdf",
        "keywords": ["closed-loop-rsi", "self-improvement", "feedback-loop", "input-output-feedback", "lean4"],
    },
    {
        "topic": "phase-cp-ecpbc",
        "version": "v0.7",
        "en_pdf": "Phase_CP_ECPBC_v0_7_en.pdf",
        "ja_pdf": "Phase_CP_ECPBC_v0_7_ja.pdf",
        "html_script": "scripts/build_paper5_v07.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["phase-cp", "ecpbc", "tokenizer-free", "su2-quaternion", "s3-compression", "bch2-monoid", "utf8-macro", "packed-int3", "gpu-free-gen", "edit-resync", "lean4"],
    },
    {
        "topic": "prompt0-reversible-control",
        "version": "v0.2",
        "en_pdf": "Prompt0_Reversible_Control_v0_2_en.pdf",
        "ja_pdf": "Prompt0_Reversible_Control_v0_2_ja.pdf",
        "html_script": "scripts/build_paper6_v02.py",
        "en_fn": "build_en_html",
        "ja_fn": "build_ja_html",
        "keywords": ["prompt0", "reversible-control", "nullspace-lora", "woodbury", "latched-gate", "detach", "ibp-certificate", "lean4"],
    },
    {
        "topic": "fourd",
        "version": "v0.4",
        "en_pdf": "FourD_v0_4_EN.pdf",
        "ja_pdf": "FourD_v0_4_JA.pdf",
        "html_script": "scripts/build_fourd_v04_pdfs.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["fourd", "tokenizer-free", "o1-state", "prime-log", "complex-ssm", "complex-wy-spec", "gauge-manifold", "lyapunov", "stateflow", "2d-rper", "cuda", "rust", "lean4"],
    },
    {
        "topic": "local-intervention-4d",
        "version": "v0.3",
        "en_pdf": "Local_Intervention_4D_v0_3_EN.pdf",
        "ja_pdf": "Local_Intervention_4D_v0_3_JA.pdf",
        "html_script": "scripts/build_local_intervention_v03_pdfs.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["local-intervention", "counterfactual", "projected-local-backprop", "g2-soft-branch", "closed-loop", "internal-placement", "persona-isolation", "revocation", "lean4"],
    },
    {
        "topic": "erlang-multilayer-excision",
        "version": "v0.1",
        "en_pdf": "Erlang_Multilayer_Excision_v0_1_en.pdf",
        "ja_pdf": "Erlang_Multilayer_Excision_v0_1_ja.pdf",
        "html_script": "scripts/build_erlang_v01.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["erlang-multilayer-excision", "ssm-excision", "associative-scan", "hockey-stick-kernel", "jordan-block", "lean4"],
    },
    {
        "topic": "bijective-patch-transformer",
        "version": "v0.2",
        "en_pdf": "Bijective_Patch_Transformer_v0_2_en.pdf",
        "ja_pdf": "Bijective_Patch_Transformer_v0_2_ja.pdf",
        "html_script": "scripts/build_bpt_v02.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["bijective-patch-transformer", "tokenizer-free", "zero-degradation", "cross-boundary-local", "self-speculative", "cudagraph", "byte-throughput", "lean4"],
    },
    {
        "topic": "krylov-multilayer-adapter",
        "version": "v0.1",
        "en_pdf": "Krylov_Multilayer_Adapter_v0_1_en.pdf",
        "ja_pdf": "Krylov_Multilayer_Adapter_v0_1_ja.pdf",
        "html_script": "scripts/build_krylov_v01.py",
        "en_fn": "build_en",
        "ja_fn": "build_ja",
        "keywords": ["krylov-multilayer-adapter", "rank-depth-ceiling", "frozen-rmsnorm-hessian", "mobius-interaction", "swiglu-hessian", "lean4"],
    },
    {
        "topic": "tbcr",
        "version": "v0.1",
        "en_pdf": "TBCR_v0_1_en.pdf",
        "ja_pdf": "TBCR_v0_1_ja.pdf",
        "keywords": ["tbcr", "turn-boundary-context-reconstruction", "bounded-recall", "locomo", "longmemeval", "wikibigedit"],
    },
    {
        "topic": "pclq",
        "version": "v1.0",
        "en_pdf": "PCLQ_Polar_Coded_Lattice_Quantization_en.pdf",
        "ja_pdf": "PCLQ_Polar_Coded_Lattice_Quantization_ja.pdf",
        "keywords": ["weight-quantization", "polar-codes", "lattice-quantization", "canonical-prefix-coding", "fast-sscl", "formal-verification", "large-language-models"],
    },
]


class SimpleHTMLToMD(HTMLParser):
    """Clean, dependency-free HTML-to-GFM converter tailored for preprint HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.in_style = False
        self.in_table = False
        self.in_cell = False
        self.table_rows: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []
        self.list_item = False
        self.title_text = ""
        self.in_h1 = False
        self.in_div_class: list[str] = []

    def _emit(self, s: str) -> None:
        if self.in_cell:
            self.cur_cell.append(s)
        else:
            self.out.append(s)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = dict(attrs)
        cls = ad.get("class") or ""
        if tag == "style":
            self.in_style = True
            return
        if self.in_style:
            return
        if tag == "div":
            self.in_div_class.append(cls)
            if "abstract-title" in cls:
                self._emit("\n## ")
            elif "subtitle" in cls or "meta" in cls or "tbl-cap" in cls or "fig-cap" in cls or "eq" in cls:
                self._emit("\n")
        elif tag == "h1":
            self.in_h1 = True
            self._emit("\n# ")
        elif tag == "h2":
            self._emit("\n\n## ")
        elif tag == "h3":
            self._emit("\n\n### ")
        elif tag == "p":
            self._emit("\n\n")
        elif tag == "br":
            self._emit("  \n")
        elif tag in ("b", "strong"):
            self._emit("**")
        elif tag in ("i", "em"):
            self._emit("*")
        elif tag == "code":
            self._emit("`")
        elif tag == "sup":
            self._emit("^")
        elif tag == "sub":
            self._emit("_")
        elif tag == "li":
            self._emit("\n- ")
        elif tag == "table":
            self.in_table = True
            self.table_rows = []
        elif tag == "tr" and self.in_table:
            self.cur_row = []
        elif tag in ("th", "td") and self.in_table:
            self.in_cell = True
            self.cur_cell = []
        elif tag == "img":
            alt = ad.get("alt") or "Figure"
            src = ad.get("src") or ""
            if src.startswith("data:"):
                self._emit(f"\n> *[Figure: {alt}]*\n")
            elif src:
                self._emit(f"\n![{alt}]({src})\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self.in_style = False
            return
        if self.in_style:
            return
        if tag == "div":
            cls = self.in_div_class.pop() if self.in_div_class else ""
            if "subtitle" in cls or "meta" in cls or "tbl-cap" in cls or "fig-cap" in cls or "eq" in cls:
                self._emit("\n")
        elif tag == "h1":
            self.in_h1 = False
            self._emit("\n")
        elif tag in ("h2", "h3"):
            self._emit("\n")
        elif tag in ("b", "strong"):
            self._emit("**")
        elif tag in ("i", "em"):
            self._emit("*")
        elif tag == "code":
            self._emit("`")
        elif tag in ("th", "td") and self.in_table:
            self.in_cell = False
            cell_txt = re.sub(r"\s+", " ", "".join(self.cur_cell)).strip().replace("|", "\\|")
            self.cur_row.append(cell_txt)
        elif tag == "tr" and self.in_table:
            if self.cur_row:
                self.table_rows.append(self.cur_row)
        elif tag == "table" and self.in_table:
            self.in_table = False
            if self.table_rows:
                ncols = max(len(r) for r in self.table_rows)
                lines = ["\n"]
                hdr = self.table_rows[0] + [""] * (ncols - len(self.table_rows[0]))
                lines.append("| " + " | ".join(hdr) + " |")
                lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for row in self.table_rows[1:]:
                    r = row + [""] * (ncols - len(row))
                    lines.append("| " + " | ".join(r) + " |")
                lines.append("\n")
                self.out.append("\n".join(lines))

    def handle_data(self, data: str) -> None:
        if self.in_style:
            return
        txt = html_lib.unescape(data)
        if self.in_h1:
            self.title_text += txt
        if not self.in_cell:
            txt = re.sub(r"[ \t\r\n]+", " ", txt)
        self._emit(txt)


def html_to_markdown(html_str: str) -> tuple[str, str]:
    # Strip style/script blocks first
    clean = re.sub(r"<style[^>]*>.*?</style>", "", html_str, flags=re.S | re.I)
    clean = re.sub(r"__F\d+__", "", clean)
    parser = SimpleHTMLToMD()
    parser.feed(clean)
    md = "".join(parser.out)
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    return parser.title_text.strip(), md.strip()


def pdf_to_markdown(pdf_path: Path) -> tuple[str, str]:
    """Structured PyMuPDF extraction with heading detection & GFM tables."""
    doc = pymupdf.open(str(pdf_path))
    parts: list[str] = []
    title = ""

    for pno, page in enumerate(doc):
        # Extract table bounding boxes & GFM markdown first
        tab_rects: list[tuple[pymupdf.Rect, str]] = []
        try:
            tabs = page.find_tables()
            for t in tabs.tables:
                rows = t.extract()
                if not rows or len(rows) < 2:
                    continue
                clean_rows = []
                for r in rows:
                    clean_rows.append([re.sub(r"\s+", " ", (c or "")).strip().replace("|", "\\|") for c in r])
                ncols = max(len(r) for r in clean_rows)
                gfm = [
                    "| " + " | ".join(clean_rows[0] + [""] * (ncols - len(clean_rows[0]))) + " |",
                    "| " + " | ".join(["---"] * ncols) + " |",
                ]
                for r in clean_rows[1:]:
                    gfm.append("| " + " | ".join(r + [""] * (ncols - len(r))) + " |")
                tab_rects.append((pymupdf.Rect(t.bbox), "\n".join(gfm)))
        except Exception:
            pass

        emitted_tabs: set[int] = set()
        blocks = page.get_text("dict", sort=True).get("blocks", [])
        for b in blocks:
            if b.get("type") != 0:
                continue
            brect = pymupdf.Rect(b["bbox"])
            # Skip page footer like "1 / 4"
            raw_txt = " ".join(
                "".join(sp.get("text", "") for sp in ln.get("spans", []))
                for ln in b.get("lines", [])
            ).strip()
            if re.fullmatch(r"\d+\s*/\s*\d+", raw_txt):
                continue

            # Check if block lies inside a detected table
            in_tab_idx = None
            for ti, (tr, _) in enumerate(tab_rects):
                inter = brect & tr
                if inter.get_area() > 0.4 * max(1.0, brect.get_area()):
                    in_tab_idx = ti
                    break
            if in_tab_idx is not None:
                if in_tab_idx not in emitted_tabs:
                    parts.append("\n" + tab_rects[in_tab_idx][1] + "\n")
                    emitted_tabs.add(in_tab_idx)
                continue

            # Compute dominant font size & bold flag
            sizes = [sp.get("size", 9.0) for ln in b.get("lines", []) for sp in ln.get("spans", []) if sp.get("text", "").strip()]
            flags = [sp.get("flags", 0) for ln in b.get("lines", []) for sp in ln.get("spans", []) if sp.get("text", "").strip()]
            max_sz = max(sizes) if sizes else 9.0
            is_bold = any(f & 16 for f in flags)

            text = re.sub(r"\s+", " ", raw_txt).strip()
            if not text:
                continue

            if pno == 0 and max_sz >= 13.0 and len(parts) <= 2:
                if not title:
                    title = text
                    parts.append(f"# {text}\n")
                else:
                    title = title + " " + text
                    parts[-1] = f"# {title}\n"
            elif max_sz >= 10.2 and (is_bold or re.match(r"^(\d+\.|Abstract|概要|References|参考文献)", text)):
                parts.append(f"\n## {text}\n")
            elif max_sz >= 9.0 and is_bold and re.match(r"^\d+\.\d+\s", text):
                parts.append(f"\n### {text}\n")
            else:
                parts.append(f"\n{text}\n")

        for ti, (_, gfm) in enumerate(tab_rects):
            if ti not in emitted_tabs:
                parts.append("\n" + gfm + "\n")

    doc.close()
    md = "\n".join(parts)
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    if not title:
        title = pdf_path.stem.replace("_", " ")
    return title, md


def extract_lean_theorems(topic_dir: Path) -> tuple[str | None, list[str]]:
    lean_files = sorted((topic_dir / "lean").glob("*.lean")) if (topic_dir / "lean").exists() else []
    if not lean_files:
        return None, []
    lf = lean_files[0]
    txt = lf.read_text(encoding="utf-8")
    thms = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", txt, re.M)
    # Prioritize domain theorems (filter out low-level ring boilerplate in YAML preview)
    ring_boiler = {
        "sub_eq_add_neg", "add_zero", "add_right_neg", "mul_one", "right_distrib",
        "add_left_cancel", "mul_zero", "zero_mul", "neg_eq_of_add_eq_zero", "neg_neg",
        "mul_neg", "neg_mul", "neg_mul_neg", "neg_add", "sub_self", "left_distrib_sub",
        "right_distrib_sub", "two_mul", "le_of_lt", "add_le_add_right", "add_le_add",
        "add_le_add_left_iff", "add_le_add_right_iff", "sub_nonneg_of_le", "le_of_sub_nonneg",
        "neg_nonneg_of_nonpos", "le_of_neg_le_neg", "mul_le_mul_of_nonneg_right",
        "mul_le_mul_of_nonneg_left", "mul_le_mul_of_nonpos_left", "le_ringMax_left",
        "le_ringMax_right", "smul_zero", "one_sub_le_one", "int_sq_nonneg",
        "mul_left_cancel_pos", "natPow_pos",
        "vec3_add_zero", "vec3_zero_add", "vec3_add_assoc",
        "vec3_cross_zero_right", "vec3_cross_zero_left",
        "vec3_cross_add_right", "vec3_cross_add_left",
    }
    domain_thms = [t for t in thms if t not in ring_boiler]
    return f"lean/{lf.name}", (domain_thms if domain_thms else thms)


def make_frontmatter(topic: str, version: str, lang: str, title: str, pdf_name: str,
                     lean_rel: str | None, keywords: list[str], thms: list[str]) -> str:
    safe_title = title.replace('"', '\\"')
    kw_str = ", ".join(keywords)
    lean_line = f'lean: "../{lean_rel}"\n' if lean_rel else ""
    thm_line = f"lean_theorems: [{', '.join(thms)}]\n" if thms else ""
    return (
        "---\n"
        f'title: "{safe_title}"\n'
        f'topic: "{topic}"\n'
        f'version: "{version}"\n'
        f'lang: "{lang}"\n'
        f'pdf: "{pdf_name}"\n'
        f"{lean_line}"
        f"{thm_line}"
        f"keywords: [{kw_str}]\n"
        "---\n\n"
    )


def main() -> None:
    index_rows: list[str] = []
    lean_catalog: list[str] = []

    for cfg in TOPICS:
        tdir = ROOT / cfg["topic"]
        pdir = tdir / "preprint"
        lean_rel, thms = extract_lean_theorems(tdir)

        en_html = ja_html = None
        if "html_script" in cfg:
            sp = tdir / cfg["html_script"]
            if sp.exists():
                spec = importlib.util.spec_from_file_location(f"mod_{cfg['topic'].replace('-', '_')}", sp)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
                try:
                    en_html = getattr(mod, cfg["en_fn"])()
                    ja_html = getattr(mod, cfg["ja_fn"])()
                except Exception as exc:
                    print(f"[WARN] HTML fallback to PDF for {cfg['topic']}: {exc}")

        md_links = {}
        en_title = ""
        for lang, pdf_key, raw_html in [("en", "en_pdf", en_html), ("ja", "ja_pdf", ja_html)]:
            pdf_name = cfg[pdf_key]
            pdf_path = pdir / pdf_name
            md_name = pdf_path.with_suffix(".md").name
            md_path = pdir / md_name

            if raw_html is not None:
                title, body = html_to_markdown(raw_html)
                src_mode = "HTML"
            else:
                title, body = pdf_to_markdown(pdf_path)
                src_mode = "PDF"

            if lang == "en":
                en_title = title
            fm = make_frontmatter(cfg["topic"], cfg["version"], lang, title, pdf_name, lean_rel, cfg["keywords"], thms)
            md_path.write_text(fm + body + "\n", encoding="utf-8")
            md_links[lang] = f"[{lang.upper()} MD]({cfg['topic']}/preprint/{md_name}) / [PDF]({cfg['topic']}/preprint/{pdf_name})"
            print(f"[OK] {cfg['topic']}/preprint/{md_name} ({src_mode}, {md_path.stat().st_size:,} B)")

        lean_cell = f"[`{Path(lean_rel).name}`]({cfg['topic']}/{lean_rel}) ({len(thms)})" if lean_rel else "—"
        index_rows.append(
            f"| [`{cfg['topic']}`]({cfg['topic']}/) | `{cfg['version']}` | {en_title} | {md_links['en']} | {md_links['ja']} | {lean_cell} | `{'`, `'.join(cfg['keywords'][:5])}` |"
        )
        if lean_rel and thms:
            lean_catalog.append(f"- **`{cfg['topic']}`** ([`{Path(lean_rel).name}`]({cfg['topic']}/{lean_rel})): " + ", ".join(f"`{t}`" for t in thms))

    index_md = "\n".join([
        "# Altena-Works Research — Searchable Preprint & Formal Proof Index",
        "",
        "All latest preprints are stored in both **PDF** and **YAML-frontmatter GitHub-Flavored Markdown (`.md`)** inside each topic's `preprint/` directory for full-text grep, GitHub search, Obsidian, and agent retrieval.",
        "",
        "## Preprint Catalog (Latest Versions)",
        "",
        "| Topic | Ver | Title (EN) | English | Japanese | Lean 4.36.0 | Keywords |",
        "| :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        *index_rows,
        "",
        "## Machine-Checked Lean 4.36.0 Theorem Index (`0 sorry`, Zero Mathlib)",
        "",
        *lean_catalog,
        "",
    ])
    (ROOT / "INDEX.md").write_text(index_md, encoding="utf-8")
    print(f"[OK] INDEX.md ({(ROOT / 'INDEX.md').stat().st_size:,} B)")


if __name__ == "__main__":
    main()
