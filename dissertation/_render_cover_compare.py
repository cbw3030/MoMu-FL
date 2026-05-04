from __future__ import annotations

from pathlib import Path


def render_first_page(pdf_path: Path, out_png: Path, zoom: float = 2.0) -> None:
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    try:
        page = doc.load_page(0)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_png))
    finally:
        doc.close()


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "_cover_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    current = root / "thesis_template.pdf"
    template = root / "任务书-开题-论文-模板.pdf"
    if not template.exists():
        # Fallback: garbled filename on some systems
        cand = [p for p in root.glob("*.pdf") if p.name != "thesis_template.pdf"]
        if not cand:
            raise FileNotFoundError("Template PDF not found in dissertation/")
        template = cand[0]

    render_first_page(current, out_dir / "current_p1.png")
    render_first_page(template, out_dir / "template_p1.png")
    print("WROTE:", out_dir / "current_p1.png")
    print("WROTE:", out_dir / "template_p1.png")


if __name__ == "__main__":
    main()

