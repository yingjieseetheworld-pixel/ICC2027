"""
Batch converts all SVG files in results/ to true vector PDF files via ReportLab.
Enables native, flawless vector graphic inclusion in Overleaf LaTeX.
"""

from pathlib import Path
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPDF

results_dir = Path("results")
svg_files = sorted(results_dir.glob("*.svg"))

print(f"Converting {len(svg_files)} SVG figures to vector PDF...")

for svg_path in svg_files:
    pdf_path = svg_path.with_suffix(".pdf")
    try:
        drawing = svg2rlg(str(svg_path))
        if drawing is not None:
            renderPDF.drawToFile(drawing, str(pdf_path))
            print(f"  [SUCCESS] Generated: {pdf_path.name}")
        else:
            print(f"  [WARN] Failed to parse: {svg_path.name}")
    except Exception as e:
        print(f"  [ERROR] {svg_path.name}: {e}")

print("\nPDF generation complete!")
