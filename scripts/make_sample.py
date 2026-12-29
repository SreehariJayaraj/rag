"""Write a made-up lab report to sample-report.pdf."""

from fpdf import FPDF

LINES = [
    "SAMPLE DIAGNOSTICS (made-up data)",
    "Patient: Test Patient    Collected: 01-12-2026",
    "Test    Result    Unit    Reference",
    "Haemoglobin    11.2    g/dL    13.0 - 17.0",
    "Fasting Glucose    92    mg/dL    70 - 100",
    "Total Cholesterol    236    mg/dL    < 200",
    "HDL Cholesterol    48    mg/dL    > 40",
    "Comment: Sample report for testing only.",
]


def make_pdf() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    for line in LINES:
        pdf.cell(0, 9, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


if __name__ == "__main__":
    with open("sample-report.pdf", "wb") as file:
        file.write(make_pdf())
    print("Wrote sample-report.pdf")
