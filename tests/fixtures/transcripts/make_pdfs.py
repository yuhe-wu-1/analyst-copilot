"""Regenerate the PDF fixtures (needs reportlab, which the tests themselves don't):
    python tests/fixtures/transcripts/make_pdfs.py
acme_factset.pdf and acme_lseg.pdf: the layouts of two transcript services (rules between turns,
name and title lines, two-column participants lists; "Name - Company - Title" lines), all words
invented. acme_participants.pdf: acme_participants.txt laid out over several pages, with a running header
and a "Page N of M" footer on every page, and paragraphs that run across page breaks. acme_scanned.pdf: pages with no text layer, as a scan would have."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

HERE = Path(__file__).parent
W, H = letter
LEFT, TOP, BOTTOM, LINE, WIDTH = 72, H - 90, 340, 14, 62


def wrap(text, width=WIDTH):
    out, cur = [], ""
    for word in text.split():
        if len(cur) + len(word) + 1 > width:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return out + [cur] if cur else out


def layout():
    """Lines per page; None marks a paragraph gap."""
    paras = (HERE / "acme_participants.txt").read_text().split("\n\n")
    lines = []
    for p in paras:
        for ln in p.strip().split("\n"):
            lines += wrap(ln)
        lines.append(None)
    pages, cur, y = [], [], TOP
    for ln in lines:
        step = LINE if ln is not None else LINE * 0.9
        if y - step < BOTTOM:
            pages.append(cur)
            cur, y = [], TOP
        cur.append(ln)
        y -= step
    return pages + [cur]


def make_text_pdf():
    pages = layout()
    c = canvas.Canvas(str(HERE / "acme_participants.pdf"), pagesize=letter)
    for n, lines in enumerate(pages, start=1):
        c.setFont("Helvetica", 8)
        c.drawString(LEFT, H - 50, "Acme Software Corp. Q1 FY2026 Earnings Call Transcript - Prepared by Example Transcripts")
        c.drawString(W / 2 - 20, 50, f"Page {n} of {len(pages)}")
        c.setFont("Helvetica", 10)
        y = TOP
        for ln in lines:
            if ln is None:
                y -= LINE * 0.9
                continue
            c.drawString(LEFT, y, ln)
            y -= LINE
        c.showPage()
    c.save()


def make_scanned_pdf():
    c = canvas.Canvas(str(HERE / "acme_scanned.pdf"), pagesize=letter)
    for _ in range(3):
        for i in range(30):          # grey bars where text would be: shapes, no characters
            c.setFillGray(0.3)
            c.rect(LEFT, H - 100 - i * 18, 400 - (i % 4) * 40, 8, fill=1, stroke=0)
        c.showPage()
    c.save()




# ---- layouts copied from real transcript services (all words invented) --------------------------

RULE = "." * 140


def _page_furniture_factset(c, n, total):
    c.setFont("Helvetica", 9)
    c.drawString(LEFT, H - 40, "Acme Software Corp. (ACME)")
    c.drawRightString(W - LEFT, H - 40, "Corrected Transcript")
    c.drawString(LEFT, H - 52, "Q1 2026 Earnings Call")
    c.drawRightString(W - LEFT, H - 52, "28-Oct-2025")
    c.drawString(LEFT, 60, "1-877-EXAMPLE www.example-transcripts.com")
    c.drawRightString(W - LEFT, 60, str(n))
    c.drawRightString(W - LEFT, 48, "Copyright 2001-2025 Example Transcripts, LLC")


def make_factset_pdf():
    """FactSet CallStreet layout: dotted rules between turns, the name on one line and the title
    under it, a Q or A at the right margin, two-column participants lists, a disclaimer page."""
    turns = [
        ("op", "Operator: Greetings. Welcome to the Acme Software first quarter fiscal 2026 earnings call. "
               "I will now turn the call over to Lena Ortiz."),
        ("Lena Ortiz", "Vice President-Investor Relations, Acme Software Corp.", "",
         "Thank you. Joining me today are Ravi Menon and Dana Whitfield. Today's remarks include "
         "forward-looking statements."),
        ("Dana Whitfield", "Chief Financial Officer, Acme Software Corp.", "",
         "Thanks, Lena. Revenue was $2.4 billion, up 14% year over year. Gross margin was 71%. " * 6
         + "We expect second quarter revenue growth of 12% to 13%."),
        ("head", "QUESTION AND ANSWER SECTION"),
        ("op", "Operator: Thank you. Our first question comes from the line of Tom Becker with Northbridge "
               "Securities. Please proceed."),
        ("Tom Becker", "Analyst, Northbridge Securities LLC", "Q",
         "Dana, how should we think about capital expenditures for the rest of the year?"),
        ("Dana Whitfield", "Chief Financial Officer, Acme Software Corp.", "A",
         "We now expect capital expenditures to grow sequentially in each quarter of the fiscal year."),
        ("Ravi Menon", "President, Chief Executive Officer & Director, Acme Software Corp.", "A",
         "And demand for the analytics platform remains strong across regions."),
        ("op", "Operator: Our next question comes from the line of Priya Shah with Harbor Lane Capital."),
        ("Priya Shah", "Analyst, Harbor Lane Capital Partners LP", "Q",
         "Ravi, how are customers thinking about pricing for the new tier?"),
        ("Ravi Menon", "President, Chief Executive Officer & Director, Acme Software Corp.", "A",
         "Most renewals this quarter moved to the new tier without a change in seat counts."),
        ("op", "Operator: This concludes today's conference call. Thank you for your participation."),
    ]
    c = canvas.Canvas(str(HERE / "acme_factset.pdf"), pagesize=letter)
    # cover
    c.setFont("Helvetica", 12)
    c.drawString(LEFT, 420, "28-Oct-2025")
    c.setFont("Helvetica", 22)
    c.drawString(LEFT, 395, "Acme Software Corp. (ACME)")
    c.setFont("Helvetica-Bold", 12)
    c.drawString(LEFT, 375, "Q1 2026 Earnings Call")
    c.setFont("Helvetica", 9)
    c.drawString(LEFT, 60, "1-877-EXAMPLE www.example-transcripts.com")
    c.showPage()
    pages, n = [], 2
    # participants, two columns
    _page_furniture_factset(c, n, 0)
    y = H - 100
    c.setFont("Helvetica-Bold", 14); c.drawString(LEFT, y, "CORPORATE PARTICIPANTS"); y -= 30
    for (a, ar), (b, br) in [(("Lena Ortiz", "Vice President-Investor Relations, Acme Software Corp."),
                              ("Dana Whitfield", "Chief Financial Officer, Acme Software Corp.")),
                             (("Ravi Menon", "President, Chief Executive Officer & Director, Acme Software Corp."),
                              ("", ""))]:
        c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, a); c.drawString(W / 2, y, b); y -= 12
        c.setFont("Helvetica-Oblique", 8); c.drawString(LEFT, y, ar); c.drawString(W / 2, y, br); y -= 20
    c.setFont("Helvetica", 6); c.drawString(LEFT, y, RULE); y -= 30
    c.setFont("Helvetica-Bold", 14); c.drawString(LEFT, y, "OTHER PARTICIPANTS"); y -= 30
    c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, "Tom Becker"); c.drawString(W / 2, y, "Priya Shah"); y -= 12
    c.setFont("Helvetica-Oblique", 8); c.drawString(LEFT, y, "Analyst, Northbridge Securities LLC")
    c.drawString(W / 2, y, "Analyst, Harbor Lane Capital Partners LP")
    c.showPage()
    n += 1
    _page_furniture_factset(c, n, 0)
    y = H - 100
    c.setFont("Helvetica-Bold", 14); c.drawString(LEFT, y, "MANAGEMENT DISCUSSION SECTION"); y -= 30

    def newpage():
        nonlocal n, y
        c.showPage(); n += 1; _page_furniture_factset(c, n, 0); y = H - 90

    for t in turns:
        if t[0] == "head":
            c.setFont("Helvetica-Bold", 14); c.drawString(LEFT, y, t[1]); y -= 30
            continue
        if t[0] == "op":
            c.setFont("Helvetica", 10)
            for ln in wrap(t[1], 90):
                if y < 120: newpage()
                c.drawString(LEFT, y, ln); y -= 13
        else:
            name, role, qa, text = t
            if y < 180: newpage()
            c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, name)
            if qa:
                c.setFont("Helvetica-Bold", 20); c.drawString(W - LEFT - 20, y - 6, qa)
            y -= 12
            c.setFont("Helvetica-Oblique", 8); c.drawString(LEFT, y, role); y -= 16
            c.setFont("Helvetica", 10)
            for ln in wrap(text, 90):
                if y < 120: newpage()               # a turn that runs onto the next page
                c.drawString(LEFT, y, ln); y -= 13
        y -= 6
        c.setFont("Helvetica", 6); c.drawString(LEFT, y, RULE); y -= 18
    c.showPage(); n += 1
    _page_furniture_factset(c, n, 0)
    c.setFont("Helvetica-Bold", 8); c.drawString(LEFT, 300, "Disclaimer")
    c.setFont("Helvetica", 7)
    c.drawString(LEFT, 288, "The information herein is based on sources we believe to be reliable but is not guaranteed by us.")
    c.drawString(LEFT, 278, "THE INFORMATION PROVIDED TO YOU HEREUNDER IS PROVIDED AS IS. OTHER DECISIONS.")
    c.save()


def make_lseg_pdf():
    """LSEG StreetEvents layout: "Name - Company - Title" speaker lines, participants lists with no
    separator between name and firm, a coloured running header with the date, a disclaimer box."""
    turns = [
        ("Operator", "Ladies and gentlemen, welcome to the Acme Software first quarter earnings call. "
                     "(Operator Instructions) As a reminder, this conference is being recorded Tuesday, October 28, 2025."),
        ("Lena Ortiz - Acme Software Corp - Investor Relations", "Good afternoon, everyone, and thank you for joining us."),
        ("Ravi Menon - Acme Software Corp - Chief Executive Officer, Director",
         "Thanks, Lena. We had a solid start to the fiscal year. " * 30),
        ("QUESTIONS AND ANSWERS", None),
        ("Operator", "(Operator Instructions) Tom Becker, Northbridge."),
        ("Tom Becker - Northbridge Securities LLC - Analyst", "How should we think about margins?"),
        ("Ravi Menon - Acme Software Corp - Chief Executive Officer, Director", "Margins should be stable."),
        ("Operator", "Jamie Cole, Ridgeway."),
        ("Jamie Cole - Ridgeway Securities USA LLC - Director", "Two questions on pricing, if I may."),
        ("Ravi Menon - Acme Software Corp - Chief Executive Officer, Director", "Pricing held up well."),
    ]
    c = canvas.Canvas(str(HERE / "acme_lseg.pdf"), pagesize=letter)
    n = 1

    def furniture():
        c.setFillColorRGB(0, 0.1, 1); c.rect(LEFT - 10, H - 70, W - 2 * LEFT + 20, 22, fill=1, stroke=0)
        c.setFillGray(1); c.setFont("Helvetica", 11)
        c.drawString(LEFT, H - 63, "OCTOBER 28, 2025 / 9:00PM, ACME.OQ - Q1 2026 Acme Software Corp Earnings Call")
        c.setFillGray(0.6); c.setFont("Helvetica", 7)
        c.drawRightString(W - LEFT, 70, str(n))
        c.drawString(LEFT, 58, "EXAMPLE STREETEVENTS | www.example.com | Contact Us")
        c.drawString(LEFT, 48, "(c)2025 Example. All rights reserved. Republication is prohibited without consent.")
        c.setFillGray(0)

    furniture()
    y = H - 100
    c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, "CORPORATE PARTICIPANTS"); y -= 18
    for name, rest in [("Lena Ortiz", "Acme Software Corp - Investor Relations"),
                       ("Ravi Menon", "Acme Software Corp - Chief Executive Officer, Director")]:
        c.setFont("Helvetica-Bold", 9); c.drawString(LEFT, y, name)
        c.setFont("Helvetica-Oblique", 9); c.drawString(LEFT + 70, y, rest); y -= 14
    y -= 10
    c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, "CONFERENCE CALL PARTICIPANTS"); y -= 18
    for name, rest in [("Tom Becker", "Northbridge Securities LLC - Analyst"),
                       ("Jamie Cole", "Ridgeway Securities USA LLC - Director")]:
        c.setFont("Helvetica-Bold", 9); c.drawString(LEFT, y, name)
        c.setFont("Helvetica-Oblique", 9); c.drawString(LEFT + 70, y, rest); y -= 14
    y -= 10
    c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, "PRESENTATION"); y -= 20
    for head, text in turns:
        if text is None:
            y -= 10; c.setFont("Helvetica-Bold", 10); c.drawString(LEFT, y, head); y -= 20
            continue
        if y < 160:
            c.showPage(); n += 1; furniture(); y = H - 100
        c.setFont("Helvetica-Bold", 9); c.drawString(LEFT, y, head); y -= 16
        c.setFont("Helvetica", 9)
        for ln in wrap(text, 95):
            if y < 110:
                c.showPage(); n += 1; furniture(); y = H - 100
            c.drawString(LEFT, y, ln); y -= 12
        y -= 8; c.line(LEFT, y, W - LEFT, y); y -= 16
    c.setFont("Helvetica-Bold", 8); c.drawString(LEFT, y - 10, "DISCLAIMER")
    c.setFont("Helvetica", 6)
    c.drawString(LEFT, y - 22, "Example reserves the right to make changes to documents without obligation to notify any person.")
    c.drawString(LEFT, y - 30, "USERS ARE ADVISED TO REVIEW THE COMPANY'S FILINGS BEFORE MAKING ANY INVESTMENT OR")
    c.drawString(LEFT, y - 38, "OTHER DECISIONS.")
    c.save()


if __name__ == "__main__":
    make_text_pdf()
    make_scanned_pdf()
    make_factset_pdf()
    make_lseg_pdf()
    print("written")
