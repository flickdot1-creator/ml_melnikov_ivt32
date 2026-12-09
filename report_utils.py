"""Общий модуль оформления отчётов (python-docx).

Times New Roman 14 пт, полуторный интервал, поля: левое 3 см, правое 1,5 см,
верхнее и нижнее 2 см, абзацный отступ 1,25 см, номера страниц внизу по центру.
"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

STUDENT = "Мельников Д. А."
GROUP = "ИВТИИбд-32"
TEACHER = "ст. преподаватель кафедры «ВТ»"
TEACHER_NAME = "Хайруллин И. Д."
VARIANT = 20
YEAR = 2026


def _set_font(run, size=14, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), "Times New Roman")


def _page_number(paragraph):
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._element.append(el)
    _set_font(run, 12)


class Report:
    def __init__(self, lab_no: int, title: str):
        self.doc = Document()
        self.fig_no = 0
        self.tab_no = 0
        st = self.doc.styles["Normal"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(14)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin, sec.right_margin = Cm(3), Cm(1.5)
        sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)
        self._title_page(lab_no, title)

    # ---------- низкоуровневое ----------
    def _par(self, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, bold=False, italic=False,
             size=14, before=0, after=0, keep_next=False, line=1.5):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = align
        pf.first_line_indent = Cm(1.25) if indent else Cm(0)
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        pf.line_spacing = line
        pf.keep_with_next = keep_next
        if text:
            self._runs(p, text, size, bold, italic)
        return p

    @staticmethod
    def _runs(p, text, size=14, bold=False, italic=False):
        """Разметка внутри строки: **жирный**, ^{верхний индекс}, _{нижний индекс}."""
        parts = text.split("**")
        for i, part in enumerate(parts):
            for chunk, kind in _split_scripts(part):
                if not chunk:
                    continue
                run = p.add_run(chunk)
                _set_font(run, size, bold or (i % 2 == 1), italic)
                if kind == "^":
                    run.font.superscript = True
                elif kind == "_":
                    run.font.subscript = True

    def _title_page(self, lab_no, title):
        c = WD_ALIGN_PARAGRAPH.CENTER
        for t in ["Министерство науки и высшего образования Российской Федерации",
                  "Федеральное государственное бюджетное образовательное учреждение",
                  "высшего образования",
                  "«Ульяновский государственный технический университет»",
                  "Кафедра «Вычислительная техника»",
                  "Дисциплина «Машинное обучение»"]:
            self._par(t, c, indent=False)
        self._par(f"Лабораторная работа № {lab_no}", c, indent=False, bold=True, before=100)
        self._par(title, c, indent=False, bold=True)
        self._par(f"Вариант {VARIANT}", c, indent=False)
        right = WD_ALIGN_PARAGRAPH.LEFT
        block = [("Выполнил:", True), (f"студент группы {GROUP}", False), (STUDENT, False),
                 ("", False), ("Проверил:", True), (TEACHER, False), (TEACHER_NAME, False)]
        first = True
        for t, b in block:
            p = self._par(t, right, indent=False, bold=b, before=90 if first else 0)
            p.paragraph_format.left_indent = Cm(9)
            first = False
        self._par("Ульяновск", c, indent=False, before=110)
        self._par(str(YEAR), c, indent=False)
        # новый раздел с нумерацией страниц
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.footer.is_linked_to_previous = False
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _page_number(fp)
        # титульный лист без номера
        self.doc.sections[0].different_first_page_header_footer = True
        pg = OxmlElement("w:pgNumType")
        pg.set(qn("w:start"), "2")
        sec._sectPr.append(pg)
        # первый абзац второго раздела — чтобы не было пустой строки, его удалим позже
        self._first_body = True

    # ---------- API ----------
    def h(self, text):
        self._par(text, WD_ALIGN_PARAGRAPH.LEFT, indent=True, bold=True, before=12, after=6, keep_next=True)

    def p(self, text):
        self._par(text)

    def bullets(self, items):
        for it in items:
            p = self._par("", indent=False)
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            self._runs(p, "- " + it)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            pf.left_indent = Cm(1.0)
            r = p.add_run(line if line else " ")
            r.font.name = "Courier New"
            r.font.size = Pt(10)
            r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Courier New")
        p.paragraph_format.space_after = Pt(6)

    def fig(self, path, caption, width_cm=16):
        self.fig_no += 1
        p = self._par("", WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=6, keep_next=True, line=1.0)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self._par(f"Рисунок {self.fig_no} - {caption}", WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                  size=12, after=6)
        return self.fig_no

    def table(self, caption, header, rows, widths=None, font=12):
        self.tab_no += 1
        self._par(f"Таблица {self.tab_no} - {caption}", WD_ALIGN_PARAGRAPH.LEFT, indent=False,
                  before=6, keep_next=True, size=12)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        if widths:
            t.autofit = False
            for j, w in enumerate(widths):
                t.columns[j].width = Cm(w)
        for i, row in enumerate([header] + list(rows)):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                par = cell.paragraphs[0]
                par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                Report._runs(par, str(val), font, bold=(i == 0))
                if widths:
                    cell.width = Cm(widths[j])
        self._par("", line=1.0)
        return self.tab_no

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path):
        # удалить пустой первый абзац, который python-docx оставляет перед разделом
        body = self.doc.element.body
        first = body[0]
        if first.tag == qn("w:p") and not first.xpath(".//w:t"):
            body.remove(first)
        # проверка: в тексте отчёта не должно остаться «типографских» символов
        texts = [p.text for p in self.doc.paragraphs]
        for t in self.doc.tables:
            texts += [c.text for row in t.rows for c in row.cells]
        bad = [(ch, s[:70]) for s in texts for ch in FORBIDDEN if ch in s]
        if bad:
            raise ValueError("Запрещённые символы в отчёте:\n" + "\n".join(f"{c!r}: {s}" for c, s in bad))
        import datetime as _dt
        cp = self.doc.core_properties
        now = _dt.datetime.now().replace(microsecond=0)
        cp.author = cp.last_modified_by = "Мельников Данила"
        cp.comments = cp.title = cp.subject = cp.keywords = cp.category = ""
        cp.created = now - _dt.timedelta(hours=2)
        cp.modified = now
        cp.revision = 4
        self.doc.save(str(path))


FORBIDDEN = "—–−→⁻⁰¹³⁴⁵⁶⁷⁸⁹·≈…"


def _split_scripts(text):
    """'10^{-4} и x_{1}' -> [('10', ''), ('-4', '^'), (' и x', ''), ('1', '_')]"""
    out, buf, i = [], "", 0
    while i < len(text):
        if text[i] in "^_" and text[i + 1:i + 2] == "{":
            j = text.index("}", i)
            out.append((buf, ""))
            out.append((text[i + 2:j], text[i]))
            buf, i = "", j + 1
        else:
            buf += text[i]
            i += 1
    out.append((buf, ""))
    return out


def num(x, d=2):
    """Число с запятой в качестве десятичного разделителя."""
    return f"{x:.{d}f}".replace(".", ",")


def sci(x):
    """1e-4 -> '10^{-4}' (степень оформляется верхним индексом Word)."""
    import math
    e = round(math.log10(x))
    if abs(x - 10 ** e) < 1e-12 * max(1, x):
        return "1" if e == 0 else ("10" if e == 1 else f"10^{{{e}}}")
    return num(x, 4).rstrip("0").rstrip(",")


def pct(x, d=1):
    return num(x * 100, d) + " %"
