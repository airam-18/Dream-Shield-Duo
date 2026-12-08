"""Build publication-style PDF and DOCX copies of the Markdown manuscript."""

from pathlib import Path
import html
import re


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "manuscript.md"
PDF_OUTPUT = HERE / "final_paper.pdf"
DOCX_OUTPUT = HERE / "final_paper.docx"


def clean_inline(text):
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda match: plain_equation(match.group(1)),
        text,
    )
    text = re.sub(
        r"\$([^$]+)\$",
        lambda match: plain_equation(match.group(1)),
        text,
    )
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    return text


def reportlab_inline(text):
    token_pattern = re.compile(
        r"(\\\(.*?\\\)|\*\*.*?\*\*|__.*?__|`.*?`|\*[^*]+\*|\[[^\]]+\]\([^)]+\))"
    )
    rendered = []
    for token in token_pattern.split(text):
        if not token:
            continue
        if token.startswith(r"\(") and token.endswith(r"\)"):
            math_text = inline_math_plain(token[2:-2])
            rendered.append(
                f'<font name="Times-Italic">{math_text}</font>'
            )
        elif token.startswith("**") and token.endswith("**"):
            rendered.append(f"<b>{html.escape(token[2:-2])}</b>")
        elif token.startswith("__") and token.endswith("__"):
            rendered.append(f"<b>{html.escape(token[2:-2])}</b>")
        elif token.startswith("*") and token.endswith("*"):
            rendered.append(f"<i>{html.escape(token[1:-1])}</i>")
        elif token.startswith("`") and token.endswith("`"):
            rendered.append(f'<font name="Courier">{html.escape(token[1:-1])}</font>')
        elif token.startswith("["):
            match = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if match:
                label, url = match.groups()
                rendered.append(
                    f'<link href="{html.escape(url, quote=True)}" color="#1F4E79">'
                    f"{html.escape(label)}</link>"
                )
        else:
            rendered.append(html.escape(token))
    return "".join(rendered)


def plain_equation(expression):
    def group_at(text, start):
        if start >= len(text) or text[start] != "{":
            raise ValueError("Expected a braced LaTeX expression")
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start + 1:index], index + 1
        raise ValueError("Unbalanced braces in LaTeX expression")

    while r"\frac" in expression:
        start = expression.index(r"\frac")
        numerator_start = start + len(r"\frac")
        while numerator_start < len(expression) and expression[numerator_start].isspace():
            numerator_start += 1
        numerator, denominator_start = group_at(expression, numerator_start)
        while denominator_start < len(expression) and expression[denominator_start].isspace():
            denominator_start += 1
        denominator, end = group_at(expression, denominator_start)
        replacement = f"({plain_equation(numerator)}) / ({plain_equation(denominator)})"
        expression = expression[:start] + replacement + expression[end:]

    expression = expression.strip()
    expression = re.sub(r"\\begin\{(?:aligned|cases|array)\}", "", expression)
    expression = re.sub(r"\\end\{(?:aligned|cases|array)\}", "", expression)
    expression = expression.replace(r"\\", " ; ")
    expression = expression.replace(r"\mathbf{1}", "I")
    expression = expression.replace(r"\mathbb{1}", "I")
    expression = expression.replace(r"\left", "").replace(r"\right", "")
    expression = expression.replace(r"\{", "[").replace(r"\}", "]")
    for macro, replacement in (
        ("bar", "bar"),
        ("overline", "mean"),
        ("underline", "min"),
        ("hat", "hat"),
    ):
        expression = re.sub(
            r"\\" + macro + r"\s*([A-Za-z])",
            lambda match: f"{replacement}({match.group(1)})",
            expression,
        )
    macros = (
        ("bar", "bar"),
        ("overline", "mean"),
        ("underline", "min"),
        ("hat", "hat"),
        ("mathcal", ""),
        ("mathbb", ""),
        ("mathrm", ""),
        ("operatorname", ""),
        ("text", ""),
        ("mathbf", ""),
        ("boldsymbol", ""),
        ("left", ""),
        ("right", ""),
    )
    previous = None
    while expression != previous:
        previous = expression
        for macro, replacement in macros:
            pattern = re.compile(r"\\" + macro + r"\{([^{}]*)\}")
            expression = pattern.sub(
                lambda match: (
                    f"{replacement}({match.group(1)})"
                    if replacement in ("bar", "mean", "min", "hat")
                    else match.group(1)
                ),
                expression,
            )

    command_map = {
        r"\sum": "sum ",
        r"\min": "min ",
        r"\max": "max ",
        r"\argmin": "arg min",
        r"\forall": "for all ",
        r"\land": " and ",
        r"\wedge": " and ",
        r"\in": " in ",
        r"\notin": " not in ",
        r"\geq": " >= ",
        r"\ge": " >= ",
        r"\leq": " <= ",
        r"\le": " <= ",
        r"\approx": "~",
        r"\times": " x ",
        r"\cdot": " * ",
        r"\quad": " ",
        r"\qquad": " ",
        r"\,": " ",
        r"\;": " ",
        r"\ ": " ",
        r"\tau": "tau",
        r"\alpha": "alpha",
        r"\rho": "rho",
        r"\Delta": "Delta",
        r"\infty": "infinity",
        r"\arg": "",
        r"\mathcal": "",
        r"\begin": "",
        r"\end": "",
    }
    for command in sorted(command_map, key=len, reverse=True):
        replacement = command_map[command]
        expression = expression.replace(command, replacement)
    expression = re.sub(r"_\{([^{}]*)\}", r"_\1", expression)
    expression = expression.replace("sum _", "sum_").replace("min _", "min_")
    expression = re.sub(r"(_[A-Za-z0-9,]+)(?=I\[)", r"\1 ", expression)
    expression = expression.replace("{", "").replace("}", "")
    expression = expression.replace("\\", "")
    return re.sub(r"\s+", " ", expression).strip()


def inline_math_markup(expression):
    """Convert short LaTeX expressions to ReportLab markup without invented notation."""
    expression = expression.strip()
    expression = re.sub(r"\\mathcal\{([A-Za-z])\}", r"\1", expression)
    expression = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\mathbf\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\mathbb\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\operatorname\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\text\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\boldsymbol\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\hat\s*\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", expression)
    expression = re.sub(r"\\hat\s+([A-Za-z])", lambda m: m.group(1) + "\u0302", expression)
    expression = re.sub(r"\\bar\s*\{([^{}]*)\}", lambda m: m.group(1) + "\u0305", expression)
    expression = re.sub(r"\\bar\s+([A-Za-z])", lambda m: m.group(1) + "\u0305", expression)
    expression = re.sub(r"\\underline\s*\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\underline\s+([A-Za-z])", r"\1", expression)
    expression = re.sub(r"\\Delta", "Delta", expression)

    expression = re.sub(
        r"_\{([^{}]*)\}",
        lambda match: "<sub>" + html.escape(match.group(1).strip()) + "</sub>",
        expression,
    )
    expression = re.sub(
        r"\^\{([^{}]*)\}",
        lambda match: "<super>" + html.escape(match.group(1).strip()) + "</super>",
        expression,
    )
    expression = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", expression)
    expression = re.sub(r"\^([A-Za-z0-9])", r"<super>\1</super>", expression)

    replacements = (
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\left", ""),
        (r"\right", ""),
        (r"\cdot", " * "),
        (r"\times", " x "),
        (r"\land", " and "),
        (r"\wedge", " and "),
        (r"\forall", " for all "),
        (r"\in", " in "),
        (r"\notin", " not in "),
        (r"\geq", " >= "),
        (r"\leq", " <= "),
        (r"\ge", " >= "),
        (r"\le", " <= "),
        (r"\approx", " approx. "),
        (r"\sum", "sum "),
        (r"\min", "min "),
        (r"\max", "max "),
        (r"\operatorname", ""),
        (r"\,", " "),
        (r"\;", " "),
        (r"\tau", "tau"),
        (r"\alpha", "alpha"),
        (r"\rho", "rho"),
        (r"\mathcal", ""),
        (r"\\", " "),
    )
    for source, replacement in replacements:
        expression = expression.replace(source, replacement)
    expression = re.sub(r"\s+", " ", expression).strip()
    return expression


def inline_math_plain(expression):
    expression = expression.strip()

    set_data = r"\{(x_i,y_i)\}_{i=1}^{N_{e,s}}"
    if set_data in expression:
        expression = expression.replace(
            set_data,
            "{(x_i, y_i) | i = 1, ..., N(e,s)}",
        )

    expression = re.sub(r"\\mathcal\{D\}_\{([^{}]*)\}", r"D(\1)", expression)
    expression = re.sub(r"\\mathcal\{([^{}])\}", r"\1", expression)
    expression = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\mathbf\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\boldsymbol\{([^{}]*)\}", r"\1", expression)
    expression = re.sub(r"\\hat\s*\{([^{}]*)\}", r"hat(\1)", expression)
    expression = re.sub(r"\\hat\s+([A-Za-z])", r"hat(\1)", expression)
    expression = re.sub(r"\\bar\s*\{([^{}]*)\}", r"mean \1", expression)
    expression = re.sub(r"\\bar\s+([A-Za-z])", r"mean \1", expression)
    expression = re.sub(r"\\underline\s*\{([^{}]*)\}", r"min \1", expression)
    expression = re.sub(r"\\underline\s+([A-Za-z])", r"min \1", expression)

    expression = re.sub(r"_\{([^{}]*)\}", r"(\1)", expression)
    expression = re.sub(r"\^\{([^{}]*)\}", r" to the power of (\1)", expression)
    expression = re.sub(r"_([A-Za-z0-9])", r"(\1)", expression)
    expression = re.sub(r"\^([A-Za-z0-9])", r" to the power of \1", expression)

    replacements = (
        (r"\left", ""),
        (r"\right", ""),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\in", " in "),
        (r"\notin", " not in "),
        (r"\forall", " for all "),
        (r"\land", " and "),
        (r"\wedge", " and "),
        (r"\geq", " >= "),
        (r"\leq", " <= "),
        (r"\ge", " >= "),
        (r"\le", " <= "),
        (r"\approx", " approx. "),
        (r"\cdot", " * "),
        (r"\times", " x "),
        (r"\sum", "sum "),
        (r"\min", "min "),
        (r"\max", "max "),
        (r"\tau", "tau"),
        (r"\alpha", "alpha"),
        (r"\rho", "rho"),
        (r"\Delta", "Delta"),
        (r"\,", " "),
        (r"\;", " "),
        (r"\ ", " "),
        (r"\mathbb", ""),
        (r"\mathcal", ""),
        (r"\operatorname", ""),
        (r"\\", " "),
    )
    for source, replacement in replacements:
        expression = expression.replace(source, replacement)

    expression = expression.replace("  ", " ").strip()
    return html.escape(expression, quote=False)


def parse_markdown():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            blocks.append(("title", clean_inline(line[2:].strip())))
        elif (
            line.startswith("*")
            and line.endswith("*")
            and not line.startswith("**")
            and all(block[0] in ("title", "subtitle") for block in blocks)
        ):
            blocks.append(("subtitle", clean_inline(line[1:-1].strip())))
        elif (
            line.startswith("**")
            and line.endswith("**")
            and not any(block[0] == "author" for block in blocks)
            and all(block[0] in ("title", "subtitle") for block in blocks)
        ):
            blocks.append(("author", clean_inline(line.strip())))
        elif line.strip() == r"\[":
            equation = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                equation.append(lines[i].strip())
                i += 1
            latex_source = " ".join(equation)
            blocks.append(
                ("equation", plain_equation(latex_source), latex_source)
            )
        elif line.startswith("## "):
            blocks.append(("h1", clean_inline(line[3:].strip())))
        elif line.startswith("### "):
            blocks.append(("h2", clean_inline(line[4:].strip())))
        elif line.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if match:
                blocks.append(("figure", match.group(1), HERE / match.group(2)))
        elif line.startswith("|"):
            table = []
            while i < len(lines) and lines[i].startswith("|"):
                row = [
                    clean_inline(cell.strip())
                    for cell in lines[i].strip().strip("|").split("|")
                ]
                if not all(re.fullmatch(r"[-: ]+", cell) for cell in row):
                    table.append(row)
                i += 1
            blocks.append(("table", table))
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(clean_inline(lines[i][2:].strip()))
                i += 1
            blocks.append(("bullets", items))
            continue
        elif re.match(r"^\d+\.\s", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i]):
                items.append(clean_inline(re.sub(r"^\d+\.\s", "", lines[i])))
                i += 1
            blocks.append(("numbered", items))
            continue
        else:
            paragraph = [line]
            i += 1
            while i < len(lines):
                nxt = lines[i].rstrip()
                if (
                    not nxt
                    or nxt.startswith("#")
                    or nxt.startswith("|")
                    or nxt.startswith("![")
                    or nxt.strip() == r"\["
                ):
                    break
                if nxt.startswith("- ") or re.match(r"^\d+\.\s", nxt):
                    break
                paragraph.append(nxt)
                i += 1
            blocks.append(("paragraph", " ".join(paragraph)))
            continue
        i += 1
    return blocks


def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColorRGB(0.35, 0.35, 0.35)
    canvas.drawCentredString(document.pagesize[0] / 2, 1.15 * 28.3465, str(document.page))
    canvas.restoreState()


def build_docx(blocks):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.section import WD_SECTION
    from docx.shared import Inches, Pt
    from io import BytesIO
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image as PILImage
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.78)
    section.bottom_margin = Inches(0.78)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Title", 19), ("Heading 1", 13), ("Heading 2", 11)):
        style = styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = name != "Title"
        style.font.color.rgb = None

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run._r.addnext(field)

    def render_docx_math(latex_source):
        image_data = BytesIO()
        figure = Figure(figsize=(8, 1.0), dpi=300)
        figure.patch.set_alpha(0)
        canvas = FigureCanvasAgg(figure)
        artist = figure.text(
            0.5,
            0.5,
            f"${latex_source.strip()}$",
            ha="center",
            va="center",
            fontsize=11.5,
            fontfamily="STIXGeneral",
        )
        canvas.draw()
        bounds = artist.get_window_extent(renderer=canvas.get_renderer())
        bounds = bounds.expanded(1.08, 1.35)
        bounds_inches = bounds.transformed(figure.dpi_scale_trans.inverted())
        figure.savefig(
            image_data,
            format="png",
            dpi=300,
            bbox_inches=bounds_inches,
            pad_inches=0.01,
            transparent=True,
        )
        image_data.seek(0)
        with PILImage.open(image_data) as rendered:
            width_inches = rendered.width / 300
        image_data.seek(0)
        return image_data, width_inches

    def add_docx_inline(paragraph, text):
        token_pattern = re.compile(r"(\\\(.*?\\\)|\*\*.*?\*\*|`.*?`)")
        for token in token_pattern.split(text):
            if not token:
                continue
            if token.startswith(r"\(") and token.endswith(r"\)"):
                math_image, width_inches = render_docx_math(token[2:-2])
                max_width = 1.8 if columns_enabled else 3.6
                paragraph.add_run().add_picture(
                    math_image,
                    width=Inches(min(width_inches, max_width)),
                )
            else:
                plain = clean_inline(token)
                if plain:
                    paragraph.add_run(plain)

    columns_enabled = False
    equation_number = 0
    for block in blocks:
        kind = block[0]
        if kind == "h1" and block[1].lower() == "nomenclature" and not columns_enabled:
            section = document.add_section(WD_SECTION.CONTINUOUS)
            section.top_margin = Inches(0.78)
            section.bottom_margin = Inches(0.78)
            section.left_margin = Inches(0.85)
            section.right_margin = Inches(0.85)
            section.footer.is_linked_to_previous = True
            columns = section._sectPr.xpath("./w:cols")
            if columns:
                column_settings = columns[0]
            else:
                column_settings = OxmlElement("w:cols")
                section._sectPr.append(column_settings)
            column_settings.set(qn("w:num"), "2")
            column_settings.set(qn("w:space"), "480")
            columns_enabled = True
        if kind == "title":
            para = document.add_paragraph(style="Title")
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(8)
            para.add_run(block[1])
        elif kind == "subtitle":
            para = document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(8)
            run = para.add_run(block[1])
            run.italic = True
            run.font.name = "Times New Roman"
            run.font.size = Pt(13)
        elif kind == "author":
            para = document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(12)
            run = para.add_run(block[1])
            run.bold = True
            run.font.size = Pt(11)
        elif kind == "h1":
            document.add_heading(block[1], level=1)
        elif kind == "h2":
            document.add_heading(block[1], level=2)
        elif kind == "paragraph":
            para = document.add_paragraph()
            add_docx_inline(para, block[1])
            if block[1].startswith("**"):
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "equation":
            equation_number += 1
            para = document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            math_image, width_inches = render_docx_math(block[2])
            max_width = 3.15 if columns_enabled else 6.15
            para.add_run().add_picture(
                math_image,
                width=Inches(min(width_inches, max_width)),
            )
            para.add_run(f"  ({equation_number})")
        elif kind in ("bullets", "numbered"):
            style = "List Bullet" if kind == "bullets" else "List Number"
            for item in block[1]:
                document.add_paragraph(item, style=style)
        elif kind == "table":
            rows = block[1]
            if not rows:
                continue
            column_count = max(len(row) for row in rows)
            table = document.add_table(rows=len(rows), cols=column_count)
            table.style = "Table Grid"
            table.autofit = True
            for r, row in enumerate(rows):
                for c in range(column_count):
                    cell = table.cell(r, c)
                    cell.text = row[c] if c < len(row) else ""
                    if r == 0:
                        for cell_run in cell.paragraphs[0].runs:
                            cell_run.bold = True
                        shading = OxmlElement("w:shd")
                        shading.set(qn("w:fill"), "DCE6F1")
                        cell._tc.get_or_add_tcPr().append(shading)
            document.add_paragraph()
        elif kind == "figure":
            image_path = block[2]
            if not image_path.is_file():
                raise FileNotFoundError(f"Paper figure not found: {image_path}")
            para = document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            figure_width = 3.15 if columns_enabled else 6.15
            para.add_run().add_picture(str(image_path), width=Inches(figure_width))
            caption = document.add_paragraph(block[1])
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption.paragraph_format.space_after = Pt(8)
    document.save(DOCX_OUTPUT)
    return True


def build_pdf(blocks):
    from io import BytesIO
    from PIL import Image as PILImage
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        PageTemplate,
        NextPageTemplate,
        FrameBreak,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image,
    )

    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "PaperTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontName="Times-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#18324B"),
        spaceAfter=8,
    )
    author = ParagraphStyle(
        "PaperAuthor",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontName="Times-Bold",
        fontSize=10.5,
        leading=13,
        spaceAfter=14,
    )
    subtitle = ParagraphStyle(
        "PaperSubtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontName="Times-Italic",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#40566B"),
        spaceAfter=8,
    )
    h1 = ParagraphStyle(
        "PaperH1",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=12,
        leading=14,
        textColor=colors.HexColor("#18324B"),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    h2 = ParagraphStyle(
        "PaperH2",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=12,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )
    body = ParagraphStyle(
        "PaperBody",
        parent=styles["BodyText"],
        fontName="Times-Roman",
        fontSize=9.1,
        leading=11.0,
        alignment=TA_JUSTIFY,
        firstLineIndent=8,
        spaceAfter=4,
        allowWidows=0,
        allowOrphans=0,
    )
    abstract = ParagraphStyle(
        "PaperAbstract",
        parent=body,
        firstLineIndent=0,
        leftIndent=0.25 * cm,
        rightIndent=0.25 * cm,
        spaceAfter=7,
    )
    keywords = ParagraphStyle(
        "PaperKeywords",
        parent=body,
        firstLineIndent=0,
        fontSize=9,
        spaceAfter=10,
    )
    equation = ParagraphStyle(
        "PaperEquation",
        parent=body,
        alignment=TA_CENTER,
        firstLineIndent=0,
        fontName="Times-Italic",
        fontSize=8.2,
        spaceBefore=3,
        spaceAfter=5,
    )
    equation_number_style = ParagraphStyle(
        "PaperEquationNumber",
        parent=equation,
        alignment=2,
        fontName="Times-Roman",
        fontSize=8,
    )
    caption_style = ParagraphStyle(
        "PaperCaption",
        parent=body,
        alignment=TA_CENTER,
        fontSize=8.5,
        leading=10,
        firstLineIndent=0,
        spaceAfter=8,
    )
    cell_style = ParagraphStyle(
        "PaperCell",
        parent=body,
        alignment=0,
        fontSize=6.6,
        leading=7.8,
        firstLineIndent=0,
        spaceAfter=0,
    )
    header_style = ParagraphStyle(
        "PaperCellHeader",
        parent=cell_style,
        fontName="Times-Bold",
        textColor=colors.HexColor("#18324B"),
    )

    def render_math(latex_source):
        dpi = 300
        import matplotlib as mpl
        mpl.rcParams["mathtext.fontset"] = "stix"
        mpl.rcParams["font.family"] = "STIXGeneral"
        figure = Figure(figsize=(8.5, 1), dpi=dpi)
        figure.patch.set_alpha(0)
        canvas = FigureCanvasAgg(figure)
        artist = figure.text(
            0.5,
            0.5,
            f"${latex_source.strip()}$",
            ha="center",
            va="center",
            fontsize=11.0,
        )
        canvas.draw()
        bounds = artist.get_window_extent(renderer=canvas.get_renderer())
        bounds = bounds.expanded(1.05, 1.25)
        bounds_inches = bounds.transformed(figure.dpi_scale_trans.inverted())
        image_data = BytesIO()
        figure.savefig(
            image_data,
            format="png",
            dpi=dpi,
            bbox_inches=bounds_inches,
            pad_inches=0.01,
            transparent=True,
        )
        image_data.seek(0)
        with PILImage.open(image_data) as rendered:
            width_points = rendered.width * 72 / dpi
            height_points = rendered.height * 72 / dpi
        image_data.seek(0)
        return Image(image_data, width=width_points, height=height_points)

    left_margin = 1.65 * cm
    right_margin = 1.65 * cm
    top_margin = 1.55 * cm
    bottom_margin = 1.55 * cm
    column_gap = 0.55 * cm
    page_width, page_height = A4
    content_width = page_width - left_margin - right_margin
    column_width = (content_width - column_gap) / 2
    front_height = 10.4 * cm
    front_bottom = page_height - top_margin - front_height
    first_column_top = front_bottom - 0.25 * cm
    document = BaseDocTemplate(
        str(PDF_OUTPUT),
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title=next((b[1] for b in blocks if b[0] == "title"), "Research paper"),
        author=next((b[1] for b in blocks if b[0] == "author"), ""),
    )
    front_frame = Frame(
        left_margin,
        front_bottom,
        content_width,
        front_height,
        leftPadding=0,
        rightPadding=0,
        topPadding=2,
        bottomPadding=2,
        id="front",
    )
    first_left = Frame(
        left_margin,
        bottom_margin,
        column_width,
        first_column_top - bottom_margin,
        leftPadding=0,
        rightPadding=0,
        topPadding=2,
        bottomPadding=2,
        id="first-left",
    )
    first_right = Frame(
        left_margin + column_width + column_gap,
        bottom_margin,
        column_width,
        first_column_top - bottom_margin,
        leftPadding=0,
        rightPadding=0,
        topPadding=2,
        bottomPadding=2,
        id="first-right",
    )
    later_left = Frame(
        left_margin,
        bottom_margin,
        column_width,
        page_height - top_margin - bottom_margin,
        leftPadding=0,
        rightPadding=0,
        topPadding=2,
        bottomPadding=2,
        id="later-left",
    )
    later_right = Frame(
        left_margin + column_width + column_gap,
        bottom_margin,
        column_width,
        page_height - top_margin - bottom_margin,
        leftPadding=0,
        rightPadding=0,
        topPadding=2,
        bottomPadding=2,
        id="later-right",
    )
    document.addPageTemplates(
        [
            PageTemplate(
                id="FirstPage",
                frames=[front_frame, first_left, first_right],
                onPage=add_page_number,
            ),
            PageTemplate(
                id="LaterPages",
                frames=[later_left, later_right],
                onPage=add_page_number,
            ),
        ]
    )
    flow = []
    active_section = ""
    columns_started = False
    equation_number = 0
    for block in blocks:
        kind = block[0]
        if kind == "title":
            flow.append(Paragraph(reportlab_inline(block[1]), title))
        elif kind == "subtitle":
            flow.append(Paragraph(reportlab_inline(block[1]), subtitle))
        elif kind == "author":
            flow.append(Paragraph(reportlab_inline(block[1]), author))
        elif kind == "h1":
            if block[1].lower() == "nomenclature" and not columns_started:
                flow.extend([FrameBreak(), NextPageTemplate("LaterPages")])
                columns_started = True
            active_section = block[1].lower()
            flow.append(Paragraph(reportlab_inline(block[1]), h1))
        elif kind == "h2":
            flow.append(Paragraph(reportlab_inline(block[1]), h2))
        elif kind == "paragraph":
            style = abstract if active_section == "abstract" else body
            if active_section == "keywords":
                style = keywords
            flow.append(Paragraph(reportlab_inline(block[1]), style))
        elif kind == "equation":
            equation_number += 1
            math_image = render_math(block[2])
            if math_image.drawWidth > column_width - 0.55 * cm:
                scale = (column_width - 0.55 * cm) / math_image.drawWidth
                math_image.drawWidth *= scale
                math_image.drawHeight *= scale
            numbered_equation = Table(
                [[
                    math_image,
                    Paragraph(f"({equation_number})", equation_number_style),
                ]],
                colWidths=[column_width - 0.55 * cm, 0.55 * cm],
            )
            numbered_equation.setStyle(
                TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ])
            )
            flow.append(numbered_equation)
        elif kind in ("bullets", "numbered"):
            for index, item in enumerate(block[1], 1):
                marker = "• " if kind == "bullets" else f"{index}. "
                flow.append(Paragraph(marker + reportlab_inline(item), body))
        elif kind == "table":
            rows = block[1]
            if not rows:
                continue
            column_count = max(len(row) for row in rows)
            widths = [column_width / column_count] * column_count
            if column_count == 2:
                widths = [column_width * 0.3, column_width * 0.7]
            elif column_count == 4:
                widths = [
                    column_width * 0.46,
                    column_width * 0.18,
                    column_width * 0.18,
                    column_width * 0.18,
                ]
            data = []
            for row_index, row in enumerate(rows):
                style = header_style if row_index == 0 else cell_style
                data.append([
                    Paragraph(reportlab_inline(value), style)
                    for value in (row + [""] * (column_count - len(row)))
                ])
            table = Table(
                data,
                colWidths=widths,
                repeatRows=1,
                hAlign="LEFT",
                splitByRow=1,
            )
            table_commands = [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor("#18324B")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#18324B")),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#18324B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
            for row_index in range(2, len(rows), 2):
                table_commands.append(
                    ("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#F3F6F9"))
                )
            table.setStyle(TableStyle(table_commands))
            flow.extend([table, Spacer(1, 7)])
        elif kind == "figure":
            image_path = block[2]
            if not image_path.is_file():
                raise FileNotFoundError(f"Paper figure not found: {image_path}")
            image = Image(str(image_path))
            max_width = column_width
            max_height = 6.2 * cm
            ratio = min(max_width / image.drawWidth, max_height / image.drawHeight)
            image.drawWidth *= ratio
            image.drawHeight *= ratio
            flow.extend([image, Paragraph(reportlab_inline(block[1]), caption_style)])

    document.build(flow)
    return True


def main():
    blocks = parse_markdown()
    build_pdf(blocks)
    build_docx(blocks)
    print(f"PDF: {PDF_OUTPUT}")
    print(f"DOCX: {DOCX_OUTPUT}")


if __name__ == "__main__":
    main()
