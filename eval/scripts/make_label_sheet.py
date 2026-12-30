"""Build an Excel sheet for labelling news pairs, with a column that points out broken rules.

The sheet is filled by hand. Its Check column holds the rules of `kyc.evaluation.labels.rule_slip`
as a formula, so it works without Python.
"""

import argparse
import csv
from pathlib import Path

from common import ROOT
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from kyc.evaluation import labels

NAVY = "1F3864"
WHITE, GREY, YELLOW = (PatternFill("solid", fgColor=c) for c in ("FFFFFF", "EDEDED", "FFFF99"))
ORANGE, GREEN = (PatternFill("solid", bgColor=c) for c in ("F8CBAD", "C6E0B4"))
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

COLUMNS = {
    "No.": 9,
    "Company": 15,
    "Article A (older)": 42,
    "Article B": 42,
    "Q1: Is A really about this company?": 15,
    "Q1: Is B really about this company?": 15,
    "Q2: Same incident?": 13,
    "Q3: Stage of A": 14,
    "Q3: Stage of B": 14,
    "Q4: What does B add to A?": 14,
    "Check (rules only)": 27,
    "Notes (optional)": 24,
}
EXAMPLE = (
    "Example",
    "Halden Motors",
    "Halden Motors is accused of hiding brake faults in its vans.",
    "Police have opened an investigation into Halden Motors over hidden brake faults in its vans.",
    "yes",
    "yes",
    "same",
    "allegation",
    "investigation",
    "follow_up",
)
EXAMPLE_NOTE = "Same brake faults, later stage"

INTRO = (
    "Read each pair of short articles and answer in the yellow cells of the next sheet. "
    "Click a yellow cell to see what the answers mean, then pick one from the list.",
    "Use only what the articles say. Work alone. Pick not_sure when the words do not tell you.",
)
SKIP_RULE = (
    ("Q1 is not yes for both", "Q2 is skip and Q4 is skip"),
    ("Q2 is not same", "Q4 is skip"),
    ("Always answer", "Q1 and Q3"),
)
TRICKY = (
    ("Found guilty", "Q3 is penalty. Use cleared only when it ended well for the company"),
    ("Arrest over the company's acts", "Q3 is investigation"),
    ("Arrest, no reason given", "Q3 is none, so Q2 is not_sure"),
    (
        "Joke about the company",
        "Q1 is yes and Q3 is none, so Q2 is not_sure. Write satire in Notes",
    ),
    ("Two regulators, one wrongdoing", "Q2 is same. A second fine is a follow_up"),
    ("Same problem, new place or time", "Q2 is different"),
    ("Q1 is other_company", "Q3 is about the business in that article"),
)
CHECK_NOTE = (
    "The Check column tells you when two answers in a row contradict each other. Read both "
    "articles again before you change anything: the earlier answer may be the wrong one. "
    "Complete does not mean right."
)
# Shown on the first page and as the tip on each yellow cell. Excel allows 255 characters per tip.
ABOUT = {
    "yes": "The company, its boss or its staff are a main subject of the story",
    "mentioned": "Take the company out and the story still makes sense",
    "other_company": "A different business with the same or a similar name",
}
INCIDENT = {
    "same": "You can point to words showing it is the same wrongdoing",
    "different": "You can point to words showing a separate act, place or time",
    "not_sure": "The words do not tell you, or a Q3 stage is none",
    "skip": "A Q1 answer is not yes",
}
STAGES = {
    "allegation": "Someone accuses the company",
    "investigation": "Authorities look into it or make arrests",
    "charge": "A formal charge or a lawsuit",
    "penalty": "Fined, convicted, settled or banned",
    "cleared": "Not guilty, or case dropped",
    "none": "No wrongdoing is reported",
}
RELATION = {
    "copy": "The text is the same or nearly the same",
    "rewrite": "Different words, but B has no new fact",
    "independent": "B has its own witness, number or quote",
    "follow_up": "B reports a later stage, fine or ruling",
    "not_sure": "You cannot tell",
    "skip": "Q2 is not same",
}
HELP = (ABOUT, ABOUT, INCIDENT, STAGES, STAGES, RELATION)
SECTIONS = (
    ("Q1. Is the article really about this company?", ABOUT),
    (
        "Q2. Is it the same incident? (one company and one wrongdoing, from accusation to fine)",
        INCIDENT,
    ),
    ("Q3. What is the latest stage the article reports? (always answer)", STAGES),
    ("Q4. What does article B add to article A? (A is the older one)", RELATION),
)


def check_formula(row: int) -> str:
    """`rule_slip` for one row of answers in columns E to J, as an Excel formula."""
    q1, q2, a, b, q4 = f"E{row}:F{row}", f"G{row}", f"H{row}", f"I{row}", f"J{row}"
    every = f"E{row}:J{row}"
    order = ",".join(f'"{stage}"' for stage in labels.STAGES)
    later = f"MATCH({b},{{{order}}},0)>MATCH({a},{{{order}}},0)"
    rules = (
        (f"COUNTA({every})=0", ""),
        (
            f'AND(COUNTA({q1})>COUNTIF({q1},"yes"),{q2}<>"",{q2}<>"skip")',
            labels.Q2_MUST_SKIP,
        ),
        (f'AND(COUNTIF({q1},"yes")=2,{q2}="skip")', labels.Q2_CANNOT_SKIP),
        (
            f'AND(COUNTIF({a}:{b},"none")>0,OR({q2}="same",{q2}="different"))',
            labels.Q2_NOT_SURE,
        ),
        (f'AND({q2}<>"",{q2}<>"same",{q4}<>"",{q4}<>"skip")', labels.Q4_MUST_SKIP),
        (f'AND({q2}="same",{q4}="skip")', labels.Q4_CANNOT_SKIP),
        (
            f'AND({q2}="same",{q4}<>"",{q4}<>"follow_up",IFERROR({later},FALSE))',
            labels.Q4_FOLLOW_UP,
        ),
    )
    formula = f'IF(COUNTA({every})<6,"{labels.MISSING}"&(6-COUNTA({every})),"{labels.COMPLETE}")'
    for condition, message in reversed(rules):
        formula = f'IF({condition},"{message}",{formula})'
    return f"={formula}"


def fill_start(sheet: Worksheet, title: str) -> None:
    """The instructions page."""
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width, sheet.column_dimensions["B"].width = 34, 78
    row = 0

    def line(text: str, size: int = 11, bold: bool = False, height: int = 32) -> None:
        nonlocal row
        row += 1
        sheet.merge_cells(start_row=row, end_row=row, start_column=1, end_column=2)
        cell = sheet.cell(row, 1, text)
        cell.font = Font(name="Arial", size=size, bold=bold, color=NAVY if bold else None)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[row].height = height

    def table(entries: list[tuple[str, str]]) -> None:
        nonlocal row
        for name, meaning in entries:
            row += 1
            sheet.cell(row, 1, name).font = Font(name="Arial", size=11, bold=True)
            sheet.cell(row, 2, meaning).font = Font(name="Arial", size=11)
            sheet.row_dimensions[row].height = 17

    line(title, size=16, bold=True, height=28)
    for text in INTRO:
        line(text)
    line("The skip rule", size=12, bold=True, height=26)
    table(list(SKIP_RULE))
    for heading, answers in SECTIONS:
        line(heading, size=12, bold=True, height=26)
        table(list(answers.items()))
    line("Tricky cases", size=12, bold=True, height=26)
    table(list(TRICKY))
    line("The Check column", size=12, bold=True, height=26)
    line(CHECK_NOTE, height=48)
    sheet.page_setup.fitToHeight = 1
    sheet.sheet_properties.pageSetUpPr.fitToPage = True


def fill_pairs(sheet: Worksheet, pairs: list[dict[str, str]]) -> None:
    """The page with the articles, the answer cells and the Check column."""
    first, last = 4, 3 + len(pairs)
    sheet.sheet_view.showGridLines = False
    sheet.merge_cells("A1:B1")
    sheet.row_dimensions[1].height = 24
    sheet["A1"], sheet["D1"] = (
        "Your name:",
        "Fill in the yellow cells. Row 3 is a finished example.",
    )
    sheet["K1"] = f'=COUNTIF(K{first}:K{last},"{labels.COMPLETE}")&" of {len(pairs)} rows complete"'
    for name in ("A1", "K1"):
        sheet[name].font = Font(name="Arial", size=11, bold=True)
    sheet["D1"].font = sheet["C1"].font = Font(name="Arial", size=11)
    sheet["C1"].fill, sheet["C1"].border = YELLOW, BOX
    sheet["C1"].protection = Protection(locked=False)

    for column, (heading, width) in enumerate(COLUMNS.items(), start=1):
        cell = sheet.cell(2, column, heading)
        cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY)
        sheet.column_dimensions[cell.column_letter].width = width
    for column, text in enumerate(EXAMPLE, start=1):
        sheet.cell(3, column, text)
    sheet.cell(3, 12, EXAMPLE_NOTE)
    for row, pair in enumerate(pairs, start=first):
        for column, name in enumerate(("example", "company", "article_a", "article_b"), start=1):
            sheet.cell(row, column, pair[name])
    for row in range(2, last + 1):
        sheet.row_dimensions[row].height = 48 if row == 2 else 62
        for column in range(1, len(COLUMNS) + 1):
            cell = sheet.cell(row, column)
            cell.border = BOX
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            if row == 2:
                continue
            answer = 5 <= column <= 10 or column == 12
            cell.font = Font(name="Arial", size=10)
            cell.fill = GREY if row == 3 else YELLOW if answer else WHITE
            cell.protection = Protection(locked=row == 3 or not answer)
        if row > 2:
            sheet.cell(row, 11, check_formula(row))

    for letter, answers in zip("EFGHIJ", HELP, strict=True):
        choice = DataValidation(type="list", formula1=f'"{",".join(answers)}"', allow_blank=True)
        choice.error, choice.errorTitle = (
            "Please choose an answer from the list.",
            "Not in the list",
        )
        choice.prompt = "\n".join(f"{name}: {meaning}" for name, meaning in answers.items())
        choice.showErrorMessage = choice.showInputMessage = True
        choice.add(f"{letter}{first}:{letter}{last}")
        sheet.add_data_validation(choice)
    for area, formula, fill in (
        (f"G{first}:G{last}", f'ISNUMBER(SEARCH("so Q2",$K{first}))', ORANGE),
        (f"J{first}:J{last}", f'ISNUMBER(SEARCH("so Q4",$K{first}))', ORANGE),
        (f"K{first}:K{last}", f'ISNUMBER(SEARCH("so Q",$K{first}))', ORANGE),
        (f"K{first}:K{last}", f'$K{first}="{labels.COMPLETE}"', GREEN),
    ):
        sheet.conditional_formatting.add(area, FormulaRule(formula=[formula], fill=fill))

    sheet.freeze_panes = "C3"
    # No password: this only stops the articles and formulas from being typed over by accident.
    sheet.protection.sheet = True
    sheet.protection.formatColumns = sheet.protection.formatRows = False
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToHeight = 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="CSV with example, company, article_a, article_b")
    parser.add_argument("sheet", type=Path, help="Excel file to write")
    parser.add_argument("--title", default="News labelling")
    args = parser.parse_args()
    with (ROOT / args.pairs).open(encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))
    book = Workbook()
    fill_start(book.active, args.title)
    book.active.title = "Start here"
    fill_pairs(book.create_sheet("Pairs"), pairs)
    book.active = 0
    book.save(ROOT / args.sheet)
    print(f"{len(pairs)} pairs -> {args.sheet}")


if __name__ == "__main__":
    main()
