"""Read the Step 6 Excel form without editing it. Check source text before using labels."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from faithfulness import PRIVATE, ROOT


PROJECT = Path(__file__).resolve().parent
WORKBOOK = PROJECT / "outputs/rio-review-v1/faithfulness_review.xlsx"
RUBRIC = PROJECT / "faithfulness_rubric.json"


def cells(path, tab):
    """Read text cells from the two-sheet review template, ignoring the progress formula."""
    with ZipFile(path) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        if [s.get("name") for s in sheets] != ["Rubric", "Review"]:
            raise ValueError("Expected the original Rubric and Review tabs.")
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")):
                strings.append("".join(t.text or "" for t in item.iterfind(".//{*}t")))
        sheet = ET.fromstring(book.read(f"xl/worksheets/sheet{tab}.xml"))
        values = {}
        for cell in sheet.iterfind(".//{*}c"):
            addr = cell.get("r")
            if cell.find("{*}f") is not None:
                if tab == 2 and addr == "C3":
                    continue
                raise ValueError(f"Unexpected formula in {addr}")
            value = cell.findtext("{*}v", "")
            if cell.get("t") == "s":
                value = strings[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(t.text or "" for t in cell.iterfind(".//{*}t"))
            if value:
                values[addr] = value
    return values


def extract(values, cases, choices):
    """Match case IDs and all five source fields. Never infer missing human labels."""
    labels = {}
    errors = []
    for index, case in enumerate(cases):
        row = 7 + 9 * index
        expected = [case["question"], case["answer"], *case["passages"]]
        if values.get(f"B{row}") != case["id"]:
            errors.append(f"B{row} changed ID")
        for i, text in enumerate(expected, 1):
            if values.get(f"C{row+i}") != text:
                errors.append(f"C{row+i} changed source text")
        label = values.get(f"C{row+6}", "").strip()
        if label not in choices:
            errors.append(f"{case['id']} C{row+6} missing or invalid label")
        labels[case["id"]] = label
    if errors:
        raise ValueError(", ".join(errors))
    return labels


def read_labels():
    """Check rubric and form against the preserved originals and return labels by case."""
    if cells(WORKBOOK, 1) != cells(ROOT / "blank.xlsx", 1):
        raise ValueError("Rubric differs from the original workbook.")
    cases = json.loads((ROOT / "cases.json").read_text())
    rubric = json.loads(RUBRIC.read_text())
    return extract(cells(WORKBOOK, 2), cases, rubric["labels"])


if __name__ == "__main__":
    labels = read_labels()
    print(f"Verified {len(labels)} labels and their source texts.")
    for case in json.loads((PRIVATE / "key.json").read_text())["cases"]:
        if case["phase"] == "calibration":
            print(case["id"], labels[case["id"]])
