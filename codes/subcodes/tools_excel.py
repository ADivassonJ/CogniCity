"""
Excel input and output with the fast engines.

- Read: 'calamine' (written in Rust), with openpyxl as fallback.
- Write: 'xlsxwriter' row by row, with pandas + openpyxl as fallback.

The cell contents are the same with either. If the fast packages are not
installed everything still works, only more slowly.
"""
import math
import re
from importlib.util import find_spec

import pandas as pd

READ_ENGINE = "calamine" if find_spec("python_calamine") else "openpyxl"
HAS_XLSXWRITER = find_spec("xlsxwriter") is not None
MAX_EXCEL_ROWS = 1_048_576


def read_excel(path, **kwargs):
    return pd.read_excel(path, engine=READ_ENGINE, **kwargs)


def read_table(path, sheet=None):
    """One table (the first one by default), joining the sheets into which write_sheets may have split it."""
    with pd.ExcelFile(path, engine=READ_ENGINE) as book:
        first = sheet if sheet in book.sheet_names else book.sheet_names[0]
        names = [first] + [n for n in book.sheet_names if re.fullmatch(re.escape(first) + r"_part\d+", n)]
        return pd.concat([book.parse(n) for n in names], ignore_index=True)


def write_excel(df, path):
    """One table in one file."""
    write_sheets(path, {'Sheet1': df})


def write_sheets(path, sheets):
    """
    Several tables in one file. sheets: {sheet name: DataFrame}. A table with more rows
    than Excel allows continues in the sheets <name>_part2, <name>_part3...
    """
    rows = MAX_EXCEL_ROWS - 1                 # the first one is the header
    sheets = {name if start == 0 else f"{name}_part{start // rows + 1}": df.iloc[start:start + rows]
              for name, df in sheets.items() for start in range(0, max(len(df), 1), rows)}

    if not HAS_XLSXWRITER:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, df in sheets.items():
                df.to_excel(writer, index=False, sheet_name=name)
        return

    import xlsxwriter
    # constant_memory: each row goes to disk as soon as it is written
    with xlsxwriter.Workbook(str(path), {'constant_memory': True}) as book:
        header = book.add_format({'bold': True, 'border': 1, 'align': 'center', 'valign': 'top'})
        for name, df in sheets.items():
            _write_rows(book.add_worksheet(name), df, header)


def _write_rows(sheet, df, header):
    for c, column in enumerate(df.columns):
        sheet.write_string(0, c, str(column), header)

    columns = []
    for i in range(df.shape[1]):
        values = df.iloc[:, i]
        columns.append(values.astype(object).where(values.notna(), None).tolist())

    for r, row in enumerate(zip(*columns), start=1):
        for c, value in enumerate(row):
            if value is None:
                continue                                  # empty cell
            if isinstance(value, bool):
                sheet.write_boolean(r, c, value)
            elif isinstance(value, (int, float)) and math.isfinite(value):
                sheet.write_number(r, c, value)
            else:
                sheet.write_string(r, c, str(value))
