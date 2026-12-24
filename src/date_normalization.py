
import re
import pandas as pd
from datetime import datetime





def parse_date_options(value):
    """
    Parse an incorporation date and return all valid interpretations.

    Returns a set of (year, month, day) tuples.
    Ambiguous dates retain both interpretations.
    """

    # Handle missing values
    if pd.isna(value):
        return set()

    # Clean the input
    value = str(value).strip()

    # Ignore placeholders
    if not value or value in {"-", "0000-00-00", "0000"}:
        return set()

    # Case 1: Year only (e.g. 2020)
    if re.fullmatch(r"\d{4}", value):
        year = int(value)

        if year == 0:
            return set()

        return {(year, None, None)}

    # Case 2: Numeric dates (e.g. 15/03/2020)
    match = re.fullmatch(
        r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})",
        value
    )

    if match:
        first, second, year = map(int, match.groups())
        results = set()

        # Interpretation 1: DD/MM/YYYY
        if 1 <= first <= 31 and 1 <= second <= 12:
            try:
                datetime(year, second, first)
                results.add((year, second, first))
            except ValueError:
                pass

        # Interpretation 2: MM/DD/YYYY
        if 1 <= first <= 12 and 1 <= second <= 31:
            try:
                datetime(year, first, second)
                results.add((year, first, second))
            except ValueError:
                pass

        return results

    # Case 3: Common textual date formats
    formats = [
        "%d %b %Y",
        "%d %B %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%Y-%m-%d"
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(value, fmt)
            return {(parsed.year, parsed.month, parsed.day)}
        except ValueError:
            continue

    # Unknown or invalid date
    return set()
