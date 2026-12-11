"""Validate that full fields are saved before probing an HFSS discrete sweep."""
import re


def require_full_field_points(project_text, sweep, mhz):
    """Check a saved discrete single-point sweep before attempting a volume or sheet field export."""
    start, end = f"$begin '{sweep}'", f"$end '{sweep}'"
    if project_text.count(start) != 1 or project_text.count(end) != 1:
        raise ValueError("Missing or ambiguous saved field sweep")
    body = project_text.split(start, 1)[1].split(end, 1)[0]
    if not all(re.search(r"(?m)^\s*" + field + r"\s*$", body) for field in ("Type='Discrete'", "SaveFields=true", "SaveRadFields=false")):
        raise ValueError("Full field storage is required; radiating fields alone do not include the load")
    points = {}
    for section in re.split(r"\$begin 'Subrange'", body):
        point = re.search(r"RangeType='SinglePoints'\s+RangeStart='([\d.]+)(GHz|MHz)'\s+RangeEnd='([\d.]+)(GHz|MHz)'\s+SaveSingleField=(true|false)", section)
        if not point:
            raise ValueError("Expected one explicit field-save decision at each discrete point")
        first = float(point[1]) * (1000 if point[2] == "GHz" else 1)
        last = float(point[3]) * (1000 if point[4] == "GHz" else 1)
        if first != last or first in points:
            raise ValueError("Duplicate or non-single field point")
        points[first] = point[5] == "true"
    if not mhz or any(not points.get(f) for f in mhz):
        raise ValueError("Full fields were not requested at all required frequencies")
