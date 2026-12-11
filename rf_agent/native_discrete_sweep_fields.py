"""Validate that full fields are saved before probing an HFSS discrete sweep."""
import re
from fractions import Fraction


def require_full_field_points(project_text, sweep, mhz):
    """Check that a discrete single-point or uniform sweep requested the specified field samples."""
    start, end = f"$begin '{sweep}'", f"$end '{sweep}'"
    if project_text.count(start) != 1 or project_text.count(end) != 1:
        raise ValueError("Missing or ambiguous saved field sweep")
    body = project_text.split(start, 1)[1].split(end, 1)[0]
    if not all(re.search(r"(?m)^\s*" + field + r"\s*$", body) for field in ("Type='Discrete'", "SaveFields=true")):
        raise ValueError("Full field storage is required; radiating fields alone do not include the load")
    if re.search(r"(?m)^\s*SaveRadFields=true\s*$",body):
        raise ValueError("Radiating fields alone do not include the load")
    if "RangeType='LinearCount'" in body:
        grid=re.search(r"RangeType='LinearCount'\s+RangeStart='([\d.]+)(GHz|MHz)'\s+RangeEnd='([\d.]+)(GHz|MHz)'\s+RangeCount=(\d+)\b",body)
        if not grid or body.count('RangeType=')!=1 or "$begin 'Subrange'" in body:
            raise ValueError("Ambiguous uniform field sweep")
        a=Fraction(grid[1])*(1000 if grid[2]=='GHz' else 1)
        b=Fraction(grid[3])*(1000 if grid[4]=='GHz' else 1)
        n=int(grid[5])
        if n<1 or not mhz or (b<=a if n>1 else b!=a):
            raise ValueError("Invalid uniform field grid")
        for f in mhz:
            v=Fraction(str(f))
            if not a<=v<=b or (n>1 and ((v-a)*(n-1)/(b-a)).denominator!=1):
                raise ValueError("Requested frequency lies outside the saved field grid")
        return
    if not re.search(r"(?m)^\s*SaveRadFields=false\s*$",body):
        raise ValueError("Missing field-storage mode on the single-point sweep")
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
