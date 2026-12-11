"""Check physical endpoints in saved AEDT boundary records, including after a project reopen."""
import re
import numpy as np


def require_saved_line(raw, boundary, line_type, expected_mm):
    if line_type not in ('IntLine', 'CurrentLine'):
        raise ValueError('Unknown HFSS boundary line type')
    def block(text, name):
        start = "$begin '" + name + "'"
        end = "$end '" + name + "'"
        if start not in text or end not in text.rsplit(start, 1)[1]:
            raise ValueError('Missing saved AEDT block: ' + name)
        return text.rsplit(start, 1)[1].split(end, 1)[0]
    record = block(block(raw, boundary), line_type)
    coordinates = []
    scales = {'': 1., 'mm': 1., 'm': 1000., 'um': .001, 'nm': 1e-6, 'cm': 10., 'mil': .0254, 'in': 25.4}
    for point in re.findall(r"\$begin 'GeometryPosition'(.*?)\$end 'GeometryPosition'", record, re.S):
        xyz = []
        for axis in 'XYZ':
            m = re.search(axis + r"Position='([-+.\deE]+)([a-z]*)'", point)
            if not m or m[2] not in scales:
                raise ValueError('Unsupported saved coordinate on ' + boundary)
            xyz.append(float(m[1]) * scales[m[2]])
        coordinates.append(xyz)
    if (np.shape(coordinates) != (2, 3) or np.shape(expected_mm) != (2, 3) or
            not np.allclose(coordinates, expected_mm, rtol=0, atol=1e-8)):
        raise ValueError(f'{boundary} {line_type} saved endpoints in mm {coordinates} differ from {expected_mm}')
    return coordinates

