"""Render native HFSS geometry evidence for a four-port branchline archive."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from shapely import build_area
from shapely.geometry import MultiLineString, shape
from shapely.geometry.polygon import orient


COLORS = {"SignalCopper": "#dca94e", "Substrate": "#8eb8a6", "Ground": "#866740"}
EDGE = "#385448"
PORT = "#245eaa"


def _polygons(geom):
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    raise ValueError(f"Expected a nonempty native polygon, received {geom.geom_type}")


def _draw(ax, geom, color, project=None, **kwargs):
    for polygon in _polygons(geom):
        polygon = orient(polygon, sign=1)
        paths = []
        for ring in (polygon.exterior, *polygon.interiors):
            points = np.asarray(ring.coords)
            xy = project(points) if project else points
            codes = [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(xy)-2) + [PlotPath.CLOSEPOLY]
            paths.append(PlotPath(xy, codes))
        ax.add_patch(PathPatch(PlotPath.make_compound_path(*paths), facecolor=color,
                               edgecolor=EDGE, linewidth=.7, **kwargs))


def _face_polygon(face, dims):
    edges = [np.asarray(edge)[:, dims].tolist() for edge in face["edges"]]
    if not edges:
        raise ValueError(f"Native face {face['id']} contains no edges")
    geom = build_area(MultiLineString(edges))
    if geom.is_empty:
        raise ValueError(f"Native face {face['id']} has no closed boundary in this plane")
    return geom


def _at(obj, axis, value):
    return [face for face in obj["faces"] if len(face["points"]) >= 3
            and np.allclose(np.asarray(face["points"])[:, axis], value, rtol=0, atol=1e-6)]


def _section_faces(obj, axis, value):
    dims = [dim for dim in range(3) if dim != axis]
    return [_face_polygon(face, dims) for face in _at(obj, axis, value)]


def _figure(native, title, subtitle):
    fig = Figure(figsize=(8.6, 5.9), dpi=165, facecolor="#fbfcf9")
    FigureCanvasAgg(fig)
    fig.text(.08, .93, title, size=19, color="#1d382d", weight="bold")
    fig.text(.08, .88, subtitle, size=9, color="#3a5a4d")
    fig.text(.08, .03, "AEDT model geometry  /  " + str(native["run_id"]), size=8, color="#597264")
    ax = fig.add_axes([.10, .18, .82, .62], facecolor="#f6f9f5")
    for spine in ax.spines.values():
        spine.set_color("#c3d1c8")
    ax.tick_params(colors="#416050", labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    return fig, ax


def _legend(fig, objects, include_sheet=False, keys=("SignalCopper", "Substrate", "Ground")):
    labels = {"SignalCopper": "Signal", "Substrate": "Substrate", "Ground": "Ground"}
    handles = [Patch(facecolor=COLORS[key], edgecolor=EDGE, linewidth=.5,
                     label=f"{labels[key]} ({objects[key]['material']})") for key in keys]
    if include_sheet:
        handles.append(Line2D([], [], color=PORT, linestyle="--", label="P1 port sheet"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .066), ncol=len(handles),
               frameon=False, handlelength=1.4, columnspacing=1.2, fontsize=8)


def _iso(xyz):
    x, y, z = np.asarray(xyz).T
    return np.column_stack(((x+y) / np.sqrt(2), (-x+y+2*z) / np.sqrt(6)))


def _port_labels(ax, ports, iso=False):
    for name, port in ports.items():
        end = np.asarray(port["line_mm"][-1])
        xy = _iso(end[None])[0] if iso else end[:2]
        left = end[0] < np.mean([p["line_mm"][-1][0] for p in ports.values()])
        dy = -9 if iso and not left else 7
        ax.annotate(name, xy=xy, xytext=(-13 if left else 13, dy), textcoords="offset points",
                    ha="right" if left else "left", va="top" if dy < 0 else "bottom", fontsize=9, color=PORT,
                    arrowprops={"arrowstyle": "-", "color": PORT, "lw": .8})


def render_views(native, out):
    """Create top, equal-axis isometric, and true-scale P1 terminal section PNGs."""
    if native["units"] != "mm":
        raise ValueError("Geometry audit views require native millimetres")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    objects, ports = native["objects"], native["ports"]
    footprint = shape(native["footprint"])
    if footprint.is_empty or not footprint.is_valid:
        raise ValueError("Empty or invalid native copper footprint")
    substrate = objects["Substrate"]
    figures = {}
    fig, ax = _figure(native, "Plan view", "XY projection of signal copper and the substrate outline")
    for geom in _section_faces(substrate, 2, substrate["bounds"][5]):
        _draw(ax, geom, COLORS["Substrate"])
    _draw(ax, footprint, COLORS["SignalCopper"])
    _port_labels(ax, ports)
    ax.autoscale()
    ax.margins(.12)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)")
    ax.grid(True, linewidth=.4, color="#d1ded6")
    _legend(fig, objects, keys=("SignalCopper", "Substrate"))
    figures["top"] = (fig, "hfss_top.png")

    fig, ax = _figure(native, "Isometric view", "Orthographic projection  /  X, Y and Z at the same scale")
    for key in ("Ground", "Substrate", "SignalCopper"):
        obj = objects[key]
        # Draw the outward sides first, then the native top-plane polygons (including
        # the signal's interior hole). Far sides are occluded by the upper plane.
        sides = []
        for face in obj["faces"]:
            points = np.asarray(face["points"])
            if len(points) < 3 or np.ptp(points[:, 2]) < 1e-6:
                continue
            fixed = int(np.argmin(np.ptp(points, axis=0)))
            if np.ptp(points[:, fixed]) > 1e-6:
                raise ValueError("Unsupported non-orthogonal side in the branchline solid")
            dims = [i for i in range(3) if i != fixed]
            geom = _face_polygon(face, dims)
            sides.append((float(np.mean(points[:, 0]-points[:, 1]+points[:, 2])), geom, fixed, points[0,fixed]))
        for _, geom, fixed, value in sorted(sides, key=lambda v:v[0]):
            _draw(ax, geom, COLORS[key], lambda xy: _iso(np.insert(xy, fixed, value, axis=1)))
        height = obj["bounds"][5]
        tops = [footprint] if key == "SignalCopper" else _section_faces(obj, 2, height)
        for geom in tops:
            _draw(ax, geom, COLORS[key], lambda xy: _iso(np.column_stack((xy, np.full(len(xy), height)))))
    _port_labels(ax, ports, iso=True)
    ax.autoscale()
    ax.margins(.12)
    ax.set(xlabel="Isometric horizontal (mm)", ylabel="Isometric vertical (mm)")
    _legend(fig, objects)
    figures["iso"] = (fig, "hfss_isometric.png")

    port = ports["P1"]
    start, end = np.asarray(port["line_mm"])
    cut = float(start[0])
    fig, ax = _figure(native, "P1 terminal section", f"YZ plane at X = {cut:g} mm  /  local detail, Y and Z at the same scale")
    for key in ("Ground", "Substrate", "SignalCopper"):
        shapes = _section_faces(objects[key], 0, cut)
        if not shapes:
            raise ValueError(f"Native {key} does not meet P1 terminal plane")
        for geom in shapes:
            _draw(ax, geom, COLORS[key])
    sheet = _section_faces(objects[port["sheet"]], 0, cut)
    if not sheet:
        raise ValueError("P1 native sheet is missing in its terminal plane")
    for geom in sheet:
        for poly in _polygons(geom):
            ax.plot(*poly.exterior.xy, "--", color=PORT, lw=1.7)
    ax.annotate("", xy=end[1:], xytext=start[1:],
                arrowprops={"arrowstyle": "-|>", "color": PORT, "lw": 1.7, "shrinkA":0, "shrinkB":0})
    box = objects[port["sheet"]]["bounds"]
    width, height = box[4] - box[1], box[5] - box[2]
    ax.set(xlim=(box[1]-.48*width, box[4]+.48*width),
           ylim=(box[2]-.35*height, box[5]+.55*height), xlabel="Y (mm)", ylabel="Z (mm)")
    ax.annotate("Integration line", xy=(start[1:] + end[1:]) / 2,
                xytext=(box[4]-.3*width, box[5]+.24*height), va="center", size=8, color=PORT,
                arrowprops={"arrowstyle": "-", "color": PORT})
    _legend(fig, objects, include_sheet=True)
    figures["section"] = (fig, "hfss_port_section.png")
    paths = {}
    for kind, (fig, filename) in figures.items():
        target = out / filename
        fig.savefig(target)
        paths[kind] = str(target)
        fig.clear()
    return paths
