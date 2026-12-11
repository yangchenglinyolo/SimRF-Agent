"""Compact 5.8 GHz corporate divider and probe-fed array on a 50 mm PCB."""
import argparse
import math
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hfss_common import (configure_setup, create_airbox,
                         ensure_substrate, launch_hfss, publish_artifacts, solve_and_export)
from rf_agent.devices_v3.parametric_hfss import fillet_path, trace_polygon


def build(array, revision, input_match, probe_fold, taper, phase_interfaces, rounded_tee):
    cu, h, bond, top = .035, .508, .101, 1.524
    feed_h = h+bond if array else h
    z = round(-cu-feed_h-cu, 6)
    name = ("phased58" if phase_interfaces else "array58" if array else "corporate58") + f"_r{revision}"
    archive = ROOT/"runs/subarray_20261201"/name
    if archive.exists():
        raise FileExistsError(archive)
    work = Path(mkdtemp(prefix="rfboard_")).resolve()
    if not str(work).isascii() or len(str(work)) > 100:
        raise ValueError(work)
    print(work, flush=True)
    app = launch_hfss(name)
    try:
        m = app.modeler
        ensure_substrate(app)
        dielectric = m.create_box([-25,-25,z+cu], [50,50,h], name="Substrate", material="RO4350B")
        dielectrics = [dielectric.name]
        if array:
            material = app.materials.add_material("RO4450F")
            material.permittivity = 3.52
            material.dielectric_loss_tangent = .004
            dielectrics.extend([
                m.create_box([-25,-25,-cu-bond], [50,50,bond], name="Bondply", material="RO4450F").name,
                m.create_box([-25,-25,0], [50,50,top], name="RadiatingCore", material="RO4350B").name,
            ])
        ground = m.create_box([-25,-25,-cu], [50,50,cu], name="Ground", material="copper")
        ground.solve_inside = False
        trace_w, arm_w = (1.4,.7) if array else (1.1,.6)
        metal = []
        routes = {}
        terminations = []
        exits = []
        interfaces = []

        def polygon_copper(tag, outline):
            conductor = m.create_polyline([[x,y,z] for x,y in outline],cover_surface=True,
                                         close_surface=True,name=tag)
            if not m.sweep_along_vector(conductor.name,[0,0,cu]):
                raise RuntimeError(f"Could not thicken {tag}")
            conductor.material_name = "copper"
            conductor.solve_inside = False
            metal.append(conductor.name)

        def route(tag, points, width, radius=.5):
            radius = max(radius, math.ceil((width/2+.1)*10)/10)
            xy = fillet_path(points, radius) if len(points)>2 else points
            outline = trace_polygon(xy,width)
            polygon_copper(tag,outline)
            routes[tag] = {"path_mm": points, "width_mm": width,
                           "bend_radius_mm": radius if len(points)>2 else 0}

        def pad_and_bridge(tag, to_xy):
            # Electrical sheet and the two solder lands overlap by 0.1 mm each.
            for side in (-1,1):
                corners = [to_xy(1.2,side*.2), to_xy(1.8,side*.7)]
                x0,y0 = (min(v) for v in zip(*corners))
                x1,y1 = (max(v) for v in zip(*corners))
                pad = m.create_box([x0,y0,z],[x1-x0,y1-y0,cu],
                                   name=f"{tag}Pad{'P' if side>0 else 'N'}",material="copper")
                pad.solve_inside = False
                metal.append(pad.name)
            corners = [to_xy(1.2,-.3),to_xy(1.8,.3)]
            x0,y0 = (min(v) for v in zip(*corners))
            x1,y1 = (max(v) for v in zip(*corners))
            start, stop = to_xy(1.5,-.3), to_xy(1.5,.3)
            terminations.append((tag,x0,y0,x1,y1,start,stop))

        input_width = trace_w
        if input_match:
            inner_len, inner_width, outer_len, input_width, stub_width, stub_len = input_match
            junction = round(-25 + outer_len, 1)
            split = round(junction + inner_len, 1)
            route("HighInput", [(0,-25),(0,junction+.1)], input_width)
            route("InputTransformer", [(0,junction-.1),(0,split+.1)], inner_width)
            route("InputLead", [(0,split),(0,-19.9)], trace_w)
            route("InputOpenStub", [(-stub_len,junction),(stub_len,junction)],stub_width)
        else:
            route("HighInput", [(0,-25),(0,-19.9)], trace_w)
        parent_y, child_y = -20, 3.4
        # Turn the two parent arms out and back. The three 90-degree bends
        # shorten the centerline by 3*(2-pi/2)*R.
        parent_end = -16.1
        for sign, suffix in ((-1,"L"),(1,"R")):
            route("ParentArm"+suffix, [(0,parent_y),(sign*2.9,parent_y),
                  (sign*2.9,parent_end-1.1),(sign*1.2,parent_end-1.1),
                  (sign*1.2,parent_end+.1)],arm_w)
            route("FeedToChild"+suffix, [(sign*1.2,parent_end-.1),(sign*1.2,-12.6),
                  (sign*3.1,-12.6),(sign*3.1,child_y),(sign*5.5,child_y)],trace_w)
        pad_and_bridge("Riso1",lambda u,v:(v,parent_end+u))

        child_tee, child_end = 5.4, 12.2 if rounded_tee else 12.0
        for sx, suffix in ((-1,"L"),(1,"R")):
            if not rounded_tee:
                route("ChildTee"+suffix, [(sx*child_tee,child_y-1.2-arm_w/2),
                                          (sx*child_tee,child_y+1.2+arm_w/2)],arm_w)
            pad_and_bridge("Riso"+suffix,lambda u,v:(sx*(child_end+u),child_y+v))
            for sy, end_name in ((-1,"B"),(1,"T")):
                label = suffix+end_name
                outlet_y, probe_y = child_y+sy*1.2, child_y+sy*12.5
                arm = ([(sx*child_tee,child_y),(sx*child_tee,outlet_y),
                        (sx*(child_end+.1),outlet_y)] if rounded_tee else
                       [(sx*(child_tee-.1),outlet_y),(sx*(child_end+.1),outlet_y)])
                route("ChildArm"+label,arm,arm_w)
                output_start = child_end-.1
                if taper:
                    output_start = round(child_end+taper-.1,1)
                    polygon_copper("OutputTaper"+label,[
                        (sx*(child_end-.1),outlet_y-arm_w/2),
                        (sx*(child_end+taper),outlet_y-trace_w/2),
                        (sx*(child_end+taper),outlet_y+trace_w/2),
                        (sx*(child_end-.1),outlet_y+arm_w/2)])
                if array:
                    # Integrate the independently verified two-section transformer
                    # in the straight portion of the output path.
                    outer_end = outlet_y + sy*(.9+4.1)
                    inner_end = outer_end + sy*2.9
                    bend_x = 15.6 if phase_interfaces else 14.5
                    if phase_interfaces:
                        route("PhaseFeed"+label, [(sx*output_start,outlet_y),
                                                  (sx*14.1,outlet_y)],trace_w)
                        interfaces.append((label,sx*14.1,sx*14.6,outlet_y))
                        output_start = 14.6
                    route("OutputBend"+label, [(sx*output_start,outlet_y),
                          (sx*bend_x,outlet_y),(sx*bend_x,outlet_y+sy*1.0)],trace_w)
                    route("MatchOuter"+label, [(sx*bend_x,outlet_y+sy*.9),
                                              (sx*bend_x,outer_end+sy*.1)],2.8)
                    route("MatchInner"+label, [(sx*bend_x,outer_end),
                                              (sx*bend_x,inner_end+sy*.1)],1.8)
                    lead = [(sx*bend_x,inner_end),
                            (sx*bend_x,probe_y),(sx*12.5,probe_y)]
                    if probe_fold:
                        neck = inner_end+sy*1.1
                        elbow = sx*round(bend_x+probe_fold,1)
                        lead = [(sx*bend_x,inner_end),(sx*bend_x,neck),(elbow,neck),
                                (elbow,probe_y),(sx*12.5,probe_y)]
                    route("ProbeLead"+label, lead,trace_w)
                else:
                    route("Output"+label, [(sx*output_start,outlet_y),
                          (sx*14.5,outlet_y),(sx*14.5,probe_y),(sx*12.5,probe_y)],trace_w)
                exits.append((sx*12.5,probe_y,sx,sy,label))

        if array:
            for px,py,sx,sy,label in exits:
                cy = sy*12.5
                patch = m.create_box([px-11.2,cy-6.05,top],[22.4,12.1,cu],
                                     name="Patch"+label,material="copper")
                patch.solve_inside=False
                metal.append(patch.name)
                clear = m.create_cylinder("Z",[px,py,-cu],.45,cu,name="Clear"+label)
                if not m.subtract(ground.name,clear.name,keep_originals=False):
                    raise RuntimeError("Ground clearance cut failed")
                resin=m.create_cylinder("Z",[px,py,-cu],.45,cu,name="Resin"+label,material="RO4450F")
                dielectrics.append(resin.name)
                via=m.create_cylinder("Z",[px,py,z],.175,top+cu-z,name="Probe"+label,material="copper")
                via.solve_inside=False
                capture=m.create_cylinder("Z",[px,py,z],.35,cu,name="Land"+label,material="copper")
                capture.solve_inside=False
                if not m.subtract(dielectrics,via.name,keep_originals=True):
                    raise RuntimeError("Probe bore in laminate failed")
                metal.extend([via.name,capture.name])
        signal = metal[0]
        if not m.unite(metal):
            raise RuntimeError("Corporate trace union failed")
        if array:
            for px,py,sx,sy,label in exits:
                drill=m.create_cylinder("Z",[px,py,z],.15,top+cu-z,name="Drill"+label)
                if not m.subtract(signal,drill.name,keep_originals=False):
                    raise RuntimeError("Plated bore cut failed")

        for tag,x0,y0,x1,y1,start,stop in terminations:
            sheet=m.create_rectangle("XY",[x0,y0,z],[x1-x0,y1-y0],name=tag+"Sheet")
            assignment=app.assign_lumped_rlc_to_sheet(sheet.name,start_direction=[[*start,z],[*stop,z]],
                                                       rlc_type="Serial",resistance=100,name=tag)
            if not assignment:
                raise RuntimeError(tag)

        def port(label,x,y,axis,width=trace_w):
            w = width/2
            lateral = [(x-w,y),(x+w,y)] if axis=="Y" else [(x,y-w),(x,y+w)]
            corners = [[*lateral[0],z],[*lateral[1],z],[*lateral[1],0],[*lateral[0],0]]
            sheet=m.create_polyline(corners,cover_surface=True,close_surface=True,name=label+"Sheet")
            print(label, [v.position for v in sheet.vertices], flush=True)
            if not app.lumped_port(sheet.name,integration_line=[[x,y,-cu/2],[x,y,z+cu/2]],
                                   impedance=50,name=label,renormalize=True):
                raise RuntimeError(label)

        port("P1",0,-25,"Y",input_width)
        if phase_interfaces:
            for i,(_,feed_x,antenna_x,y) in enumerate(interfaces,start=2):
                port(f"P{i}",feed_x,y,"X")
                port(f"P{i+4}",antenna_x,y,"X")
        if not array:
            for i,(x,y,*_) in enumerate(exits,start=2):
                port(f"P{i}",x,y,"X")
        top_z = top+cu if array else 0.0
        create_airbox(app,(-40,-40,z-15,40,40,top_z+15),(-25,-25,25,25),
                      [*dielectrics,signal,ground.name])
        configure_setup(app,center_ghz=5.8,start_ghz=5.7,stop_ghz=5.9,
                        points=3 if phase_interfaces else 11,max_passes=22,sweep_type="Discrete")
        if array:
            app.insert_infinite_sphere(definition="Theta-Phi",phi_start=0,phi_stop=360,phi_step=5,
                                      theta_start=-180,theta_stop=180,theta_step=5,name="InfiniteSphere1")
        port_count = 9 if phase_interfaces else 1 if array else 5
        _, valid=app.validate_full_design(ports=port_count,output_dir=str(work))
        if not valid:
            raise RuntimeError("Native HFSS validation failed")
        data=f"native.s{port_count}p"
        payload={"center_GHz":5.8,"board_mm":[50,50],"stage":"integrated_high_band" if array else "divider",
                 "low_band":"center reserved; low radiator and feed are pending",
                 "bondply_mm":bond if array else None,"common_ground":True,"routes":routes,
                 "probe_positions_mm":[[x,y] for x,y,*_ in exits],"resistor_footprint":"0402 F",
                 "resistor_boundary_ohm":100}
        if input_match:
            payload["input_match_mm"]=input_match
        if probe_fold:
            payload["probe_fold_mm"]=probe_fold
        if taper:
            payload["child_output_taper_mm"]=taper
        if rounded_tee:
            payload["rounded_child_split"]=True
        if phase_interfaces:
            payload["phase_interfaces"]=[
                {"channel":label, "feed_port":f"P{i}", "antenna_port":f"P{i+4}",
                 "reference_planes_mm":[[feed_x,y],[antenna_x,y]]}
                for i,(label,feed_x,antenna_x,y) in enumerate(interfaces,start=2)]
        solve_and_export(app,work,data,payload,name,hpc_cores=4,hpc_tasks=1)
    finally:
        app.release_desktop(close_projects=True,close_desktop=True)
    publish_artifacts(work,archive,name,data)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("divider","array"))
    parser.add_argument("--revision",type=int,default=1)
    parser.add_argument("--input-match",type=float,nargs=6,
                        metavar=("INNER_L","INNER_W","OUTER_L","OUTER_W","STUB_W","STUB_L"))
    parser.add_argument("--probe-fold",type=float,default=0)
    parser.add_argument("--taper",type=float,choices=(0,.6,.8,1.0),default=0)
    parser.add_argument("--phase-interfaces",action="store_true")
    parser.add_argument("--rounded-tee",action="store_true")
    args=parser.parse_args()
    if args.input_match:
        a,b,c,d,e,f=args.input_match
        if (args.mode!="array" or min(args.input_match)<.3 or a+c>4.1 or f>=24
                or any(abs(value*10-round(value*10))>1e-8 for value in args.input_match)):
            parser.error("Input matching geometry must fit the board on the 0.1 mm grid")
    if args.probe_fold and (args.mode!="array" or not 1.8<=args.probe_fold<=3.0
                            or abs(args.probe_fold*10-round(args.probe_fold*10))>1e-8):
        parser.error("Probe fold must fit the copper outline on the 0.1 mm grid")
    if args.phase_interfaces and args.mode!="array":
        parser.error("Phase-shifter reference planes require the assembled board")
    build(args.mode=="array",args.revision,args.input_match,args.probe_fold,args.taper,
          args.phase_interfaces,args.rounded_tee)
