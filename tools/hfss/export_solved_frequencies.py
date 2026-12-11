# -*- coding: ascii -*-
"""Export existing HFSS network data at specified frequencies without re-solving or saving."""
import json
import os
import traceback
import ScriptEnv

folder = os.environ['RF_BASIS_EXPORT_DIR']
request = json.load(open(os.path.join(folder, 'request.json')))
status = {'errors': []}
try:
    ScriptEnv.Initialize('Ansoft.ElectronicsDesktop')
    project = oDesktop.OpenProject(request['copy'])
    design = project.SetActiveDesign(request['design'])
    solutions = design.GetModule('Solutions')
    variation = str(design.GetNominalVariation())
    label = request['setup'] + ' : ' + request['sweep']
    if variation.strip() not in [str(s).strip() for s in solutions.GetAvailableVariations(label)]:
        raise ValueError('Nominal solved variation unavailable')
    # In AEDT 2026.1 a list of unit-bearing strings can silently select the default output grid.
    frequencies = [float(hz) for hz in request['hz']]
    filename = os.path.join(folder, 'basis.s2p')
    solutions.ExportNetworkData(variation, [label], 3, filename, frequencies,
                                True, 50, 'S', -1, 1, 15, False, True, False)
    header = [line.strip() for line in open(filename) if line.strip().startswith('#')]
    scale = {'hz': 1, 'khz': 1e3, 'mhz': 1e6, 'ghz': 1e9}[header[0].split()[1].lower()]
    hz = [int(round(float(line.split()[0])*scale)) for line in open(filename)
          if line.strip() and line.lstrip()[0] not in '!#']
    if hz != request['hz']:
        raise ValueError('Unexpected native export frequencies: '+repr(hz))
    status.update(solution=label, variation=variation, frequencies_hz=hz)
except:
    status['errors'].append(traceback.format_exc())
finally:
    if 'project' in globals() and project:
        oDesktop.CloseProject(project.GetName())
    with open(os.path.join(folder, 'export.json'), 'w') as stream:
        json.dump(status, stream, indent=2)
