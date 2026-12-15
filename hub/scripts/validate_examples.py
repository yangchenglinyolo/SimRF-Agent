"""Validate JSON Schema 2020-12 and minimal cross-object/data integrity."""
from pathlib import Path
import sys,json,hashlib,math
from jsonschema import Draft202012Validator
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 for p in sorted((ROOT/'schemas').glob('*.schema.json')):
  Draft202012Validator.check_schema(read(p))
 examples=list(sorted((ROOT/'examples').glob('*.json')))
 for p in examples:
  name=p.name.split('.')[0]
  schema=read(ROOT/'schemas'/f'{name}.schema.json')
  Draft202012Validator(schema).validate(read(p))
  print('PASS schema',p.name)
 design=read(ROOT/'examples/DesignSpec.json')
 port_order=[p['port'] for p in design['ports']]
 assert port_order==[1,2,3,4]
 for variant in ('before','after'):
  res=read(ROOT/'examples'/f'SimulationResult.{variant}.json')
  rep=read(ROOT/'examples'/f'FeedbackReport.{variant}.json')
  geom=read(ROOT/'examples'/f'GeometrySpec.{"v0" if variant=="before" else "v1"}.json')
  assert res['geometry_id']==geom['id']
  assert res['design_id']==geom['design_id']==rep['design_id']==design['id']
  assert rep['result_id']==res['id']
  assert [p['port'] for p in res['ports']]==port_order
  file=ROOT/res['touchstone']['path']
  assert file.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==res['touchstone']['sha256']
  vals=[]
  for line in file.read_text().splitlines():
   if line.startswith(('!','#')) or not line.strip():continue
   tokens=[float(t) for t in line.split()]
   assert len(tokens)==33, '4-port Touchstone 1.0 RI requires 1 frequency and 32 S-value floats'
   vals.append(tokens)
  assert len(vals)==res['frequency_points']==61
  assert vals[0][0]<=design['frequency_bands_ghz'][0][0] and vals[-1][0]>=design['frequency_bands_ghz'][0][1]
  assert all(vals[i][0]<vals[i+1][0] for i in range(len(vals)-1))
  # Check reported values from S11 S41 S21 S31, all freq points constant in this synthetic fixture.
  fs=[row for row in vals if 3.3-1e-7<=row[0]<=3.7+1e-7]
  s11=complex(fs[0][1],fs[0][2]); s21=complex(fs[0][3],fs[0][4]);s31=complex(fs[0][5],fs[0][6]);s41=complex(fs[0][7],fs[0][8])
  computed={'s11_db':20*math.log10(abs(s11)),'s41_db':20*math.log10(max(abs(s41),1e-16)),'amplitude_imbalance_db':abs(20*math.log10(abs(s21/s31))),'quadrature_error_deg':abs(((math.degrees(math.atan2((s31/s21).imag,(s31/s21).real))-90+180)%360)-180)}
  for metric in rep['metrics']:
   assert abs(metric['worst_value']-computed[metric['metric']])<1e-5,metric['metric']
   assert metric['passed']==(metric['worst_value']<=metric['threshold']+1e-8)
  assert rep['all_constraints_passed']==all(m['passed'] for m in rep['metrics'])
  print('PASS integrity', variant)
 print('PASS: all schema and synthetic fixture checks')
if __name__=='__main__':
 try:main()
 except Exception as exc:print(f'FAIL: {exc}',file=sys.stderr);raise
