"""Assemble native corrected exports into the original joint-inference layout.

No spectra, normalization, uncertainties or experimental data are recalculated.
Only prediction columns are joined/relabelled and the verified joint Design is
restored. Source hashes and exact numeric-token correspondence are recorded.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

SOURCES = [
    'campaigns/20261110-production-wave01/completion-20261113/tables',
    'campaigns/20261113-production-wave02/completion-20261115/tables',
    'campaigns/20261118-production-wave03/completion-20261120/reconcile-20261119/final-wave03/output/tables',
    'campaigns/20261118-production-wave04/completion-20261120/reconcile-20261120/final-wave04/output/tables',
    'completion-20261123/evidence/20261120-wave05/recovery-20261122/final-wave05/output/tables',
    'completion-20261123/evidence/20261122-wave06/final-wave06/output/tables',
]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def matrix(path):
    return [line.split() for line in path.read_text().splitlines()
            if line.strip() and not line.startswith('#')]

def values(path):
    return [[float(x) for x in row] for row in matrix(path)]

def design_ids(path):
    return [int(x) for x in next(line.split(':', 1)[1]
        for line in path.read_text().splitlines() if line.startswith('# Design point indices')).split()]

def prediction_ids(path):
    labels = next(line.split()[1:] for line in path.read_text().splitlines()
                  if line.startswith('# design_point'))
    assert all(re.fullmatch(r'design_point\d+', x) for x in labels)
    return [int(x.removeprefix('design_point')) for x in labels]

def assemble(campaign, legacy, output):
    assert not output.exists(), 'Refusing to overwrite an existing input snapshot'
    roots = [campaign / name for name in SOURCES]
    bundle_file = campaign / 'campaigns/20261110-baseline40-review/bundle/design_points.csv'
    bundle = {int(row['design_index']): row for row in csv.DictReader(bundle_file.open())}
    expected_ids = list(range(40))
    original_design = legacy / 'Design/Design__exponential.dat'
    assert design_ids(original_design) == expected_ids
    coordinates = values(original_design)
    assert coordinates == [[float(bundle[i+1][name]) for name in
        ('AlphaS', 'nucleon_width', 'normalization')] for i in expected_ids]
    manifest = {'schema_version': 1, 'campaign': 'corrected-baseline40',
        'native_source_project': 'jetscape-coefficient-rerun',
        'original_design_ids': expected_ids,
        'parameter_names': ['AlphaS', 'nucleon_width', 'normalization'],
        'native_bundle_to_original_offset': -1,
        'hydro_backgrounds_per_design': 96, 'hard_events_per_design': 552000,
        'native_source_sha256': {},
        'joint_bundle_sha256': digest(bundle_file),
        'legacy_joint_design_sha256': digest(original_design),
        'source_group_ids': [], 'data_comparison_to_legacy': {},
        'fixed_hard_parameters': {k: float(bundle[1][k]) for k in ('Q0','C1','C2','Tau0','C3')},
        'grid_max_fm_by_original_id': {str(i): 15 if i < 8 else 20 for i in expected_ids}}
    all_ids = []
    data_names = {p.name for p in (roots[0]/'Data').glob('*.dat')}
    prediction_names = {p.name for p in (roots[0]/'Prediction').glob('*.dat')}
    assert len(data_names) == 40 and len(prediction_names) == 80
    ids_by_root = []
    for root in roots:
        assert {p.name for p in (root/'Data').glob('*.dat')} == data_names
        assert {p.name for p in (root/'Prediction').glob('*.dat')} == prediction_names
        ids = design_ids(root/'Design/Design__exponential.dat')
        assert len(ids) == len(set(ids))
        assert values(root/'Design/Design__exponential.dat') == [[float(bundle[i][k])
            for k in ('AlphaS','Q0','C1','C2','Tau0','C3')] for i in ids]
        ids_by_root.append(ids); all_ids += ids
        manifest['source_group_ids'].append({'tables': str(root.relative_to(campaign)), 'bundle_ids': ids})
        for path in sorted(root.rglob('*.dat')):
            manifest['native_source_sha256'][str(path.relative_to(campaign))] = digest(path)
    assert sorted(all_ids) == list(range(1,41)) and len(set(all_ids)) == 40
    prepared = {}
    for name in sorted(data_names):
        source = roots[0]/'Data'/name
        data = values(source)
        assert all(len(row)==4 and all(math.isfinite(x) for x in row) and row[3]>=0 for row in data)
        assert all(values(root/'Data'/name)==data for root in roots)
        old = legacy/'Data'/name
        manifest['data_comparison_to_legacy'][name] = old.exists() and values(old)==data
    for name in sorted(prediction_names):
        per_column = {}; prefix = None; nrows = None
        for root, ids in zip(roots, ids_by_root):
            path=root/'Prediction'/name
            assert prediction_ids(path)==ids
            rows=matrix(path)
            assert rows and all(len(row)==len(ids) for row in rows)
            assert nrows is None or len(rows)==nrows
            nrows=len(rows)
            numeric=values(path)
            assert all(math.isfinite(x) for row in numeric for x in row)
            if name.endswith('__errors.dat'):assert all(x>=0 for row in numeric for x in row)
            data_name='Data__'+name[len('Prediction__exponential__'):].rsplit('__',1)[0]+'.dat'
            assert nrows==len(values(root/'Data'/data_name))
            header=[line for line in path.read_text().splitlines() if line.startswith('#') and not line.startswith('# design_point')]
            assert prefix is None or header==prefix
            prefix=header
            for col,i in enumerate(ids):
                assert i-1 not in per_column
                per_column[i-1]=[row[col] for row in rows]
        assert sorted(per_column)==expected_ids
        merged=[[per_column[i][row] for i in expected_ids] for row in range(nrows)]
        # Strings, including all precision, are copied from native files unchanged.
        prepared[name]='\n'.join(prefix+['# '+' '.join(f'design_point{i}' for i in expected_ids)]+[' '.join(row) for row in merged])+'\n'
    # No filesystem mutation occurs until the complete source package passes.
    for folder in ['Data','Design','Prediction']:(output/'tables'/folder).mkdir(parents=True)
    for name in sorted(data_names):shutil.copy2(roots[0]/'Data'/name,output/'tables/Data'/name)
    shutil.copy2(original_design,output/'tables/Design/Design__exponential.dat')
    for name,text in prepared.items():(output/'tables/Prediction'/name).write_text(text)
    shutil.copy2(Path(__file__),output/'assemble.py')
    with (output/'design-index.csv').open('w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['original_design_id','native_bundle_id','run_number','grid_max_fm','AlphaS','nucleon_width','normalization'])
        for i in expected_ids:writer.writerow([i,i+1,961001+i,15 if i<8 else 20,*coordinates[i]])
    manifest['format']='20260401-compatible reduced joint design; native Data/Prediction content'
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    refresh_checksums(output)
    return manifest

def refresh_checksums(output):
    paths=[p for p in sorted(output.rglob('*')) if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts and p.suffix!='.pyc']
    (output/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(output)}\n' for p in paths))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root',type=Path,required=True)
    parser.add_argument('--legacy-tables',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=assemble(args.campaign_root.resolve(),args.legacy_tables.resolve(),args.output.resolve())
    print('Built 40 designs, 40 Data tables, 80 Prediction tables, one 3-column Design table.')
    print('Data arrays equal to legacy:',sum(result['data_comparison_to_legacy'].values()),'/40')
