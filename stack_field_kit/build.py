"""Build standalone Stack field kits from source plus locally supplied course assets."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODULES = """__init__ arm_spec stack_mount stack_top front_cube stack_inspection stack_tracking scripted_lift
front_policy stack_v2 stack_recovery table_alignment stack_selfcal stack_field kinematics console_policy
stack_startup stack_station v2_rig swap_motion swap_v2 stack_record real_front
stack_place scripted_sort feedback_policy feedback_v2 stack_feedback field_table""".split()
SCRIPTS = """bridge241 field first_run joint241 live241 live_start motion_feedback occlusion241 quick241 rehearse241 station241 startup_view test_contacts""".split()
SCIPY_SHA = '9eeb9b5f5997f75507814ed9d298ab23f62cf79f5a3ef90031b1ee2506abdb5b'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def specialize(name, text, station, ref):
    # Only the named templates carry the 241 label. Shared algorithms, constants
    # and module filenames remain identical across both generated kits.
    if station == '241':
        return text
    text = text.replace('不要混入 233 或其他标定', '不要混用其他机台的标定')
    text = re.sub(r'(?<![a-zA-Z0-9.])241(?![0-9])', '233', text)
    if name == 'geometry/track1/stack_station.py':
        spans = [s[2]-s[1] for s in ref['signature'][:5]]
        jaw = ref['signature'][5][1:4]
        changes = {
            'SPANS = [2574, 2376, 2217, 2256, 4095]': f'SPANS = {spans}',
            'JAW = [1799, 3529, -396]': f'JAW = {jaw}',
            'The 233 archive has no verified grasp labels.': 'Historical widths alone cannot verify a new grasp.',
            '            if not fold.plan(q, xy):': """            if getattr(self,'confirm_arc',None) and not self.confirm_arc(image,xy):
                self.status("need_fresh_start")
                return q
            if not fold.plan(q, xy):""",
        }
        for old, new in changes.items():
            if text.count(old) != 1:
                raise ValueError(f'Station template changed. Check {old!r} before building.')
            text = text.replace(old, new)
    return text


def build(args, station):
    ref = json.loads((HERE / station / 'reference.json').read_bytes())
    if ref['station'] != station or ref['valid_for_hardware']:
        raise ValueError('Expected a station prior with hardware activation disabled')
    sources = {f'{n}.py': HERE / 'templates' / f'{n}.py' for n in SCRIPTS}
    sources['initial.json'] = HERE/station/'initial.json'
    for n in ['jaw241.npz', 'sim_truth.json']:
        sources[n] = HERE / 'templates' / n
    for n in ['README.md', 'reference.json', 'priors241.json', 'reset_reference.json', 'synthetic_geometries.npz']:
        sources[n] = HERE / station / n
    for n in ['policy_v2.py', 'stack_v2_policy.py', 'swap_v2_policy.py']:
        sources['geometry/'+n] = ROOT / n
    for n in [m+'.py' for m in MODULES]+['stack_v2_profile.json', 'front_profiles.json']:
        sources['geometry/track1/'+n] = ROOT / 'track1' / n
    assets = json.loads((HERE / 'required_assets.json').read_bytes())
    prefix = 'field_'+station+'/'
    files = {}
    if args.lab:
        sources['geometry/field_units.py'] = HERE/'templates'/'field_units.py'
        for name in ('bench.py', 'bench_policy.py', 'bench_clearance.py'):
            sources[name] = HERE/'templates'/name
        sources['geometry/lift_sort_v2_policy.py'] = ROOT/'lift_sort_v2_policy.py'
        for name in ('xy_calibration.py', 'pickup_feedback.py'):
            sources['geometry/track1/'+name] = ROOT/'track1'/name
    for name, sha in assets.items():
        if args.lab and name == 'joint_units.py':
            continue
        path = args.joint_units if name == 'joint_units.py' else args.model / Path(name).relative_to(
            'track1_details/track1_reference_scripts/assets/SO101')
        data = path.read_bytes()
        if digest(data) != sha:
            raise ValueError(f'Course asset mismatch at {path}. Use the corrected model and the V2 console.')
        files[prefix+'geometry/'+name] = data
    for name, path in sources.items():
        data = path.read_bytes()
        if path.suffix == '.py':
            text = data.decode('utf8').replace('\r\n', '\n')
            if args.lab:
                text = text.replace('from joint_units import ', 'from field_units import ')
            if '/' not in name or name.endswith(('stack_top.py', 'stack_station.py')):
                text = specialize(name, text, station, ref)
            data = text.encode()
            ast.parse(data, filename=name, feature_version=(3, 10))
        elif path.suffix in ('.json', '.md'):
            data = data.replace(b'\r\n', b'\n')
            if args.lab and name == 'README.md':
                note = (HERE/'lab_start.txt').read_text(encoding='utf8')
                note = re.sub(r'(?<!live)241', station, note)
                if station=='233':
                    note=note.replace('This kit also includes the historical hz01 corners as a final backup.',
                                      'This kit has no bundled corners. A saved view must come from this station.')
                    note=note.replace('183.173.132.233','STATION_233_HOST')
                text = data.decode('utf8')
                start = text.index('## 解压与启动')
                end = text.index('## ',start+4)
                data = (text[:start]+'## 解压与启动\n\n```text\n'+note+'\n```\n\n'+text[end:]).encode()
                files[prefix+'START.txt'] = note.encode()
        files[prefix+name] = data
    if args.scipy_wheel:
        if digest(args.scipy_wheel.read_bytes()) != SCIPY_SHA:
            raise ValueError('Expected the pinned SciPy 1.17.0 CPython 3.12 Linux x86_64 wheel')
        with ZipFile(args.scipy_wheel) as wheel:
            for name in wheel.namelist():
                if not name.endswith('/'):
                    files[prefix+'vendor312/'+name] = wheel.read(name)
    manifest = {key: digest(data) for key, data in sorted(files.items())}
    files[prefix+'manifest.json'] = json.dumps(manifest, indent=2).encode()
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / ('field_'+station+('_lab.zip' if args.lab else '_review.zip'))
    with ZipFile(dest, 'x') as out:
        for name, data in sorted(files.items()):
            out.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    if args.lab:
        (args.output/f'START_{station}.txt').write_bytes(files[prefix+'START.txt'])
    print(dest, digest(dest.read_bytes()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT/'track1_details/track1_reference_scripts/assets/SO101')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--joint-units', type=Path)
    mode.add_argument('--lab', action='store_true', help='Use lab student.policy limits and the local scale converter')
    parser.add_argument('--scipy-wheel', type=Path, help='Bundle pinned Linux CPython 3.12 SciPy locally')
    parser.add_argument('--output', type=Path, required=True, help='Directory for new zip files')
    parser.add_argument('--station', choices=['241', '233', 'both'], default='both')
    options = parser.parse_args()
    for target in (['241','233'] if options.station == 'both' else [options.station]):
        build(options, target)
