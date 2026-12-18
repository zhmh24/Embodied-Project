"""Start the lab GUI for Lift or Sort. No automatic device commands."""
import argparse
import os
from pathlib import Path
import re
import sys
import traceback

import field  # Loads the same geometry directory and bundled SciPy as Stack.
from field_units import bind_limits
from motion_feedback import Attempt, ConsoleCopy, emit, mirror, observe
from track1.field_table import DEFAULT_RECT
from track1.real_front import offline_camera

b = field.b
HERE = field.HERE
POLICY = HERE / 'bench_policy.py'


def session(name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
        raise ValueError("Use letters, digits, dash or underscore in session names")
    return HERE / 'sessions' / name


def camera(args, controller):
    backup = None
    if args.stack:
        folder = session(args.stack)
        meta = b.read(folder / 'boot.json')
        version = b.read(folder / 'state.json')['current']
        if meta['domain'] != 'measured' or not version:
            raise ValueError("Stack session needs an active measured profile")
        path = b.verify(folder, version, meta)
        port, ident = controller.arms['right_arm']
        if version['binding'][:3] != [str(port), ident, str(controller.camera_ports['front'])]:
            raise ValueError("Stack front camera or right follower binding changed")
        source = b.read(path)
        # Only share the raw front projection. Stack has no left-arm calibration.
        cfg = {key: source[key] for key in ('front_K', 'front_dist',
                                            'front_from_base', 'auto_table', 'visual_feedback')}
        # Use the field tape detector's output grid. The Stack crop can make
        # 18 mm tape wider than the 21 px limit of the standalone detector.
        cfg['rectified_K'] = DEFAULT_RECT.tolist()
        station = source['stack_station']
        checks = station.get('check_mm', [])
        if (station.get('view') == 'raw' and len(checks) == 2
                and all(0 <= error <= 3 for error in checks)):
            backup = dict(version=version['id'], check_mm=checks)
    else:
        path = args.camera
        cfg = b.read(path)
        if (offline_camera(path, cfg) or cfg.get('valid_for_hardware') is False
                or cfg.get('domain', 'measured') != 'measured'
                or cfg.get('station', field.arm.REF['station']) != field.arm.REF['station']
                or 'stack_station' in cfg or args.task not in cfg.get('tasks', [args.task])):
            raise ValueError("Use a matching measured camera JSON or --stack SESSION")
        if not {'front_K', 'front_from_base'} <= cfg.keys():
            raise ValueError("Camera needs front_K and front_from_base. camera_views.json is not sufficient")
    return cfg, path, backup


def install(mod, args, root, ctx):
    cls = mod.Controller
    execute, read_state, action = cls.execute, cls.read_state, cls.action
    images = cls.images
    samples = cls.camera_samples
    checked = None

    def frames(self,task):
        if ctx.get('tracking'):
            from startup_view import startup_samples
            return startup_samples(samples,self,task,ctx)
        return samples(self,task)

    def capture(self,name):
        if ctx.get('tracking'):
            from startup_view import first_images
            return first_images(images,self,name,ctx)
        return images(self,name)

    def reading(self, robots):
        state = read_state(self, robots)
        if ctx.get('tracking'):
            for side, trace in ctx['arms'].items():
                observe(trace.capture, self, state.get(side))
        return state

    def predict(self, observation, count):
        if not ctx.get('tracking'):
            return action(self, observation, count)
        trace = ctx['trace']
        policy = self.policy.policy
        if not policy.arms:
            if not args.stack and args.camera is None:
                from live_start import register
                previous = None
                devices = (str(self.camera_ports['front']), tuple(self.arms[k] for k in ctx['arms']))
                if trace.operation=='run':
                    if not checked or checked[0] != devices:
                        raise ValueError('Check the current front camera and followers before Run')
                    previous = checked[1]
                cfg, source, _ = register(args.project.resolve(), observation['images']['front'],
                                          trace, args.blocks_mm, previous)
                ctx['registration'] = (devices,cfg)
                ctx['camera_source'] = source
                cfg = dict(cfg, visual_feedback=True, rectified_K=DEFAULT_RECT.tolist())
                path, backup = source, None
            else:
                cfg, path, backup = camera(args, self)
            trace.log('configuration', camera=str(path), scales=self.scales,
                      calibration_ids={k: self.arms[k][1] for k in ctx['arms']})
            if list(observation['state']) != list(ctx['arms']):
                raise ValueError("Unexpected arm order in lab observation")
            if backup and trace.operation == 'run':
                if checked != backup['version']:
                    backup = None  # No fallback after a changed profile or corrected Check pose.
            policy.prepare(cfg, self.scales, backup, trace)
        targets = action(self, observation, count)
        policy.guard.check_limited(targets)
        if (policy.phase, policy.done) != trace.last_event:
            trace.phase = policy.phase
            trace.last_event = (policy.phase, policy.done)
            trace.log('policy', phase=policy.phase, done=policy.done,
                      table_fit=policy.table_fit, adjustments=policy.adjustments)
        return targets

    def status(self, operation, name):
        nonlocal checked
        if operation != 'run':
            checked = None
        if operation == 'check':
            for filename in ('last_check.json','last_check.png'):
                (root/filename).unlink(missing_ok=True)
        trace = Attempt(root, operation, name)
        arms = {}
        if name == 'sort':
            arms['left_arm'] = Attempt(root, operation, name, 'left_arm', trace)
        arms['right_arm'] = trace
        tracking = operation in ('check', 'run')
        ctx.update(trace=trace, arms=arms, tracking=tracking)
        error, result = '', None
        try:
            if operation != 'release' and name != args.task:
                raise ValueError("Use the task selected when starting bench.py")
            if tracking:
                if not self.submission or Path(self.submission).resolve() != POLICY:
                    raise ValueError("Keep bench_policy.py selected")
                if not self.normalized or self.match_lighting or getattr(self.views, 'enabled', False):
                    raise ValueError("Use Normalized ON, Align views OFF, Match lighting OFF")
            result = execute(self, operation, name)
            if operation == 'check':
                checked = ctx.get('registration',self.policy.policy.backup_version)
                if ctx.get('camera_source')=='saved_corners':
                    result += ' Using saved front camera. Current placement unverified.'
                if 'registration' in ctx and ctx['registration'][1].get('camera_warnings'):
                    result += ' Camera fit uncertain.'
            return result
        except (Exception, SystemExit) as exc:
            error = repr(exc)
            trace.log('exception', traceback=traceback.format_exc())
            raise
        finally:
            if operation == 'run':
                checked = None
            if tracking:
                for item in arms.values():
                    if item.first is not None:
                        observe(item.capture, self)
            for handler in getattr(getattr(mod, 'RUN_LOG', None), 'handlers', ()):
                if isinstance(handler, ConsoleCopy):
                    handler.flush()
            trace.log('end', task=name, status='error' if error else 'returned', error=error,
                      result=result, phase=trace.phase, done=bool(trace.last_event and trace.last_event[1]),
                      arms={k: dict(motion=v.motion(), **v.stats()) for k, v in arms.items()})
            ctx.clear()

    cls.execute, cls.read_state, cls.action = status, reading, predict
    cls.images = capture
    cls.camera_samples = frames


def launch(mod, args, root):
    bind_limits(mod.SINGLE_LIMITS_DEG)
    if list(mod.JOINTS) != field.arm.ORDER:
        raise ValueError("Unexpected lab joint order")
    os.environ['TRACK1_V2_URDF'] = str(field.COURSE_URDF)
    ctx = {}
    install(mod, args, root, ctx)
    init = mod.Console.__init__

    def select(self, *a, **kw):
        init(self, *a, **kw)
        self.task.set(args.task)
        self.select_task()

    mod.Console.__init__ = select
    cli = [str(POLICY), '--normalized', '--no-match-camera-views',
           '--no-match-front-lighting', '--log-dir', str(root / 'logs')]
    if args.task == 'lift':
        cli.extend(['--left-port', ''])
    sys.argv = [mod.__file__, *cli]
    with mirror(mod, root, ctx):
        return mod.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['lift', 'sort'])
    parser.add_argument('name')
    parser.add_argument('--project', type=Path, default=Path.home() / '2026eai_proj')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--blocks-mm',type=float,nargs=4,metavar=('RED_X','RED_Y','GREEN_X','GREEN_Y'))
    source.add_argument('--stack', help='Approved Stack session on the unchanged rig')
    source.add_argument('--camera', type=Path, help='Measured raw front camera JSON')
    args = parser.parse_args()
    root = session(args.name)
    root.mkdir(parents=True, exist_ok=False)
    print('Session log', root / 'events.jsonl', flush=True)
    emit(root, 'session', task=args.task, station=field.arm.REF['station'], arm_change_threshold_deg=.2)
    try:
        return launch(b.load_console(args.project.resolve()), args, root)
    except (Exception, SystemExit) as exc:
        emit(root, 'console_error', error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    raise SystemExit(main())
