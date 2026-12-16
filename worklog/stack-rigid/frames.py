"""Save the two RGB views and one external replay view at 15 Hz plus terminal geometry."""
import json
from PIL import Image
import numpy as np
from track1 import evaluate_stack


class FrameLog:
    def __init__(self, env, directory):
        import sapien
        from scipy.spatial.transform import Rotation

        # Never register the side camera in env.cameras. Only the media
        # writer can read this view. All policies still get front and wrist.
        self.side = env.scene.add_camera("replay_side", 640, 480, np.deg2rad(36.), .01, 5.)
        position = np.array([.380, -.320, .161])
        forward = np.array([.232, .0, .060]) - position
        forward /= np.linalg.norm(forward)
        left = np.cross([0., 0., 1.], forward)
        left /= np.linalg.norm(left)
        basis = np.column_stack([forward, left, np.cross(forward, left)])
        rot = Rotation.from_matrix(basis).as_quat(scalar_first=True)
        self.side.set_local_pose(sapien.Pose(position, rot))
        self.env = env
        self.directory = directory
        self.directory.mkdir()
        self.index = []
        FrameLog.phase = "initial"
        self.sample()

    def sample(self):
        tick = self.env.steps
        if self.index and tick == self.index[-1]["tick"]:
            return
        frames = self.env.render_cameras("front", "wrist")
        self.side.take_picture()
        frames["side"] = (np.clip(self.side.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        for view, frame in frames.items():
            Image.fromarray(frame).save(self.directory / f"{tick:04d}-{view}.png", compress_level=1)
        # Only the media logger sees poses. No observation sent to the policy
        # contains these quantities.
        red = self.env.red.pose
        green = self.env.green.pose
        tilt = np.rad2deg(np.arccos(np.clip(abs(red.to_transformation_matrix()[2, 2]), 0, 1)))
        self.index.append(dict(tick=tick, phase=FrameLog.phase, red_mm=(red.p*1000).tolist(),
                               green_mm=(green.p*1000).tolist(), tilt=float(tilt),
                               error_mm=float(np.linalg.norm(red.p[:2] - green.p[:2]) * 1000)))

    phase = "initial"

    def record(self):
        if self.env.steps % 2 == 0:
            self.sample()

    def finish(self):
        self.sample()
        (self.directory / "index.json").write_text(json.dumps(self.index, indent=2))


def install():
    original = evaluate_stack.CameraStack.phases

    def phases(controller, observe):
        for waypoint in original(controller, observe):
            FrameLog.phase = waypoint.phase
            yield waypoint
        FrameLog.phase = "initial"

    evaluate_stack.CameraStack.phases = phases
    evaluate_stack.RolloutMedia = FrameLog

if __name__ == "__main__":
    # The script is invoked like track1.evaluate_stack with --render-seeds.
    # Apply the same estimator-only offset as worklog/front-real/perturb.py.
    import os

    install()
    bias = float(os.getenv("STACK_BIAS_MM", 0))
    get_camera = evaluate_stack.front_calibration

    def shifted(env):
        k, t = get_camera(env)
        t = t.copy()
        t[:, 3] -= t[:, :2] @ (np.array([bias, -bias]) / 1000)
        return k, t

    evaluate_stack.front_calibration = shifted
    evaluate_stack.main()
