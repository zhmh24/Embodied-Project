"""Log a side view while continuing the dynamics through withdrawal."""
from unittest.mock import patch

from track1 import evaluate_stack as evaluator


def install(frame_log):
    previous = evaluator.run_attempt

    def attempt(env, controller, seed, options=None, media_dir=None, *, front_rgb=False):
        if media_dir is None:
            return previous(env, controller, seed, options, front_rgb=front_rgb)
        media = None
        reset = env.reset
        step = env.step

        def begin(*args, **kwargs):
            nonlocal media
            obs = reset(*args, **kwargs)
            media = frame_log(env, media_dir)
            return obs

        def advance(command):
            result = step(command)
            if frame_log.phase == "initial":
                frame_log.phase = "hold"
            media.record()
            return result

        with patch.object(env, "reset", begin), patch.object(env, "step", advance):
            report = previous(env, controller, seed, options, front_rgb=front_rgb)
        media.finish()
        return report

    evaluator.run_attempt = attempt


if __name__ == "__main__":
    import os

    import frames
    import retreat
    import stress

    stress.install("degraded", float(os.getenv("STACK_BIAS_MM", "0")),
                   float(os.getenv("STACK_MOUNT_MM", "0")))
    stress.install_arm()
    retreat.install()
    frames.install()
    install(frames.FrameLog)
    evaluator.main()
