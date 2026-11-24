"""Save front and wrist stills and a front-view replay for one attempt."""

from PIL import Image


class RolloutMedia:
    def __init__(self, env, directory):
        self.env = env
        self.directory = directory
        directory.mkdir()
        views = env.render_cameras()
        for name, im in views.items():
            Image.fromarray(im).save(directory / f"initial_{name}.png")
        self.frames = [Image.fromarray(views["front"]).resize((320, 240))]

    def record(self):
        if self.env.steps % 4 == 0:
            self.frames.append(Image.fromarray(self.env.render()).resize((320, 240)))

    def finish(self):
        final = Image.fromarray(self.env.render())
        final.save(self.directory / "final_front.png")
        self.frames.append(final.resize((320, 240)))
        config = self.env.config
        duration = round(1000 * 4 * config.substeps / config.physics_hz)
        self.frames[0].save(
            self.directory / "attempt.gif", save_all=True, append_images=self.frames[1:],
            duration=[duration] * (len(self.frames) - 1) + [1000], loop=0,
        )
