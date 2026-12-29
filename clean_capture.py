"""Film the active shifted plant with a native 3D target and no overlays."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np

from feedback import trial
from movie import line
from robot import model


def record(source, output):
    output.mkdir(parents=True, exist_ok=True)
    reference = dict(np.load(source / "LQI_1.npz"))
    fit = dict(np.load(source / "fit.npz"))
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [.24, 0, .415]
    camera.distance, camera.azimuth, camera.elevation = 1.41, 128, -26
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    name = "Panda-clean.mp4"
    with tempfile.TemporaryDirectory(dir=output) as tmp, mj.Renderer(
        model(.85, True, True), height=720, width=1280
    ) as renderer:
        video = Path(tmp) / name
        encoder = subprocess.Popen([
            "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x720", "-r", "25", "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)
        ], stdin=subprocess.PIPE)
        count = 0

        def capture(i, plant):
            nonlocal count
            d = plant.d
            np.testing.assert_allclose(
                np.stack([d.qpos, d.qvel]), reference["x"][i], atol=1e-9, rtol=0
            )
            if i % 4 or i == 400:
                return
            mj.mj_forward(plant.m, d)
            np.testing.assert_allclose(
                d.site("tcp").xpos, reference["xyz"][i], atol=1e-9, rtol=0
            )
            renderer.update_scene(d, camera=camera, scene_option=options)
            goal = reference["target"][i]
            for axis in np.eye(3):
                for sign in (-1, 1):
                    line(renderer.scene, goal + sign*.032*axis, goal + sign*.047*axis,
                         [.02, .33, .64, 1], .0021)
            encoder.stdin.write(renderer.render().tobytes())
            count += 1
            if count % 25 == 0:
                print(f"{count} frames", flush=True)

        try:
            _, trace = trial(5000, True, "LQI", fit, capture=capture)
        finally:
            encoder.stdin.close()
            status = encoder.wait()
        if status or count != 100:
            raise RuntimeError("Incomplete video")
        delta = {k: float(np.max(abs(trace[k]-reference[k]))) for k in reference}
        if not all(v <= 1e-9 for v in delta.values()):
            raise ValueError(delta)
        evidence = dict(engine="MuJoCo", version=mj.__version__, seed=5000,
                        controller="LQI", condition="combined shift", payload_kg=.85,
                        fps=25, frames=count, duration_s=4, resolution=[1280,720],
                        reference="LQI_1.npz", max_abs_difference=delta)
        video.replace(output / name)
        (output / "clean-trial.json").write_text(json.dumps(evidence, indent=2))
        print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record(args.source, args.output)
