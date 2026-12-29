"""Record an active MuJoCo trial and check it against its reference log."""

import argparse, json, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
from feedback import trial
from robot import model

BLUE = "#146091"
ORANGE = "#ad4915"
INK = "#172e3e"


def font(n):
    return ImageFont.truetype(
        str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), n
    )


def line(scene, a, b, colour, width=0.002):
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        g,
        mj.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array(colour, dtype=np.float32),
    )
    mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    scene.ngeom += 1


def record(source, out):
    out.mkdir(exist_ok=True, parents=True)
    log = dict(np.load(source / "LQI_1.npz"))
    fit = dict(np.load(source / "fit.npz"))
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.24, 0, 0.435]
    camera.distance = 1.46
    camera.azimuth = 128
    camera.elevation = -26
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    frames = []
    errors = []
    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        mj.Renderer(model(0.85, True, True), height=640, width=1280) as renderer,
    ):
        temp = Path(tmp)

        def capture(i, plant):
            d = plant.d
            np.testing.assert_allclose(
                np.stack([d.qpos, d.qvel]), log["x"][i], atol=1e-9, rtol=0
            )
            if i % 5:
                return
            # Refresh render transforms after integration without stepping time.
            mj.mj_forward(plant.m, d)
            tcp = d.site("tcp").xpos
            np.testing.assert_allclose(tcp, log["xyz"][i], atol=1e-9, rtol=0)
            goal = log["target"][i]
            errors.append(1000 * np.linalg.norm(tcp - goal))
            renderer.update_scene(d, camera=camera, scene_option=opt)
            scene = renderer.scene
            for k in range(0, 200, 4):
                line(
                    scene,
                    log["target"][k],
                    log["target"][k + 4],
                    [0.015, 0.29, 0.65, 1],
                    0.0023,
                )
            for k in range(0, min(i, 200) - 2, 5):
                line(
                    scene,
                    log["xyz"][k],
                    log["xyz"][k + 2],
                    [0.92, 0.29, 0.035, 1],
                    0.002,
                )
            for axis in np.eye(3):
                for sign in [-1, 1]:
                    line(
                        scene,
                        goal + sign * 0.032 * axis,
                        goal + sign * 0.05 * axis,
                        [0.015, 0.29, 0.65, 1],
                        0.0025,
                    )
            img = Image.new("RGB", (1280, 800), "#fafbfc")
            img.paste(Image.fromarray(renderer.render()), (0, 0))
            pen = ImageDraw.Draw(img)
            pen.rounded_rectangle((22, 20, 348, 142), radius=5, fill="#fafbfc")
            pen.text((40, 32), "Panda  /  LQI   ·   0.85 kg", font=font(21), fill=INK)
            pen.line((40, 83, 80, 83), fill=BLUE, width=4)
            pen.text((94, 69), "Reference and target", font=font(19), fill=BLUE)
            for start in [40, 56, 72]:
                pen.line((start, 116, start + 8, 116), fill=ORANGE, width=4)
            pen.text((94, 102), "Tool path", font=font(19), fill=ORANGE)
            pen.text((26, 662), "Tool error", font=font(19), fill=INK)
            pen.text((24, 692), f"{errors[-1]:.1f} mm", font=font(27), fill=BLUE)
            pen.text((26, 739), f"{i / 100:.2f} s", font=font(19), fill=INK)

            def xpos(t):
                return 230 + 250 * t

            def ypos(e):
                return 759 - 4.25 * e

            pen.rectangle((xpos(2.35), 650, xpos(2.5), 759), fill="#f4d9bf")
            pen.text((xpos(2.5) + 10, 654), "Torque pulse", font=font(17), fill=ORANGE)
            for e in [0, 10, 20]:
                y = ypos(e)
                pen.line((230, y, 1230, y), fill="#c2ccd1")
                pen.text((217, y), str(e), anchor="rm", fill=INK, font=font(16))
            for t in range(5):
                pen.text((xpos(t), 778), f"{t} s", anchor="mm", fill=INK, font=font(16))
            pts = [(xpos(k / 20), ypos(e)) for k, e in enumerate(errors)]
            if i:
                pen.line(pts, fill=BLUE, width=3)
            x, y = pts[-1]
            pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=BLUE)
            if 235 <= i < 250:
                pen.rectangle((0, 636, 1280, 640), fill=ORANGE)
            if i == 100:
                img.save(temp / "Panda-2.1.png")
            img.save(temp / f"{i // 5:03}.png", compress_level=1)
            frames.append(img.resize((640, 400)))

        _, trace = trial(5000, True, "LQI", fit, capture=capture)
        delta = {key: float(np.max(abs(trace[key] - log[key]))) for key in log}
        if max(delta.values()) > 1e-9:
            raise ValueError(delta)
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-framerate",
                    "20",
                    "-i",
                    str(temp / "%03d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "16",
                    "-movflags",
                    "+faststart",
                    str(temp / "Panda-2.1.mp4"),
                ],
                check=True,
            )
            (temp / "Panda-2.1.mp4").replace(out / "Panda-2.1.mp4")
        frames[0].save(
            out / "Panda-2.1.gif",
            save_all=True,
            append_images=frames[1:],
            duration=50,
            loop=0,
        )
        (temp / "Panda-2.1.png").replace(out / "Panda-2.1.png")
        evidence = dict(
            engine=mj.__version__,
            seed=5000,
            method="LQI",
            condition="shift",
            frames=len(frames),
            fps=20,
            max_abs_difference=delta,
        )
        (out / "capture.json").write_text(json.dumps(evidence, indent=2))
        print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    record(args.source, args.out)
