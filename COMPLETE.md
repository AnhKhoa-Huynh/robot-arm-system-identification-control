# Spatial Panda 2.1 - Complete study

Start with [README.md](README.md) for installation, [Panda-report.md](Panda-report.md) for the study and [LEARN.md](LEARN.md) for short exercises. The original measurements are in example/. The folder baseline/ contains the original Bench 2R project as a separate archive.

## Recordings

- [Clean four-second trial](recording/Panda-clean.mp4) - native MuJoCo frames with the orange payload and a small blue target marker. No trace, text or plot is drawn.
- [Annotated trial](recording/Panda-2.1.mp4) - the same task with reference and tool paths, pulse timing and tracking error.
- [Clean recording metadata](recording/clean-trial.json) and [annotated recording metadata](recording/capture.json) give the comparison with the stored log.

After following the environment setup in README.md, install FFmpeg with libx264 on the system path. From the directory containing clean_capture.py run the following on Linux with EGL.

~~~bash
MUJOCO_GL=egl python clean_capture.py example recordings
~~~

On macOS use **python clean_capture.py example recordings** with the default graphics backend. Native macOS rendering has not been tested.

The script runs the combined shift with LQI, seed 5000 and an 850 g payload. The MuJoCo renderer samples every 20 physics steps at 25 frames per simulated second. The 100 frames cover 0.00 to 3.96 s. The terminal state at 4.00 s is checked without adding another frame. All 401 states and 400 commands are compared with example/LQI_1.npz. The saved states are never imposed on the plant. This recording adds no new experimental trials.

The original numerical data, source, assets and recording files are included. Public-facing README and provenance wording were updated on publication; Verification-2.1.txt remains the record of the original release ZIP. SHA256SUMS covers the files in this publication. Run **sha256sum -c SHA256SUMS** from this directory on Linux or **shasum -a 256 -c SHA256SUMS** on macOS.

Simulation only. The AI-assisted study has no hardware validation or peer review. See NOTICE.md for attribution.
