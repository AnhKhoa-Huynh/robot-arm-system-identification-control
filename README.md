# System Identification and Learning-Based Control of a 7-DOF Robotic Arm

A controller designed for one payload may track poorly when the load or joint friction changes. This project asks how much of that error can be reduced by identifying the dynamics, estimating the joint state and learning a residual model.

The study uses a seven-joint Franka Emika Panda in MuJoCo. It starts with noisy input-output data, checks the model on unseen trajectories and uses the fitted parameters in feedback control. The gripper is fixed. The task is a free-space reach with a rigid load.

![Panda tracking the reference in MuJoCo](recording/Panda-2.1.png)

[Clean MuJoCo simulation](recording/Panda-clean.mp4) · [Annotated recording](recording/Panda-2.1.mp4) · [Animated preview](recording/Panda-2.1.gif) · [Report](Panda-report.md) · [Learning guide](LEARN.md) · [Model attribution](NOTICE.md)

**Simulation only.** This AI-assisted study has not been tested on hardware or peer reviewed. Version 2.1 retains the measurements from Version 2 and adds a live MuJoCo recording and reproducibility checks. The planar Bench 2R study is a separate project.

## Main result

With a heavier payload and changes to friction and link inertia, the mean tool tracking error fell from 15.37 mm to 9.79 mm when the fitted model replaced the prior model. Integral feedback reduced the error to 4.22 mm. Tuned PD with gravity compensation achieved 5.23 mm. The learned friction residual made little difference to tracking. All figures are root mean square errors averaged over ten paired trajectories.

![Measured arm and tool errors](example/outcomes.png)

*Figure 1. Points show the mean of four prediction trajectories or ten reaching trials. Whiskers show one sample standard deviation. Circles indicate the reference load and squares the combined shift.*

## Quick start

Use native CPython 3.12. From the directory containing run.py, create a fresh environment. The numerical experiment requires neither a display nor a GPU. The meshes and model are included.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
~~~

**Linux.** The tested environment used CPython 3.12.16 on x86-64. Install the locked environment and select EGL for headless rendering. Debian or Ubuntu systems lacking GL libraries may require libegl1 and libgl1.

~~~bash
python -m pip install -r lock-linux.txt
export MUJOCO_GL=egl
sha256sum -c MODEL.sha256
~~~

**macOS.** On an Intel or Apple Silicon Mac use the native architecture with Python.org's universal2 3.12 installer. Use the direct pins so pip can resolve platform-specific dependencies. Leave MUJOCO_GL unset. Wheel resolution was checked for macOS 14 during Version 1 using these four pins. Native execution and rendering on macOS have not been tested.

~~~bash
python -m pip install -r requirements.txt
shasum -a 256 -c MODEL.sha256
~~~

**Both platforms.** After installation the shortest check is **python run.py smoke**. To test the model and inspect the output as well, run the commands below.

~~~bash
export OPENBLAS_NUM_THREADS=1
python -m pip check
python -m unittest -v
python run.py smoke
python verify.py smoke
~~~

Expect five tests to pass, a rank of 15, a fitted payload near 0.395 kg and the line below.

~~~text
smoke verified. 16 controller trials and 18 prediction scores.
~~~

## Reproduce the reported experiment

~~~bash
python run.py study
python verify.py study
~~~

The study command regenerates the data, models, policy, scores, plots and diagnostics under runs/study. The verifier compares arrays and CSV values against example/ with absolute tolerance 1e-8 and relative tolerance 1e-7, excluding timing. Numerical libraries can change the optimisation path across machines. A disagreement warrants inspection of the first differing file and the selected policy checkpoint. The archived measurements are never read during training.

To rebuild figures or parameter intervals from the resulting records without repeating training, run **python figures.py runs/study** or **python diagnostics.py runs/study**.

## Record the simulation

~~~bash
python movie.py example recordings
~~~

This command runs the shifted LQI experiment with seed 5000, an 850 g load, increased friction and altered link 5 inertia. MuJoCo integrates the articulated model and renders the active simulation at 20 frames per simulated second. The fixed view shows the blue reference and target, the dashed orange tool path and the observed effect of a torque pulse from 2.35 to 2.50 s. The trace below the scene uses the simulated tool position. A PNG, GIF and comparison record are written under recordings/. Install FFmpeg with libx264 on the system path before running the command for MP4 output. The renderer needs OpenGL. To use the regenerated study instead, pass **runs/study** in place of **example**.

[Capture verification](recording/capture.json) records the maximum absolute differences from the Version 2 log. The script halts on a difference above 1e-9. The centre of the sphere is the tool point. The camera and path markers do not affect the dynamics.

## Experiment sizes

| Profile | Training records | Records per holdout | Control seeds per condition | Policy updates |
|---|---:|---:|---:|---:|
| smoke | 2 | 1 | 1 | 1 |
| study | 10 | 4 | 10 | 8 |
| full | 16 | 6 | 16 | 16 |
| extended | 32 | 10 | 30 | 40 |

Use **python run.py full** or **python run.py extended** for larger runs. Settings are in configs.json in the column order above. Runs share some seeds and must not be pooled as independent studies. The smoke profile tests execution only. Each profile reuses runs/PROFILE. Start with an empty profile directory if changing counts because diagnostics scans saved records. The example directory is the verified study snapshot. Smoke and study were tested on Linux. Full, extended and native macOS execution remain unverified. lock-linux.txt records the clean environment. Timing and floating point results may vary.

## Workflow

~~~mermaid
flowchart TD
  A[Menagerie Panda and simulated sensors] --> B[Multisine reference and torque logs]
  B --> C[Training records]
  C --> D[Payload and friction regression]
  D --> E[Learned friction residual]
  B --> F[Separate prediction and estimation tests]
  D --> F
  E --> F
  D --> G[Computed torque and integral feedback]
  E --> G
  G --> H[Residual policy training and validation]
  H --> I[Frozen controllers on paired reaches]
  G --> I
  J[PD tuning and nominal model] --> I
  I --> K[Tool errors and paired intervals]
~~~

## Inspect the evidence

- **robot.py** builds the dynamics and sensing frames. **inference.py** generates records, estimates state, fits models and forecasts. **feedback.py** defines the task, policy search and all eight controllers.
- **run.py** separates the stages and seeds. figures.py summarises the runs. diagnostics.py estimates trajectory bootstrap intervals and torque residuals.
- **example/train_0.npz** and equivalent validation, test and shift records contain timestamps t, true states x, noisy observations y, applied torques u, desired angles reference, seed and shift flag. States have shape (601, 2, 7), ordered as angles then rates. Command k acts between samples k and k+1. Units are seconds, radians, radians per second and N m.
- **fit.npz** stores the parameter vector, singular values, rank, condition number, training residuals and learned weights. **policy.npy** stores the chosen policy. **training.csv** and **tuning.csv** record validation costs or returns. **parameters.csv** and **residuals.csv** quantify uncertainty and mismatch.
- **prediction.csv**, **estimation.csv** and **control.csv** give per-seed results. Summary files add sample standard deviations. **paired.csv** gives paired bootstrap intervals in mm. **METHOD_0.npz** and **METHOD_1.npz** hold control seed 5000 for the reference and shifted arms. They include states, reference angle/rate/acceleration, noise-corrupted observations, estimates, pulse, commands and tool paths in metres. See [pulse responses](example/disturbance.png).
- **test_spatial.py** checks mesh parity, the tool Jacobian, affine payload dependence, fit without truth access, control bounds and shape errors. On Linux run **sha256sum -c MODEL.sha256** to check assets. On macOS use **shasum -a 256 -c MODEL.sha256**.


## Seeds and checks

Training trajectories start at 0, validation at 100, held-out prediction at 400 and paired reaching trials at 5000. Both load conditions reuse the same test seeds. PD and policy validation use 900-902. Policy training uses search seed 401 and scenarios starting at 1000. Bootstrap seeds are 42 for paired differences and 133 for parameters.

The included GitHub Actions workflow runs the Linux checks and smoke profile without rendering. The commands were tested locally on the cloud computer. The hosted workflow has not run. See [reproduction notes](REPRODUCIBILITY.md) for the checks and boundaries of the comparison.
