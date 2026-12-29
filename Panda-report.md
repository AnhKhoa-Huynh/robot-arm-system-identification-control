# How well do identified arm dynamics transfer to a different load?

Version 2.1 - Simulation only - Results from the Version 2 experiment

## Motivation

A robot may be required to move an object whose mass differs from the load used to design its controller. A more accurate dynamic model should help the robot follow a reference trajectory. It is less clear how much that improvement will carry over if the load and joint friction change.

This study considers three questions. How accurately can a small number of physical parameters be estimated from noisy motion? Does a reduction in prediction error translate into better tracking? How much can state estimation, learned compensation and integral feedback contribute when the model is inaccurate?

On ten paired reaches with a combined change in payload, friction and inertia, replacing the prior model with the identified model reduced mean tool tracking RMSE from 15.37 to 9.79 mm. A tuned gravity-compensated PD controller achieved 5.23 mm. Integral feedback with the fitted dynamics achieved 4.22 mm. The differences between these results motivated a closer comparison of gains and feedback structure.

### Hypotheses

The first expectation was that identifying payload and friction would reduce longer horizon prediction error and improve computed torque tracking at fixed gains. The second was that filtering noisy observations and learning the remaining friction error would improve tracking further. The third was that integral feedback would reduce the persistent error caused by a heavier load. These are exploratory comparisons. The hypotheses were written down for this revision after the original measurements were available.

## 1. From joint motion to tool motion

The simulated Franka Emika Panda has seven revolute joints. The gripper is fixed and the centre of a rigid sphere lies 105 mm along the hand's local z-axis. The tool position p is obtained by multiplying the seven joint transforms and the fixed hand and tool transforms [1, 2]. The reach is specified in joint space. Forward kinematics gives a consistent Cartesian target at each sample.

A small rotation δqⱼ moves the tool about the world-frame joint axis aⱼ through origin oⱼ. The translational Jacobian has column Jⱼ = aⱼ × (p - oⱼ). It follows that

    δp ≈ J(q) δq                 ṗ = J(q) v
    p̈ = J(q) α + J̇(q,v) v        v = q̇, α = v̇.

The 3 by 7 matrix can have a null space of dimension four or more. A small tool position error can therefore coincide with larger joint errors or a different orientation. The study scores both joint and tool position. It does not solve inverse kinematics or regulate tool orientation independently. test_jacobian checks MuJoCo's analytical Jacobian against central differences.

For link i let Jv and Jw map joint rates to centre-of-mass velocity and angular velocity. Rotate the local inertia tensor into world coordinates using R. Summing translational and rotational energy over rigid bodies gives [2]

    T = ½ vᵀ M(q) v
    M = Σᵢ (mᵢ Jvᵢᵀ Jvᵢ + Jwᵢᵀ Rᵢ Iᵢ Rᵢᵀ Jwᵢ) + diag(armature)
    V = Σᵢ mᵢ 9.81 zᵢ(q).

Substitute L = T - V into d/dt(∂L/∂vᵢ) - ∂L/∂qᵢ = τᵢ + dᵢ - fᵢ. Differentiating Mv produces Mα and a term involving Ṁv. Combining this term with the configuration derivative of T gives the velocity product h = Cv. With ∂ⱼ denoting differentiation by qⱼ,

    hᵢ = ½ Σⱼₖ (∂ₖMᵢⱼ + ∂ⱼMᵢₖ - ∂ᵢMⱼₖ) vⱼ vₖ
    g = ∇V
    Mα + Cv + g + f = τ + d
    x = [q, v]ᵀ
    ẋ = [v, solve(M, τ + d - h - g - f)]ᵀ.

Here d is an external joint torque. The inertia matrix is symmetric and positive definite for this mechanism with positive armature. The simulation uses MuJoCo's articulated dynamics. The predictors obtain M and h + g from separate model instances [3]. A numerical solve avoids constructing an explicit inverse.

## 2. Experimental design

The Menagerie model supplies the link meshes, inertial tensors, joint axes, ranges and 0.1 armature terms [1]. robot.py replaces position servos with ideal torque motors limited to 87 N m on joints 1-4 and 12 N m on joints 5-7. Fingers are fixed at opposite offsets of 28 mm. Contacts are disabled. This is a free-space model with no grasp mechanics, actuator delay, torque-rate constraint or collision assessment. The integration step is 2 ms using implicitfast. Torque commands change every 10 ms. Friction is applied at each physics step.

| Quantity | Prior | Reference plant | Combined shift |
|---|---|---|---|
| Payload, radius 27 mm | 0.10 kg | 0.40 kg | 0.85 kg |
| Link 5 mass and inertia | Published model | Published model | Both increased by 12% |
| Viscous coefficients | All 1 | 1.50, 1.25, 1.40, 1.15, .72, .66, .58 | Reference times 1.35 |
| Dry coefficients | All 0 | .45, .50, .38, .36, .20, .18, .14 | Reference times 1.25 |

Plant friction for each joint is b v + c tanh(v/0.07)[1 + 0.6 exp(-(v/0.19)²)]. It approximates a larger friction magnitude at low speed. The plant coefficients are experimental choices. No real Panda friction measurements were used. Controllers receive neither the load label nor the changed coefficients.

### Excitation and separation of records

Each six-second reference is a sum of five sinusoids per joint. The frequencies are 2, 4, 7, 10 and 14 cycles per record. Amplitudes are .16, .092, .05, .024 and .014 rad. Independent phases vary the relative motion of the seven joints. Smaller high-frequency amplitudes limit acceleration. Prior computed torque with noisy feedback stabilises the arm during data collection. The input to identification is the resulting applied motor torque. Across 22 records the largest torque was 72.3% of its joint limit and the smallest joint limit margin was 0.732 rad.

Observations are y = x + ε. Independent Gaussian errors have standard deviations .003 rad and .025 rad/s. Torque logging is exact. Training comprises ten trajectories with seeds 0-9. Validation uses 100-103. Test seeds 400-403 are reused under the changed plant to match phases and noise. Their realised torques can differ because collection uses feedback. The model fit reads only y and u. Simulator states are reserved for scoring and for the simulation reward during policy training.

A pilot using prediction seeds 200-203 and reaching seeds 3000-3009 revealed clipping with coupled PD gains. The final experiment uses separate stiffness and damping choices and fresh evaluation seeds. The reported study is exploratory. No pilot trials are included in the results.

## 3. Identification and prediction

### A restricted inverse dynamics problem

With known payload geometry, both its mass and its spherical rotational inertia 2mr²/5 scale linearly with m. Compute inverse torque without friction for zero and one kilogram at the same measured motion. Denote these vectors τ₀ and τ₁. Their difference is the payload column of the regressor [4].

    yτ = u - τ₀
    Y = [τ₁ - τ₀, diag(v), diag(tanh(v/0.07))]
    θ = [m, b₁ ... b₇, c₁ ... c₇]ᵀ
    θ̂ = arg min Σ ‖yτ - Yθ‖².

Velocities and positions are averaged between adjacent samples. Acceleration is the rate difference divided by 0.01 s. Its noise standard deviation is roughly 3.54 rad/s² before averaging. To reduce noise, average the torque equations over eight consecutive samples before stacking. Each record contributes 75 blocks of seven equations. The resulting 5250 by 15 matrix has rank 15, extreme singular values 183.66 and 5.82 and condition number 31.56 in the chosen units. The fit uses NumPy least squares. All singular values are saved in fit.npz.

The fitted mass was 0.3911 kg. A percentile bootstrap of 2,000 sets of ten complete training trajectories gave 0.3878 to 0.3943 kg. The interval excludes the simulated 0.4000 kg. Resampling reflects variation between trajectories but misses systematic errors from noisy regressors, closed-loop collection, discretisation and omitted friction structure. For example, joint 2's fitted viscous coefficient was 0.924 against a simulated 1.25, while its dry coefficient was 0.733 against 0.50. The coefficients compensate for one another. Full column rank on this restricted model provides no basis for estimating all link inertias or an arbitrary payload centre of mass.

### Hybrid model

The hybrid adds one small neural residual per joint. Six fixed hidden units tanh(sv) use slopes s = 1, 2, 4, 8, 16 and 32 s/rad. Odd features respect the assumed reversal of friction with direction. Their block averages are fitted to the remaining torque residual by ridge regression with penalty 0.1 on the output weights. This is a fixed-basis network with 42 fitted weights. There is no data-dependent scaling or hidden-layer training. The features cannot explain unobserved payload or link changes.

Across test records and joints the average block torque RMSE was 0.4884 N m for the fitted model and 0.4883 for the hybrid. Under the combined shift these increased to 1.1977 and 1.1981 N m. residuals.csv retains signed means and RMSE by joint and seed.

### Held-out forecasts

Initialise from a noisy observation every ten samples, then replay the logged inputs without feedback corrections. At each step the predictor uses Δv = 0.01α and Δq = 0.01(v + 0.6Δv). The factor 0.6 matches the constant-acceleration position sum over five semi-implicit substeps. This approximation introduces integration error when acceleration varies. Each trajectory contributes 58 overlapping windows. The table gives means of four trajectory RMSEs. The SD refers to 300 ms angle RMSE.

| Condition | Model | 10 ms angle, rad | 10 ms rate, rad/s | 300 ms angle, rad ± SD | 300 ms rate, rad/s |
|---|---|---:|---:|---:|---:|
| Reference | Prior | .003014 | .02878 | .04587 ± .00188 | .2677 |
| Reference | Fit | .003016 | .02351 | .00786 ± .00007 | .0340 |
| Reference | Hybrid | .003016 | .02356 | .00779 ± .00017 | .0336 |
| Shift | Prior | .003017 | .03653 | .08673 ± .00274 | .5369 |
| Shift | Fit | .003017 | .02737 | .04460 ± .00106 | .2640 |
| Shift | Hybrid | .003017 | .02738 | .04418 ± .00104 | .2607 |

At 10 ms angle error was close to the observation noise for all three models. At 300 ms the identified model reduced mean reference angle RMSE by 83%. The hybrid gave a further reduction of about 1%. Prediction deteriorated under the combined shift for both.

## 4. State estimation

The steady-state Kalman filter models each joint independently [5]. Both position and rate are observed. With sample interval Δ, F = [[1, Δ], [0, 1]], B = [Δ²/2, Δ]ᵀ and R = diag(.003², .025²), the recursion is

    P⁻ = FPFᵀ + 9BBᵀ
    K = P⁻(P⁻ + R)⁻¹
    P = (I - K)P⁻
    x̂ₖ = F x̂ₖ₋₁ + K(yₖ - F x̂ₖ₋₁).

The gain is computed over 300 covariance iterations. The filter starts at the first reading. A 3 rad/s² acceleration standard deviation allows departures from constant velocity. This approximation ignores coupling and commanded accelerations.

On identical test observations, mean angle RMSE fell from .003016 to .000989 rad and rate RMSE changed from .02491 to .02486 rad/s. Under shift the filtered values were .000983 rad and .02427 rad/s. The small rate improvement is consistent with the rapidly changing excitation. The direct control comparison below shows why estimation error alone is an insufficient performance measure.

## 5. Controller design

Each reach follows r = r₀ + Δr(10s³ - 15s⁴ + 6s⁵), with s = min(t/2, 1). The arm holds the final pose from 2 to 4 s. Seeds 5000-5009 set the centre, travel, initial offsets of up to .04 rad, sensor noise and an external torque pulse from 2.35 to 2.50 s. Its component bounds are [2, 3, 2, 2, .5, .5, .45] N m. Every controller uses the same task, sensors, command period and limits. Except for the raw ablation, all receive the same filter design.

Let e = r - q̂ and ė = ṙ - v̂. PD adds prior gravity compensation to D(a²e + bė), where D contains the diagonal entries of the prior inertia at home. A grid of four stiffness frequencies and four damping gains on seeds 900-902 selected a = 30 and b = 25. The 48 validation reaches used the same cost as the learned policy.

Prior, fit and hybrid computed torque use their respective model terms in

    τ = M̂( r̈ + 144e + 24ė ) + ĥ + ĝ + f̂.

For perfect state knowledge, exact cancellation, continuous time, no pulse and inactive limits, substitution gives ë + 24ė + 144e = 0. The repeated pole is -12. Under mismatch the right-hand side becomes M⁻¹[(M - M̂)a + h + g + f - ĥ - ĝ - f̂ - d], where a is commanded acceleration. A persistent gravity error can therefore lead to a steady offset.

### Linear quadratic integral feedback

Augment the ideal error system with ż = e. For each joint use state [z,e,ė] and virtual input w = ë. The plant is a chain of three integrators. Minimise the continuous quadratic cost with Q = diag(λ⁶, 3λ⁴, 3λ²) and R = 1 [6]. For A with ones on its first superdiagonal and B = [0,0,1]ᵀ, the stabilising Riccati solution satisfies

    AᵀP + PA - PBBᵀP + Q = 0
    P = [[3λ⁵, 3λ⁴, λ³], [3λ⁴, 8λ³, 3λ²], [λ³, 3λ², 3λ]]
    w = -BᵀP[z,e,ė]ᵀ.

With λ = 9 the fitted inverse model receives acceleration r̈ + 729z + 243e + 27ė. The ideal characteristic polynomial is (s + 9)³. The implementation clips the integral to ±.035 rad s per joint. The matched controller keeps 243 and 27 and omits the integral. This separates the added integral action from the gain change. Optimality applies to the virtual error model. The sampled, noisy, saturated Panda and the learned policy have no formal stability guarantee here.

### Residual reinforcement learning

Augmented random search [7] adds a bounded acceleration to fitted computed torque. Each joint uses four features e/.04, ė/.25, z/.02 and tanh(v̂/.1). A trainable 4 by 7 matrix weights these features per joint. The correction is six times the tanh of their weighted sum in rad/s². Zero weights recover the fitted controller.

The return is the negative mean over joints and steps of 1000e² + .3ė² + .02(τ/limit)², using true post-step tracking errors and clipped commands. Each of eight updates tests six Gaussian directions with perturbations ±.08 on paired reaches. The best three directions by higher return contribute a return-difference update scaled by .045 and divided by three times their pooled return SD. Search seed 401 and training scenarios 1000-1047 give 96 episodes or 38,400 control steps. Nine checkpoints were validated on seeds 900-902, adding 27 episodes. The chosen checkpoint was update eight. Mean validation return rose from -.01454 to -.01347, with intermediate regressions. Search and validation took 8.98 s on this cloud run. The policy was frozen for evaluation. Only one policy training seed was used.

## 6. Tracking results

Tool RMSE is the square root of the time average of squared Euclidean position error. Joint RMSE averages over time and all seven joints before taking the root. Each row reports ten paired reaches per condition. The last three columns refer to the combined shift. Values in parentheses are sample SDs.

| Controller | Reference tool mm | Shift tool mm | Shift joint rad | Final mm | Absolute work J | Compute µs |
|---|---:|---:|---:|---:|---:|---:|
| PD + gravity | 3.92 (.61) | 5.23 (.63) | .0047 | 3.73 | 33.6 | 46 |
| Prior | 7.28 (.84) | 15.37 (1.96) | .0184 | 15.29 | 30.5 | 55 |
| Fit, raw | 4.40 (.89) | 9.78 (1.02) | .0107 | 9.11 | 30.9 | 50 |
| Fit | 4.41 (.86) | 9.79 (.99) | .0107 | 9.01 | 30.7 | 61 |
| Hybrid | 4.38 (.85) | 9.80 (1.01) | .0107 | 9.07 | 31.0 | 80 |
| Matched gains | 3.71 (.72) | 6.49 (.61) | .0069 | 5.49 | 31.0 | 57 |
| LQI | 3.88 (.75) | 4.22 (.74) | .0045 | 1.11 | 31.4 | 63 |
| Residual ARS | 4.39 (.83) | 8.08 (.60) | .0096 | 5.49 | 30.8 | 91 |

Absolute mechanical work sums |τⱼvⱼ|Δ over joints and samples. It does not estimate electrical consumption. control_summary.csv also reports integrated squared torque. Mean shifted effort was 3,813 (N m)² s for LQI and 3,957 for PD. Compute time includes estimation and command calculation, excludes plant stepping and varies with machine load. The data and evaluation stages took 31.34 s before plotting and diagnostics.

Success required final tool error at most 15 mm and every joint speed below .1 rad/s in magnitude. Prior control succeeded in six of ten shifted trials. All other groups succeeded in every trial. Settling measures time after 2 s until position error remains within 15 mm, capped at 2 s. The shifted prior mean was 1.14 s. All other means were zero because errors stayed within the band from the start of the hold. The tolerance offers little discrimination here. PD requested clipping on two time steps across ten reaches in each condition. No other controller clipped. No joint range violation was observed. The experiment provides limited evidence about saturation.

### Paired comparisons

Resampling the ten seed differences 5,000 times gives exploratory 95% percentile intervals for differences in tool RMSE. Negative values favour the first method. No correction for multiple comparisons was applied.

- Under shift, fit minus prior was -5.58 mm [-6.25, -4.97]. Identification improved the same controller even though a tuned PD baseline tracked more accurately.
- Filtering changed shifted fit error by +.012 mm [-.030, .055]. The angle estimation improvement did not produce a clear tracking improvement.
- Hybrid minus fit was -.025 mm [-.035, -.014] at the reference load and +.009 mm [-.021, .038] under shift. Both effects were small.
- LQI minus matched gains was +.176 mm [.132, .218] at the reference load and -2.267 mm [-2.734, -1.813] under shift. Integral action helped when the model mismatch was sustained and slightly increased error in the reference condition.
- ARS minus fit was -.017 mm [-.081, .051] at the reference load and -1.712 mm [-2.150, -1.226] under shift. The learned correction transferred in these scenarios but fell short of tuned PD and LQI.

### Figures and recording

![Prediction and tracking errors](example/outcomes.png)

*Figure 1. Mean RMSE and one sample standard deviation across four independent prediction records and ten independent reaching seeds per condition. The identified model uses filtered observations in the tracking panel unless labelled raw. A smaller value indicates less error.*

![Tool error during the reach and hold](example/disturbance.png)

*Figure 2. Selected controllers on seed 5000. Each curve shows the Euclidean distance between the tool centre and the target. The shaded region identifies an external joint torque pulse. This comparison illustrates one paired trial.*

The [recording](recording/Panda-2.1.mp4) is a headless capture of MuJoCo 3.3.7 during a fresh run of the LQI controller on the combined shift, seed 5000. The renderer reads the active plant after every 25 physics steps. No saved joint positions are imposed on the plant during the run. The blue path and dashed orange trace come from the checked trial log. The graph uses the current simulated tool position. The pulse is applied from 2.35 to 2.50 s. The 81 frames include both ends of the four-second experiment. At 20 frames per second the encoded file lasts 4.05 s.

Reproduce it with **python movie.py example recordings** using the platform instructions in the README. The maximum absolute difference between the recorded run and the saved Version 2 trial was zero across the 401 joint states, 400 torque commands, tool and target paths, times, observations, state estimates, references and external pulse. This is a repeatability check. It adds no independent observations to the reported sample.

## 7. Limitations and further work

The combined shift tests a particular mismatch. Changing payload, damping and link inertia together prevents a causal attribution to any one of them. The same rigid-body engine underlies the simulator and estimator. Both assume the same link geometry. The test covers a restricted workspace with fixed noise statistics, direct velocity observations and modest external pulses. Scenario intervals omit variation from policy training, parameter fitting and laboratory conditions.

The earlier Bench 2R study reported fitted joint RMSE of .0244 rad at 100 g and .1183 rad at 350 g. It remains a reproducible planar baseline. The Panda has different tasks, coordinates, loads and gains. Comparing those numbers directly would conflate changes in the experiment with changes in the method.

A follow-up study could vary each source of mismatch separately, then vary payload during a reach. Repeating the training process with independent seeds would quantify variation in the policy. A further comparison could use integrated momentum equations to reduce the bias from noisy acceleration estimates. A held-out set of workspace regions would test whether the same controller remains effective away from the home configuration.

## Sources and provenance

1. Google DeepMind, [MuJoCo Menagerie - Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda). Included model and Apache 2.0 licence in panda/.
2. K. M. Lynch and F. C. Park (2017), [Modern Robotics, Chapter 8 - Dynamics of Open Chains](https://modernrobotics.northwestern.edu/chapters/chapter8/).
3. MuJoCo, [Computation](https://mujoco.readthedocs.io/en/latest/computation.html). Generalised coordinates, bias forces and integration.
4. Q. Leboutet et al. (2021), [Inertial Parameter Identification in Robotics: A Survey](https://www.mdpi.com/2076-3417/11/9/4303), Applied Sciences 11, 4303.
5. R. E. Kalman (1960), [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552).
6. R. Tedrake, [Underactuated Robotics - Linear Quadratic Regulators](https://underactuated.mit.edu/lqr.html).
7. H. Mania, A. Guy and B. Recht (2018), [Simple random search provides a competitive approach to reinforcement learning](https://arxiv.org/abs/1803.07055).

AI-assisted implementation and analysis for review. Measurements come from the archived simulation runs. No hardware testing or peer review has taken place.
