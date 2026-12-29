# A short guide to the Panda study

Run the smoke profile and open Panda-report.md alongside the code. Work through one saved reach before changing the model.

| Question | Code | Exercise |
|---|---|---|
| How does a joint angle affect tool position? | robot.Physics.tcp and test_spatial.test_jacobian | Perturb one joint by a microradian. Compare the displacement with the corresponding Jacobian column. |
| Where does coupling enter? | robot.Physics.terms | Inspect M at HOME. Apply a unit torque to one axis after bias cancellation and solve for all seven accelerations. |
| Which signals identify the arm? | inference.acquire | Count the cycles in each six-second record. Compare desired motion and measured torque spectra. |
| What can be estimated? | inference.blocks and fit | Identify the 15 columns and check the smallest singular value. Explain why unknown payload geometry would change the regressor. |
| Why is the estimate biased? | diagnostics.diagnostics | Compare the mass interval with the simulator setting. Distinguish systematic error from variation between records. |
| Does filtering help? | inference.gain and estimate | Compare raw and filtered errors on the same observations. Check whether the result predicts the closed-loop comparison. |
| What does learning add? | inference.hidden and Predictor.dyn | Plot the seven fitted residual functions over rates from -2 to 2 rad/s. Explain what these features cannot represent. |
| How does integral action work? | feedback.trial | Substitute the ideal inverse controller into the plant equation. Compare matched and LQI under each load. |
| What did reinforcement learning optimise? | feedback.search | Follow one perturbation pair and the three validation seeds. Explain why a better validation return need not minimise tool RMSE. |
| How strong is the evidence? | figures.report | Recalculate one paired difference by seed. Explain why treating 401 observations as independent trials would exaggerate precision. |

## Reproduce one result

~~~python
import numpy as np
from inference import Predictor, forecast
with np.load("example/fit.npz") as model, np.load("example/test_400.npz") as data:
    predictor = Predictor(model["p"], model["weights"])
    print(list(forecast(data, predictor)))
with np.load("example/LQI_1.npz") as reach:
    difference = reach["xyz"] - reach["target"]
    print(1000 * np.sqrt(np.mean(np.sum(difference**2, axis=1))))
~~~

The first printout gives one test trajectory at two horizons. The second is the tool RMSE in millimetres for shifted seed 5000. Compare each with its own CSV row before looking at group means.

For a first extension, vary payload alone in a separate copy. Freeze the controllers, reserve fresh seeds and retain the original study results. Compare the paired differences with those for the combined shift.
