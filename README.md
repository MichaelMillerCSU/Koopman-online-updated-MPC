# Koopman-online-updated-MPC

Code and data accompanying the paper **Learning Model Predictive Control of Nonlinear Systems with Time-varying Parameters Using Koopman Operator.**

## Code organization and quick start

The [`Launcher/`](./Launcher) directory contains the MATLAB examples:

| System | Folder |
|---|---|
| Duffing oscillator | [`Launcher/Duffing/`](./Launcher/Duffing) |
| Van der Pol oscillator | [`Launcher/VDP/`](./Launcher/VDP) |
| Cascaded tanks | [`Launcher/Tank/`](./Launcher/Tank) |

Open the corresponding example folder in MATLAB, set it as the current directory, and run the main script. Adjust the simulation parameters at the beginning of each script. Keep the supplied weights and supporting functions in their existing relative locations; the tanks example also uses `Encoder_Tank.m` and `rbf.m` in its folder.

Dependencies:

- MATLAB Optimization Toolbox
- MOSEK
- YALMIP
- MATLAB Deep Learning Toolbox

## Original implementations and training

The original implementation and training files are stored in the repository root:

- `duffing.py` and `vanderpol.py` contain the original Python simulation and plotting workflows for the Duffing and Van der Pol examples.
- `DeepLearning_KoopmanControl_Approach3.py` is the neural-network training script.
- The `.pkl` files contain trained encoder and decoder parameters, $\theta_E$ and $\theta_D$.
- The one-dimensional system example and its KMAE-trained lifting function are also stored in the repository root.

MATLAB-compatible encoder weights for the three examples are supplied in the corresponding folders under `Launcher/`, as listed above. The cascaded tanks example is in [`Launcher/Tank/`](./Launcher/Tank).

## Erratum

In Table 2 of the paper, the encoder architecture for the cascaded tanks example is listed as **2 -> 100 -> 100 -> 6**.

The released encoder, [`Launcher/Tank/Encoder_Tank.m`](./Launcher/Tank/Encoder_Tank.m), loads `Weights/Tank_New.mat` and uses **2 -> 100 -> 100 -> 10**, producing a **10-dimensional lifted representation**. The encoder configuration in Table 2 should therefore read **2 -> 100 -> 100 -> 10** to match the released implementation.

The implementation should include model warmup steps before solving the LMI for $P_k$, followed by a check of the solver result and a fallback mechanism in case of failure.
