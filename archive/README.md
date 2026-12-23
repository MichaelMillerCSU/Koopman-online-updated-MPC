# Archived code

This folder preserves the previous repository layout at commit `2246957`. For the Python quick start, see the [current README](../README.md). See the [errata](../ERRATA.md) for corrections to the paper.

## Code organization and quick start

The [`Launcher/`](./Launcher) directory contains the MATLAB examples.

| System | Folder |
|---|---|
| Duffing oscillator | [`Launcher/Duffing/`](./Launcher/Duffing) |
| Van der Pol oscillator | [`Launcher/VDP/`](./Launcher/VDP) |
| Cascaded tanks | [`Launcher/Tank/`](./Launcher/Tank) |

Open the corresponding example folder in MATLAB, set it as the current directory, and run the main script. Adjust the simulation parameters at the beginning of each script. Keep the supplied weights and supporting functions in their existing relative locations. The tanks example also uses `Encoder_Tank.m` and `rbf.m` in its folder.

### MATLAB dependencies

- MATLAB Optimization Toolbox
- MOSEK
- YALMIP
- MATLAB Deep Learning Toolbox

## Original implementations and training

This archive contains the original implementation and training files.

- `duffing.py` and `vanderpol.py` contain the original Python simulation and plotting workflows for the Duffing and Van der Pol examples.
- `DeepLearning_KoopmanControl_Approach3.py` is the neural-network training script.
- The `.pkl` files contain trained encoder and decoder parameters, $\theta_E$ and $\theta_D$.
- The one-dimensional system example and its KMAE-trained lifting function are in this folder.

MATLAB-compatible encoder weights for the three examples are supplied in the corresponding folders under `Launcher/`, as listed above. The cascaded tanks example is in [`Launcher/Tank/`](./Launcher/Tank).
