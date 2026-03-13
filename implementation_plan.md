## NIfTI-FitT1 Implementation Plan

### Objective
Build a complete Python project that:
- Simulates inversion recovery MRI data in NIfTI format.
- Loads a YAML configuration file.
- Fits the inversion recovery signal model voxel-wise using `scipy.optimize.curve_fit`.
- Parallelizes fitting across valid voxels with `joblib`.
- Writes fitted `T1` and `S0` parameter maps as 3D NIfTI outputs.

### Planned File Structure
- `requirements.txt`
- `README.md`
- `simulate_data.py`
- `src/models.py`
- `src/fitters.py`
- `src/config.py`
- `src/pipeline.py`

### Design Plan
1. Physics layer
- Define an abstract base model interface for compartment models.
- Implement an inversion recovery model using:
  `abs(S0 * (1 - 2 * exp(-TI / T1)))`

2. Optimization layer
- Build a fitter class wrapping `scipy.optimize.curve_fit`.
- Accept configurable initial guesses and bounds.
- Fail safely by returning `NaN` parameters on unsuccessful fits.

3. Configuration layer
- Read `config.yaml` with a dedicated configuration manager.
- Validate presence and types of required keys.

4. Pipeline layer
- Load a 4D NIfTI image and verify that the time dimension matches the inversion times.
- Compute a mean-signal mask from the 4th dimension.
- Flatten valid voxels for efficient parallel fitting.
- Reconstruct 3D parameter maps and save them with the original affine.

5. Simulation script
- Generate a synthetic 10x10x10 brain-like sphere with known `T1` and `S0`.
- Simulate signals at `[100, 400, 1000, 2000]` ms.
- Add Gaussian noise and save a matching configuration file.

6. Verification
- Create a virtual environment and install dependencies.
- Run the simulator to generate test data.
- Run the pipeline and verify output maps are written successfully.

### Validation Notes
- The simulator and pipeline should run from the project root.
- The output should include:
  - `fake_data.nii.gz`
  - `config.yaml`
  - `output/T1_map.nii.gz`
  - `output/S0_map.nii.gz`
