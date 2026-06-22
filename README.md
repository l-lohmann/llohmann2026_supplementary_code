# Energy Balance Model Experiments

Python source code for zero-dimensional and one-dimensional energy balance model experiments on climate stability, Snowball Earth transitions, the Faint Sun Paradox, and greenhouse-gas forcing.

## Repository contents

- `reference_simulation.py` — baseline/reference simulation
- `snowball_earth.py` — Snowball Earth experiment
- `faint_sun.py` — Faint Sun experiment
- `ghg_concentration.py` — greenhouse-gas sensitivity experiment
- `orbital_param.csv` — orbital parameter data used for insolation calculations
- `requirements.txt` — Python dependencies

## Requirements

- Python 3
- `numpy`
- `scipy`
- `matplotlib`

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Running the experiments

Keep `orbital_param.csv` in the same directory as the Python scripts and run one of the following commands from the repository root:

```bash
python reference_simulation.py
python snowball_earth.py
python faint_sun.py
python ghg_concentration.py
```

The scripts display their figures with `matplotlib`.

## Code provenance

The zero-dimensional energy balance model was developed by Leander Lohmann.

The one-dimensional energy balance model is based on the framework of Wagner and Eisenman (2015), adapted and extended for these experiments by Leander Lohmann, including experiment-specific greenhouse-gas forcing and outgoing-longwave-radiation treatments.

The insolation routine is based on previously published code and its original source is acknowledged in the code comments. The implementation and execution of the experiments, analysis, and study-specific adaptations were carried out by Leander Lohmann.

## Notes on reproducibility

The plotting routines include a smoothing step for the 0 °C contour line. Depending on the local `matplotlib` version, small adjustments to that post-processing step may be necessary; this does not affect the underlying model calculations.
