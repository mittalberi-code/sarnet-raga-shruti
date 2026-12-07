# Robust deep learning for raga identification under automatic pitch correction

Code and results for the paper *Robust Deep Learning for Raga Identification under Automatic Pitch Correction with Randomised-Correction Training* (H. K. Mittal, submitted).

The study models pitch correction (Auto-Tune style) as quantization operators with a strength α, a grid offset θ and a retune time τ, checks the theory on 780 concert recordings, and compares classical recognisers with SAR-Net, a convolutional–recurrent network trained on clean, tonic-grid-corrected or randomly corrected recordings.

## Repository layout

```
data/prep_raga_features.py   build raga_compact.npz from the Zenodo features zip
src/data.py                  load the compact dataset
src/feats.py                 pitch distributions, shruti descriptors, TDMS
src/deep.py                  SAR-Net and its training loop
src/run_experiments.py       correction operators and all experiments
src/analyse_results.py       mean ± SD over seeds, McNemar tests -> summary.json
src/theory_check.py          numerical check of the theorems (Table 2)
src/make_figures.py          Figs. 2 and 3
results/                     per-seed predictions, summary.json, theory and offset tables
figures/                     figures used in the paper
```

## Data

Download *Indian Art Music Raga Recognition Dataset (features)* from Zenodo, [doi:10.5281/zenodo.7278506](https://doi.org/10.5281/zenodo.7278506), place the zip in `data/` and run:

```bash
pip install -r requirements.txt
cd data && python prep_raga_features.py      # writes data/raga_compact.npz
```

## Reproducing the results

```bash
cd src
D=../data/raga_compact.npz; O=../results
python run_experiments.py $D $O random 0                                   # baselines, SAR-Net, CA-SAR-Net, ablation
python run_experiments.py $D $O random 0 sarnet_rcm rcm                    # RC-SAR-Net, seed 0
python run_experiments.py $D $O random 1 sarnet,sarnet_ca,sarnet_rcm main
python run_experiments.py $D $O random 2 sarnet,sarnet_ca,sarnet_rcm main
python run_experiments.py $D $O artist 0 sarnet,sarnet_rcm main            # artist-disjoint folds
python analyse_results.py $O
python theory_check.py $D $O/theory_shifted.csv
python make_figures.py $O ../figures
```

The experiments take about 4.5 hours on a two-core CPU; no GPU is needed. `results/` already contains every output, so `analyse_results.py`, `make_figures.py` and the tables in the paper can be checked without retraining.

## Licence

MIT. The dataset is distributed by its authors under its own licence.
