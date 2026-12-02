# Dis-GEN: Disordered crystal structure generation
A VAE model for generating disordered inorganic crystal structures using Wyckoff positions.

When using Dis-GEN, please cite: https://doi.org/10.48550/arXiv.2507.18275

## Contents
1. [Installation](#1-installation)
2. [Using the models from the paper](#2-using-the-models-from-the-paper)
3. [Training your own model](#3-training-your-own-model)
4. [Tasks with a trained model](#4-tasks-with-a-trained-model)
5. [Folders and data files](#5-folders-and-data-files)

## 1. Installation
Python >= 3.11 is required. After cloning the GitHub repository, install Dis-GEN with
```bash
pip install .
```
This also installs [SWORD](https://github.com/YuyaoHuang330/SWORD), which is needed for the uniqueness and novelty evaluation.

Optional extras:
```bash
pip install ".[notebooks]"  # plotting notebooks (seaborn, jupyter)
```

## 2. Using the models from the paper
The model used in the paper "Dis-GEN: Disordered crystal structure generation" can be accessed from [here](https://data.dtu.dk/articles/software/The_models_used_in_i_Dis-GEN_Disordered_Crystal_Structure_Generation_i_/29827481).

To use a VAE model, copy its folder (containing "best_vae_model.pth") into the GitHub repository and update the model path accordingly. Most scripts take the model folder as their first argument, e.g.
```bash
python Crystal_generation.py all_ICSD_ordered_disordered_best z_samples_kde.npy
```
The scripts expect the latent vectors of a model (for example "z_sample_train.npy" and "z_samples_kde.npy") inside the model folder. Precomputed latent vectors are provided in "Latent_space/" (see [Folders and data files](#5-folders-and-data-files)): copy them into the model folder, dropping "ICSD_" from the file names ("z_sample_ICSD_train.npy" becomes "z_sample_train.npy").

## 3. Training your own model
**1. Create the crystal representation.** The crystal structures must be represented correctly before training:
```bash
python crystal_rep.py structures.csv --name my_dataset --query_ID_name CollectionCode
```
"structures.csv" (or a ".pkl" file with a pandas DataFrame) must contain a column "cif" with the CIF strings of the structures and an ID column (set with `--query_ID_name`, default "CollectionCode"). An optional column "is_disorder" marks disordered structures. Use `python crystal_rep.py --help` for all options. If your structures are not available as CIF strings, make sure they are Pymatgen "Structure" objects (a ".pkl" list of Pymatgen structure dictionaries can be loaded with `--load_from_pickle`).

The script saves the structures using an atomic representation describing the Wyckoff sites ("atomic_features_<name>.npy") and a crystal representation describing the lattice coordinates and space group ("crystal_features_<name>.npy"). It also saves the space groups, the Wyckoff dictionaries, the symmetrized structures and the structure IDs.

**2. Train the VAE.** Set the paths to the atomic and crystal representation files in "config.toml" (paths are relative to the folder you run the script from) along with the other training parameters, then run
```bash
python train.py
```
Options given on the command line take precedence over "config.toml", e.g. `python train.py --epochs 10 --output_dir my_model`. The output folder contains the trained models ("best_vae_model.pth", "exit_vae_model.pth"), the train/validation/test split ("datasplits.json"), the used configuration, the training log and the loss curves.

## 4. Tasks with a trained model
After getting a VAE model, several tasks can be performed:

1) **Reconstruction error**: To evaluate reconstruction accuracy on a known test set, use "reconstruction_error.ipynb". The corresponding training loss curve can be plotted using "train_plot.ipynb".

2) **Latent space estimation**: The latent space of the train, validation, or test set can be estimated using KDE, GMM, or a multivariate Gaussian distribution.
   - "extract_latent_space.py" encodes the train, validation and test sets of a model into "z_sample_train.npy", "z_sample_val.npy" and "z_sample_test.npy" (set `model_dir` at the top of the script). Precomputed latent vectors for ICSD are provided for all three subsets in "Latent_space/".
   - `python latent_space_prediction.py <model_dir>` fits the KDE, GMM and Gaussian ("ran") distributions to the training latent vectors and saves the sampled latent vectors ("z_samples_kde.npy", "z_samples_gmm.npy", "z_samples_ran.npy") in the model folder.
   - The estimated latent spaces (KDE, GMM and Gaussian) are also available in "Latent_space/".
   - "latent_space_plot.ipynb" visualizes the latent spaces via t-SNE.

3) **Unconditional generation of structures**: You can generate disordered crystal structures from any latent space vector using "Crystal_generation.py" or "Crystal_generation.ipynb". For large-scale generation, the ".py" script is recommended for HPC submission due to the computationally intensive process of aligning fractional coordinates to the nearest Wyckoff site.
   ```bash
   python Crystal_generation.py <model_dir> <latent_space_file> [max_seconds_per_structure]
   ```
   The latent space file is looked up in the model folder, or can be given as a path. The optional last argument limits the time spent on the charge-neutrality check of one structure (structures with many elements can take very long; structures exceeding the limit count as not charge neutral). The script saves the valid structures, the unique and novel structures (see 5), the SWORD labels and the evaluation table (generation accuracy, SMA, space group, validity, charge neutrality and U.N.) in a sub-folder of the model folder, together with a log file.

4) **Conditional generation of structures**: By optimizing the latent space based on specific conditions, you can generate targeted structures. An example for the "Zn-V-O" chemical space is provided in "latent_space_optimization.py", using gradient descent in the latent space. Other conditions can be formulated and implemented similarly. The script is run as
   ```bash
   python latent_space_optimization.py <model_dir> [batch_size] [output_file] [learning_rate] [epochs] [coeff_element]
   ```
   and needs "z_sample_train.npy" in the model folder.

5) **Uniqueness and novelty**: "unique_novel_filter" in "dis_gen/generation.py" keeps the unique and novel structures from the output of "generate_cif_files" (see "Crystal_generation.ipynb"), which has already checked the validity and charge neutrality of the structures. Uniqueness and novelty use [SWORD](https://github.com/YuyaoHuang330/SWORD) labels. A structure is unique if it is the first with its SWORD label, and novel if its label is not in any reference table.
   - **Reference tables**: "Crystal_generation.py" compares against the label-only tables in "Data_reference/". The ordered reference ("LeMat_ICSD_ordered_SWORD_label_only.csv.gz") is provided. The disordered ICSD reference ("ICSD_disordered_SWORD_label_only.csv.gz") is derived from ICSD and cannot be distributed. It can be provided by writing to the author (martin.petersen@ntu.edu.sg) with proof of a valid ICSD licence. Without it, "Crystal_generation.py" prints a warning and evaluates novelty against the available references only. Disordered structures are then not compared with known disordered ICSD structures, so their U.N. is over-estimated.

## 5. Folders and data files
| Path | Content |
|---|---|
| "dis_gen/" | The Dis-GEN package: VAE model, loss function, crystal representation, generation and filters. |
| "data/atom_init.json", "data/atomic_features.csv" | Element embedding and atomic features used by the crystal representation. |
| "data/wyckoff-position-*.json" | Wyckoff position multiplicities and parameters. |
| "data/data_ICSD_ids_disordered_only/" | ICSD CollectionCodes of the train, validation and test sets of the disordered-only model (all_ICSD_disordered). |
| "data/data_ICSD_ids_disordered_ordered/" | ICSD CollectionCodes of the train, validation and test sets of the ordered and disordered model (all_ICSD_ordered_disordered_best). |
| "Latent_space/Disordered_only/", "Latent_space/Disordered_ordered/" | Precomputed latent vectors of the train, validation and test sets of the two models ("z_sample_ICSD_*.npy"), and the KDE, GMM and Gaussian ("ran") latent spaces ("z_samples_*.npy"). "Disordered_ordered" also contains the optimized Zn-V-O latent space ("z_samples_kde_optimized_ZnVO.npy"). |
| "Data_reference/" | SWORD labels of known structures used for the novelty evaluation (see 5). |

The CollectionCode lists were reconstructed from the datasets used for training, so a few structures (less than 0.2%) could not be assigned to an ID and are not listed.
