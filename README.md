# Dis-GEN: Disordered crystal structure generation
A VAE model for generating disordered structures using Wyckoff positions. 

To install Dis-GEN, use the following command after cloning the GitHub repository:
```bash
pip install .
```

To train the VAE model, ensure that the crystal structures are represented correctly. This is done by running 
```bash
python crystal_rep.py
```
, where you must specify a JSON file containing the string paths to your crystal structures in CIF format. If such a JSON file is unavailable, structures can also be read using other methods—just make sure they are Pymatgen "Structure" objects. The script will save the structures using an atomic representation to describe Wyckoff sites and a crystal representation describing the lattice coordinates and space group. 

Once the representations are generated, set the paths to the atomic and crystal representation files in "config.toml" along with other training parameters. Then, train the VAE model using
```bash
python train.py
```

The model used in the paper "Dis-GEN: Disordered crystal structure generation" can be accessed from [here](https://data.dtu.dk/articles/software/The_models_used_in_i_Dis-GEN_Disordered_Crystal_Structure_Generation_i_/29827481).

To use the VAE model, copy it into the GitHub repository and update the model path accordingly.

After getting a VAE model, several tasks can be performed: 
1) **Reconstruction error**: To evaluate reconstruction accuracy on a known test set, use "reconstruction_error.ipynb". The corresponding training loss curve can be plotted using "train_plot.ipynb"
2) **Latent space estimation**: The latent space of the train, validation, or test set can be estimated using KDE, GMM, or a multivariate Gaussian distribution. Precomputed latent vectors for ICSD ("z_sample_NewICSD.npy") are provided for all three subsets. Use "latent_space_prediction.py" to estimate the latent space, and "latent_space_plot.ipynb" to visualize it via t-SNE. Latent space estimations based on KDE, GMM, and a multivariate Gaussian (ran) are available for "z_sample_NewICSD_train.npy" in the "Decoded_data" folder.
3) **Unconditional generation of structures**: You can generate disordered crystal structures from any latent space vector using "Crystal_generation.py" or "Crystal_generation.ipynb".  For large-scale generation, the ".py" script is recommended for HPC submission due to the computationally intensive process of aligning fractional coordinates to the nearest Wyckoff site.
4) **Conditional generation of structures**: By optimizing the latent space based on specific conditions, you can generate targeted structures. An example for the "Zn-V-O" chemical space is provided in "latent_space_optimization.py", using gradient descent in the latent space. Other conditions can be formulated and implemented similarly.

When using Dis-GEN, please cite:
https://doi.org/10.48550/arXiv.2507.18275
