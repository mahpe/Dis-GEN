import sys
import numpy as np
import torch
from sklearn.neighbors import KernelDensity
from sklearn.mixture import GaussianMixture
from dis_gen.model import VAE

# Usage: python latent_space_prediction.py [model_dir]
# model_dir must contain best_vae_model.pth (or exit_vae_model.pth) and z_sample_train.npy / z_sample_test.npy
# (see extract_latent_space.py). The KDE, GMM and Gaussian samples are saved in model_dir.
# Load the VAE model
model_dir = sys.argv[1] if len(sys.argv) > 1 else 'all_ICSD_ordered_disordered_best'
best_model = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the VAE dictionary
if best_model:
    vae_dict = torch.load(model_dir+'/best_vae_model.pth',map_location=torch.device(device),weights_only=False)
    print(f'Loading VAE model from: {model_dir}/best_vae_model.pth')
else: # use exit model
    vae_dict = torch.load(model_dir+'/exit_vae_model.pth',map_location=torch.device(device),weights_only=False)
    print(f'Loading VAE model from: {model_dir}/exit_vae_model.pth')

# Load the VAE model
feature_dim = 183
wyckoff_dim = 9
crystal_dim = 236
kernel = [5,3,2]
stride = [2,3,2]
max_filter = 16
latent_dim = 256
vae_eval = VAE(feature_dim, 
                wyckoff_dim, 
                crystal_dim,
                space_group_dim =230,
                lattice_dim=6,
                stride=stride,
                kernel=kernel,
                latent_dim=latent_dim,
                max_filter=max_filter,
                verbose=False,)

vae_eval.load_state_dict(vae_dict['model'])

## Load the train latents space
z_sample_train = np.load(f'{model_dir}/z_sample_train.npy')
z_sample_test = np.load(f'{model_dir}/z_sample_test.npy')
# Estimate latent space distribution
batch_size = len(z_sample_test) #10000
print(f'Fitting latent space with {batch_size} samples')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# KDE for latent space
kde = KernelDensity(kernel='gaussian', bandwidth=0.25)
kde.fit(z_sample_train)
# Sample from the learned distribution
z_samples_kde = torch.tensor(kde.sample(n_samples=batch_size)).float().to(device)
np.save(f'{model_dir}/z_samples_kde.npy', z_samples_kde.cpu().numpy())

# GMM for latent space
gmm = GaussianMixture(n_components=5, covariance_type='full')
gmm.fit(z_sample_train)

# Sample from the learned distribution
z_samples_gmm = torch.tensor(gmm.sample(n_samples=batch_size)[0]).float().to(device)
np.save(f'{model_dir}/z_samples_gmm.npy', z_samples_gmm.cpu().numpy())

# Random sampling from latent space
z_sample_ran = torch.randn(batch_size, latent_dim)
np.save(f'{model_dir}/z_samples_ran.npy', z_sample_ran.cpu().numpy())