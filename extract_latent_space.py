import json, re
import numpy as np
import torch
import toml
from dis_gen.model import VAE

# Set the path to the trained model and load the data splits and datasets
model_dir = 'all_ICSD_ordered_disordered_best'
best_model = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the VAE dictionary
if best_model:
    vae_dict = torch.load(model_dir+'/best_vae_model.pth',map_location=torch.device(device),weights_only=False)
    print(f'Loading VAE model from: {model_dir}/best_vae_model.pth')
else: # use exit model
    vae_dict = torch.load(model_dir+'/exit_vae_model.pth',map_location=torch.device(device),weights_only=False)
    print(f'Loading VAE model from: {model_dir}/exit_vae_model.pth')

# extract the data splits from the training log
with open(model_dir + '/datasplits.json', 'r') as f:
    datasplits = json.load(f)
train_ids = datasplits['train']
val_ids = datasplits['val']
test_ids = datasplits['test']
print(f'Tot: {len(train_ids) + len(val_ids) + len(test_ids)}, Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}')

# load configurations from the training log
with open(model_dir+'/config.toml', 'r') as f:
    config = toml.load(f)
print(f'Loading dataset from: {config["dataset_atomic"]}')
print(f'Loading dataset from: {config["dataset_crystal"]}')
dataset_atomic = np.load(config['dataset_atomic'])
dataset_crystal = np.load(config['dataset_crystal'])

X_train_atomic,X_val_atomic,X_test_atomic = dataset_atomic[train_ids], dataset_atomic[val_ids], dataset_atomic[test_ids]

Y_train_crystal,Y_val_crystal,Y_test_crystal = dataset_crystal[train_ids], dataset_crystal[val_ids], dataset_crystal[test_ids]

print(f'X_train_atomic: {X_train_atomic.shape}, Y_train_crystal: {Y_train_crystal.shape}')
print(f'X_val_atomic: {X_val_atomic.shape}, Y_val_crystal: {Y_val_crystal.shape}')
print(f'X_test_atomic: {X_test_atomic.shape}, Y_test_crystal: {Y_test_crystal.shape}')

# Transform crystal features back to original scale
scaler_Y = vae_dict['scaler_Y']
Y_train_crystal[:,:6] = scaler_Y.fit_transform(Y_train_crystal[:,:6])
Y_val_crystal[:,:6] = scaler_Y.transform(Y_val_crystal[:,:6])
Y_test_crystal[:,:6] = scaler_Y.transform(Y_test_crystal[:,:6])

# Make them all tensors
X_train_atomic = torch.tensor(X_train_atomic, dtype=torch.float32)
X_val_atomic = torch.tensor(X_val_atomic, dtype=torch.float32)
X_test_atomic = torch.tensor(X_test_atomic, dtype=torch.float32)

Y_train_crystal = torch.tensor(Y_train_crystal, dtype=torch.float32)
Y_val_crystal = torch.tensor(Y_val_crystal, dtype=torch.float32)
Y_test_crystal = torch.tensor(Y_test_crystal, dtype=torch.float32)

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

# Extract the latent space representations for the test set and save them to a numpy file
z_mean_train, z_var_train = vae_eval.encode(X_train_atomic,Y_train_crystal)
z_sample_train = vae_eval.sampling(z_mean_train, z_var_train)
np.save(f'{model_dir}/z_sample_train.npy',z_sample_train.detach().numpy())

z_mean_val, z_var_val = vae_eval.encode(X_val_atomic,Y_val_crystal)
z_sample_val = vae_eval.sampling(z_mean_val, z_var_val)
np.save(f'{model_dir}/z_sample_val.npy',z_sample_val.detach().numpy())

z_mean_test, z_var_test = vae_eval.encode(X_test_atomic,Y_test_crystal)
z_sample_test = vae_eval.sampling(z_mean_test, z_var_test)
np.save(f'{model_dir}/z_sample_test.npy',z_sample_test.detach().numpy())