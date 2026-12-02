import re, joblib, json
import numpy as np
from ase.data import chemical_symbols
import torch
from sklearn.neighbors import KernelDensity
from dis_gen.model import VAE

# Load the VAE model
import sys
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
vae_eval.to(device)

load_str = f'{model_dir}/z_sample_train.npy'

# load the latent space
z_sample_train = np.load(load_str)

# Fit KDE 
kde = KernelDensity(kernel='gaussian', bandwidth=0.25)
kde.fit(z_sample_train)

# Assume the shape of z is [batch_size, latent_dim], where batch_size is the number of samples to optimize
# For example, let's optimize 1000 samples with 256-dimensional latent vectors
# Training parameters
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 200
latent_dim = 256
coeff_element = float(sys.argv[6]) if len(sys.argv) > 6 else 10
epsilon = 1e-8
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01

# Define the conditions
element_list = ['Zn','V','O'] # elements
occupaction = [1,1,1] # occupaction

# Initialize z as a learnable parameter
z = torch.nn.Parameter(torch.tensor(kde.sample(n_samples=batch_size), dtype=torch.float32,device=device), requires_grad=True)

z0 = z.detach().clone()

# Optional extra conditions as key=value arguments (all off by default)
extra = dict(a.split('=') for a in sys.argv[8:] if '=' in a)
ord_w = float(extra.get('ord_w', 0))
sg_w = float(extra.get('sg_w', 0))
sg_id = int(extra['sg_id']) if 'sg_id' in extra else None
prox_w = float(extra.get('prox_w', 0))
print('extra conditions:', dict(ord_w=ord_w, sg_w=sg_w, sg_id=sg_id, prox_w=prox_w))

# Define the optimizer for z
optimizer = torch.optim.Adam([z], lr=lr)


### Element condition ###
target_element = torch.zeros(len(element_list),101,device=device) # 101 is the number of elements including vacancy
for i,ele in enumerate(element_list):
    target_element[i][chemical_symbols.index(ele)-1] = occupaction[i] # zero index
if not (len(sys.argv) > 7 and sys.argv[7] == 'novac'): target_element[-1,-1] = 1 # include vacancy (skipped with 'novac': it overwrites the last element row)
target_element = target_element.repeat(batch_size,1, 1)

print('target_element:',target_element.shape)

target_element_all = torch.zeros(101,device=device) # 101 is the number of elements including vacancy

for i,ele in enumerate(element_list):
    target_element_all[chemical_symbols.index(ele)-1] = 1 # zero index
target_element_all[-1] = 1 # include vacancy
target_element_all = target_element_all.repeat(9, 1)
print('target_element_all:',target_element_all.shape)

# Optimization loop to modify latent samples z
for step in range(epochs):  # You can adjust the number of steps as needed
    optimizer.zero_grad()    
    # Use z directly to predict the space group (without decoding it)
    element,wyckoff_multiplier,frac_coords,wyckoff_letter, sg, lattice,disordered_site = vae_eval.decode(z)

    # Element loss
    element_loss = torch.zeros(batch_size,device=device) # Initialize element loss for each sample in the batch
    for i in range(batch_size):

        
        element_loss[i] = torch.square(element[i,:,:]-target_element_all).sum(axis=1).mean(axis=0)

        element_loss[i] += torch.square(element[i,:target_element.shape[1],:]-target_element[i]).sum(axis=1).mean(axis=0)
        
    if element_loss.shape[0] != 1:
        element_loss = torch.mean(element_loss)

    # Total loss
    loss = coeff_element*element_loss

    # Optional extra conditions (set with key=value arguments, e.g. ord_w=10 sg_id=227 sg_w=10 prox_w=1)
    if ord_w > 0: # ordered structures: push the disordered-site logits down (sigmoid -> 0)
        loss = loss + ord_w*torch.nn.functional.softplus(disordered_site).mean()
    if sg_w > 0 and sg_id is not None: # target space group (1-indexed)
        loss = loss + sg_w*torch.nn.functional.cross_entropy(sg, torch.full((batch_size,), sg_id-1, device=device, dtype=torch.long))
    if prox_w > 0: # stay close to the initial KDE samples (keeps structures valid)
        loss = loss + prox_w*torch.square(z-z0).mean()

    # Backpropagate to compute gradients
    loss.backward()
        
    # Update the latent vector z using gradient descent
    optimizer.step()
    # Print the loss and progress every 10 steps (or adjust as needed)
    if step % 10 == 0:
        print(f"Step {step}, Loss: {loss.item()}")

# predict SPG
z = z.cpu().detach().numpy()

# Save the optimized latent space
np.save(f'{model_dir}/' + (sys.argv[3] if len(sys.argv) > 3 else 'z_samples_kde_optimized.npy'), z)
