import numpy as np
import torch
from dis_gen.model import VAE
from dis_gen.generation import decode_samples, generate_wyckoffgene, generate_cif_files, unique_novel_filter
from dis_gen.generation import generation_table, print_generation_table
import json, os, sys
import warnings
import logging

warnings.filterwarnings("ignore")

# Model and latent space samples. They can also be given as arguments:
# python Crystal_generation.py <model_dir> <latent_space_file>
# e.g. python Crystal_generation.py all_ICSD_ordered_disordered_best z_samples_gmm.npy
model_dir = sys.argv[1] if len(sys.argv) > 1 else 'all_ICSD_ordered_disordered_NO_ZnVO'
latent_space_file = sys.argv[2] if len(sys.argv) > 2 else 'z_samples_kde.npy'
# optional: max seconds per structure for the charge-neutrality search (None = no limit)
oxidation_time_limit = float(sys.argv[3]) if len(sys.argv) > 3 else None
# latent_space_file = 'z_samples_gmm.npy'
# latent_space_file = 'z_samples_ran.npy'
# latent_space_file = 'z_samples_kde.npy'
# latent_space_file = 'z_sample_test.npy'
# the latent space file is looked up in model_dir, or can be given as a path (e.g. Latent_space/Disordered_ordered/z_samples_kde.npy)
latent_space_path = latent_space_file if os.path.exists(latent_space_file) else f'{model_dir}/{latent_space_file}'
best_model = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the VAE dictionary
if best_model:
    vae_dict = torch.load(model_dir+'/best_vae_model.pth',map_location=torch.device(device),weights_only=False)
    
    train_str = f'Loading VAE model from: {model_dir}/best_vae_model.pth'
    print(train_str)
else: # use exit model
    vae_dict = torch.load(model_dir+'/exit_vae_model.pth',map_location=torch.device(device),weights_only=False)
    train_str = f'Loading VAE model from: {model_dir}/exit_vae_model.pth'
    print(train_str)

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

# Decode the latent space samples
#latent_space_path = 'Latent_space/Disordered_ordered/z_samples_kde_optimized_ZnVO.npy'
cif_save_path = f'{model_dir}/Generated_cif_{os.path.basename(latent_space_path).split("_")[-1].replace(".npy","")}'
if not os.path.exists(cif_save_path):
    os.makedirs(cif_save_path)

# Setup logging
logfile = f'{cif_save_path}/Crystal_generation.log'
logging.basicConfig(filename=logfile, level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(train_str)
logger.info(f"Saving cif files to {cif_save_path}")
logger.info(f"Loading latent space samples from {latent_space_path}")


z_samples = np.load(latent_space_path)

scaler_Y = vae_dict['scaler_Y']

### Load the latent space samples ###
z_samples = np.load(latent_space_path)
z_samples = torch.tensor(z_samples).float().to(device)
# Get the decoded samples
save_dict = decode_samples(z_samples,vae_eval,scaler_Y,device=device)
logger.info(f'Decoded samples shape: {len(save_dict["spacegroup"])}')

# Generate Wyckoff genes
mixiter = None
element_acc = 0.05  
disorder_acc = 0.5
all_wyckoffgenes,sma_int, failed_int = generate_wyckoffgene(save_dict,
                             max_iter=mixiter,
                             element_acc=element_acc,
                             disorder_acc=disorder_acc,
                             shift_frac_coord=True,
                             verbose=False)
if mixiter is not None:
    logger.info(f"Symmetry Matching Accuracy: {100-sma_int/mixiter*100:.2f}%")
    logger.info(f"Number of failed items: {failed_int} of {mixiter} processed, Procentage: {100-failed_int/mixiter*100:.2f}%")
else:
    logger.info(f"Symmetry Matching Accuracy: {100- sma_int/len(save_dict['spacegroup'])*100:.2f}%")
    logger.info(f"Number of failed items: {failed_int} of {len(save_dict['spacegroup'])} processed, Procentage: {100-failed_int/len(save_dict['spacegroup'])*100:.2f}%")

# Sample the cif files from the Wyckoff genes
all_cifs,cifs_wyckoffgene,cif_stats = generate_cif_files(
                                all_wyckoffgenes,
                                maxiter=None,
                                validity_check=True,
                                charge_neutral=True,
                                validity_primitive=False,
                                symmetry_analyzer=True, 
                                verbose=False, 
                                two_oxidation_state=False,
                                logger=logger,
                                return_stats=True,
                                oxidation_time_limit=oxidation_time_limit)

# Unique & novel filter based on the SWORD labels of known structures (Data_reference, labels only)
script_dir = os.path.dirname(os.path.abspath(__file__))
references = {
    'ICSD_disordered': os.path.join(script_dir, 'Data_reference/ICSD_disordered_SWORD_label_only.csv.gz'),
    'LeMat_ICSD_ordered': os.path.join(script_dir, 'Data_reference/LeMat_ICSD_ordered_SWORD_label_only.csv.gz'),
}
# The disordered ICSD reference is not distributed (ICSD licence, see README). Use the references that are available.
missing = [k for k, p in references.items() if not os.path.exists(p)]
if missing:
    msg = (f'Reference table(s) not found: {missing}. Novelty is only evaluated against the available references. ')
    if 'ICSD_disordered' in missing:
        msg += ('Without ICSD_disordered, disordered structures are NOT checked against known disordered ICSD structures, '
                'so U.N. is over-estimated for them (see README).')
    print('WARNING: ' + msg)
    logger.warning(msg)
    references = {k: p for k, p in references.items() if k not in missing}
if not references:
    raise FileNotFoundError('No reference tables found in Data_reference/ (see README).')

# unique: only the first structure with a given SWORD label is kept
# novel : the SWORD label is not in any of the references (is_novel_<name> in df_un gives it per reference)
un_cifs, un_wyckoffgene, df_un = unique_novel_filter(all_cifs, cifs_wyckoffgene,
                                                     reference=references,
                                                     unique=True,
                                                     novel=True)

# Summary per category (ordered / disordered)
novel_cols = [c for c in df_un.columns if c.startswith('is_novel')]
summary = df_un.groupby('is_disordered')[['is_unique'] + novel_cols + ['keep']].sum().assign(total=df_un.groupby('is_disordered').size())
print(summary.to_string())
logger.info('Unique and novel summary per category (is_disordered):\n' + summary.to_string())

# Evaluation table (as in the paper): generation accuracy, SMA, space group, validity, charge neutrality and U.N.
n_samples = mixiter if mixiter is not None else len(save_dict['spacegroup'])
tag = os.path.basename(latent_space_path).replace('.npy', '')
name = {'kde': 'KDE', 'gmm': 'GMM', 'ran': 'Gaussian', 'test': 'Test set', 'optimized': 'KDE optimized'}.get(
    tag.split('_')[-1], tag)

table = generation_table(name, n_samples, sma_int, failed_int, cif_stats, df_un)

# Run the script for each latent space and concatenate the rows (the csv files) to get the full table
_ = print_generation_table(table, logger=logger)      # print and write the table to the log
# _ = print_generation_table(table, latex=True)

# Save the table as csv, together with the SWORD labels of all valid structures
table.to_csv(os.path.join(cif_save_path, f'{tag}_evaluation_table.csv'))
df_un.to_csv(os.path.join(cif_save_path, f'{tag}_sword_labels.csv'), index_label='index')

# Save the valid structures (all_cifs) and the valid, unique and novel structures (un_cifs)
def save_cifs(cif_list, wyckoffgene_list, indices, folder):
    """Write the cif files to folder and a json file with all cif lines. indices are the positions in all_cifs."""
    os.makedirs(folder, exist_ok=True)
    for i, cif_lines, gene in zip(indices, cif_list, wyckoffgene_list):
        composition = gene['structure_pymatgen'].composition
        with open(os.path.join(folder, f'{i}_{composition}_spg_{gene["spacegroup"]}.cif'), 'w') as f:
            f.write(cif_lines)
    with open(folder + '_cif_dict.json', 'w') as f:
        json.dump({int(i): cif_lines for i, cif_lines in zip(indices, cif_list)}, f)

# All valid structures
valid_dir = os.path.join(cif_save_path, tag)
save_cifs(all_cifs, cifs_wyckoffgene, range(len(all_cifs)), valid_dir)

# Valid, unique and novel structures. Same index in the file names as in the valid structures.
un_index = df_un.index[df_un['keep']]
un_dir = os.path.join(cif_save_path, tag + '_unique_novel')
save_cifs(un_cifs, un_wyckoffgene, un_index, un_dir)

logger.info(f'Saved {len(all_cifs)} valid structures to {valid_dir}')
logger.info(f'Saved {len(un_cifs)} valid, unique and novel structures to {un_dir}')
print(f'Saved {len(all_cifs)} valid structures to {valid_dir}')
print(f'Saved {len(un_cifs)} valid, unique and novel structures to {un_dir}')
