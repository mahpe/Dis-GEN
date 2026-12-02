
from pymatgen.core import Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from tqdm import tqdm
from pymatgen.core import Structure
import numpy as np
from pyxtal.symmetry import Group
import pandas as pd
from ase.data import chemical_symbols
import numpy as np
from pymatgen.io.cif import CifParser
import torch
import torch.nn.functional as F
from tqdm import tqdm
from dis_gen.csp_filter import structure_validity,oxidation_state_validity,Symmetry_matching_accuracy
from collections import defaultdict
import pyxtal as px
from pyxtal.symmetry import search_cloest_wp, Group
from sword import get_sword_label
import os


SG_SYM = {spacegroup: Group(spacegroup) for spacegroup in range(1, 231)}
SG_TO_WP_TO_SITE_SYMM = dict()
for spacegroup in range(1, 231):
    SG_TO_WP_TO_SITE_SYMM[spacegroup] = dict()
    for wp in SG_SYM[spacegroup].Wyckoff_positions:
        wp_site = str(wp.multiplicity)+wp.letter
        wp.get_site_symmetry()
        SG_TO_WP_TO_SITE_SYMM[spacegroup][wp_site] = wp
#       SG_TO_WP_TO_SITE_SYMM[spacegroup][wp_site][wp] = wp.get_site_symmetry_object().to_one_hot()



def decode_samples_xy(X,Y,scaler_Y=None, device='cpu'):
    """
    Decode samples from representation atomic and crystal features.
    
    Args:
    X (np.ndarray or torch.Tensor): samples from the atomic representation.
    Y (np.ndarray or torch.Tensor): samples from the crystal representation.
    scaler_Y (StandardScaler): Scaler used to transform the crystal features., None is default and no scaling is applied.
    device (str): Device to run the decoding on ('cpu' or 'cuda').
    Returns:
    dict: A dictionary containing decoded crystal features including lattice parameters, space group, and atomic features
    """
    # To numpy if input is torch.Tensor
    
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    elif isinstance(X, list):
        X = np.array(X, dtype=np.float32)
    if isinstance(Y, torch.Tensor):
        Y = Y.cpu().numpy()
    elif isinstance(Y, list):
        Y = np.array(Y, dtype=np.float32)
    

    lattice = Y[:, :6]  # Lattice parameters
    sg = Y[:, 6:]

    if scaler_Y is not None:
        lattice = scaler_Y.inverse_transform(lattice)

    element = X[:,:,:101]
    frac_coords = X[:,:,-30:-27]
    wyckoff_multiplier = X[:,:,101:-31]
    wyckoff_letter = X[:,:,-27:]
    disordered_site = X[:,:,-31]

    save_dict = {
        'abc': np.round(lattice[:, :3], 1),
        'angles': np.round(lattice[:, 3:6], 1),
        'spacegroup': np.argmax(sg, axis=1)+1, # Spacegroup is 1-indexed in pymatgen
        'disordered_site': disordered_site,
        'element': element,
        'wyckoff_letter': wyckoff_letter,
        'wyckoff_mult': wyckoff_multiplier,
        'frac_coords': frac_coords
    }
    return save_dict



def decode_samples(z_samples,vae_eval,scaler_Y, device='cpu'):
    """
    Decode samples from the latent space using a trained VAE model.

    Args:
    z_samples (np.ndarray or torch.Tensor): Samples from the latent space to decode.
    vae_eval (VAE): The trained VAE model for decoding.
    scaler_Y (StandardScaler): Scaler used to transform the crystal features.
    device (str): Device to run the decoding on ('cpu' or 'cuda').
    Returns:
    dict: A dictionary containing decoded crystal features including lattice parameters, space group, and atomic features.
    """

    if isinstance(z_samples, torch.Tensor):
        z_samples = z_samples.to(device)
    elif isinstance(z_samples, list):
        z_samples = torch.tensor(z_samples, dtype=torch.float32).to(device)
    elif isinstance(z_samples, np.ndarray):
        z_samples = torch.tensor(z_samples, dtype=torch.float32).to(device)

    decode = vae_eval.decode(z_samples)
    element,wyckoff_multiplier,frac_coords,wyckoff_letter, sg, lattice,disordered_site = decode
    lattice = scaler_Y.inverse_transform(lattice.detach().cpu().numpy())
    save_dict = {'abc':np.round(lattice[:, :3],1),
                 'angles':np.round(lattice[:, 3:6],1),
                 'spacegroup':np.argmax(sg.detach().cpu().numpy(),axis=1)+1,
                'disordered_site': F.sigmoid(torch.tensor(disordered_site)).cpu().detach().numpy(),
                'element':element.detach().cpu().numpy(),
                'wyckoff_letter':wyckoff_letter.detach().cpu().numpy(),
                'wyckoff_mult':wyckoff_multiplier.detach().cpu().numpy(),
                'frac_coords':frac_coords.detach().cpu().numpy()
                }
    return save_dict


def align_fractional_coordinates(fractional_coord,wp_site,spg,spg_group):
    """
    Align the fractional coordinates to the Wyckoff position.
    
    Args:
        fractional_coord (np.ndarray): The fractional coordinates to align.
        wp_site (str): The Wyckoff position site (e.g., '2a', '3b').
        spg (int): The space group number.
        spg_group (pyxtal.symmetry.Group): The space group object.
    
    Returns:
        np.ndarray: The aligned fractional coordinates.
        pyxtal.symmetry.WyckoffPosition: The Wyckoff position object.
        int: The orbit index of the Wyckoff position.
    """
    wp = SG_TO_WP_TO_SITE_SYMM[spg][wp_site]

    closes =[]
    for orbit_index in range(len(wp.ops)):
        close = search_cloest_wp(spg_group, wp, wp.ops[orbit_index], fractional_coord)
        closes.append((close, wp, orbit_index, np.linalg.norm(np.minimum((close - fractional_coord)%1., (fractional_coord - close)%1.)) ))

    # Get the closest fractional coordinates
    closest = sorted(closes, key=lambda x: x[-1])[0]
    return closest[0], closest[1], closest[2]  # Return the closest fractional coordinates, Wyckoff position, and orbit index 


def symmetrize_lattice(lattice, crystal_system):
    """
    Symmetrize the lattice parameters according to the specified crystal system.
    Args:
        lattice (pymatgen.core.Lattice): The input lattice to symmetrize.
        crystal_system (str): The crystal system to symmetrize to (e.g., 'cubic', 'tetragonal', 'hexagonal', 'trigonal', 'orthorhombic', 'monoclinic', 'rhombohedral', 'triclinic').
    returns:
        pymatgen.core.Lattice: The symmetrized lattice.
    
    """
    a, b, c = lattice.abc
    alpha, beta, gamma = lattice.angles

    crystal_system = crystal_system.lower()

    if crystal_system == "cubic":
        avg = np.mean([a, b, c])
        return Lattice.cubic(avg)

    elif crystal_system == "tetragonal":
        ab = np.mean([a, b])
        return Lattice.tetragonal(ab, c)

    elif crystal_system == "hexagonal":
        ab = np.mean([a, b])
        return Lattice.hexagonal(ab, c)
        
    elif crystal_system == "trigonal":
        abc = np.mean([a, b, c])
        ang = np.mean([alpha, beta, gamma])
        return Lattice.rhombohedral(abc, ang)

    elif crystal_system == "orthorhombic":
        return Lattice.orthorhombic(a, b, c)

    elif crystal_system == "monoclinic":
        return Lattice.monoclinic(a, b, c, beta)

    elif crystal_system == "rhombohedral":
        abc = np.mean([a, b, c])
        ang = np.mean([alpha, beta, gamma])
        return Lattice.rhombohedral(abc, ang)

    elif crystal_system == "triclinic":
        return lattice

def symmetrized_structure_to_dict(symm_struct):
    lattice = symm_struct.lattice
    spacegroup_init = symm_struct.get_space_group_info()[1]
    spacegroup_group = SG_SYM[spacegroup_init]

    species = []
    sites_by_species = defaultdict(list)
    occupancy = defaultdict(lambda: defaultdict(list))
    frac_coord = defaultdict(lambda: defaultdict(list))

    wyckoff_sites_list = []
    frac_coord_list = []

    num_ions = defaultdict(float)

    for equiv_sites, wyckoff in zip(symm_struct.equivalent_sites, symm_struct.wyckoff_symbols):
        site = equiv_sites[0]
        mult = int("".join(filter(str.isdigit, wyckoff)))

        for sp, occ in site.species.items():
            sp_str = str(sp)

            if sp_str not in species:
                species.append(sp_str)

            if wyckoff not in sites_by_species[sp_str]:
                sites_by_species[sp_str].append(wyckoff)

            occupancy[sp_str][wyckoff].append(float(occ))

            fc = np.array(site.frac_coords)
            frac_coord[sp_str][wyckoff].append(fc)

            num_ions[sp_str] += mult * float(occ)

        wyckoff_sites_list.append(wyckoff)
        frac_coord_list.append(np.array(site.frac_coords))

    return {
        "spacegroup": symm_struct.spacegroup.int_number,
        "spacegroup_group": spacegroup_group,
        "species": species,
        "sites": [sites_by_species[sp] for sp in species],
        "numIons": [round(num_ions[sp], 6) for sp in species],
        "lattice": px.lattice.Lattice(ltype=spacegroup_group.lattice_type,
                        volume=lattice.volume,
                        matrix=lattice.matrix
                        ),
        "occupancy": occupancy,
        "frac_coord": frac_coord,
        "wyckoff_sites_list": wyckoff_sites_list,
        "frac_coord_list": frac_coord_list,
        "structure_pymatgen": symm_struct
        }

def generate_wyckoffgene(data_pkl, max_iter = None,element_acc = 0.01,disorder_acc = 0.1,shift_frac_coord=True,verbose = False):
    """
    Process the data from a dictionary containing crystal structure information and return a list of symmetrized structures.
    Args:
        data_pkl (dict): Dictionary containing crystal structure data with keys 'abc', 'angles', 'spacegroup', 'element', 'wyckoff_letter', 'wyckoff_mult', 'frac_coords', and 'disordered_site'.
        max_iter (int, optional): Maximum number of structures to process. If None, all structures are processed.
        element_acc (float, optional): Minimum fraction for an element to be considered present.
        disorder_acc (float, optional): Threshold for determining if a site is disordered.
        shift_frac_coord (bool, optional): If True, shift fractional coordinates to align with Wyckoff positions.
        verbose (bool, optional): If True, print additional information during processing.
    Returns:
        list: A list of wyckoffgene dictionaries, each containing information about a crystal structure.
        int: Number of symmetry matching accuracy failures.
        int: Number of failed items due to invalid lattice parameters or other issues.
    """

    wyckoffgenes_list = [] 
    failed_count = 0  # Counter for failed items
    SMA_count = 0  # Counter for symmetry matching accuracy failures
    for i in tqdm(range(len(data_pkl['abc']))):
        # # Create the structure            
        spacegroup_int = data_pkl['spacegroup'][i]
        spacegroup_group = SG_SYM[spacegroup_int] if spacegroup_int in SG_SYM else Group(spacegroup_int)     
        
        # Define the lattice parameters
        lattice = Lattice.from_parameters(
            a=data_pkl['abc'][i][0],
            b=data_pkl['abc'][i][1],
            c=data_pkl['abc'][i][2],
            alpha=data_pkl['angles'][i][0],
            beta=data_pkl['angles'][i][1],
            gamma=data_pkl['angles'][i][2]
        )

        # Symmetrize the lattice parameters according to the crystal system of the space group
        lattice = symmetrize_lattice(lattice, spacegroup_group.lattice_type)

        # Check if the lattice is valid
        if any(np.array(lattice.abc) == 0):
            if verbose:
                print(f"Invalid lattice parameters for index {i}: {lattice.abc}")
            failed_count += 1
            continue
        # create lattic object
        # Identify if a Wyckoff site is empty
        index_max = np.argmax(data_pkl['wyckoff_letter'][i], axis=1)
        index = index_max != 0

        # Define if the site is disordered
        disordered_site = data_pkl['disordered_site'][i][index]
        disordered_site = disordered_site>disorder_acc

        # Loop trough all wyckoff sites and define the element
        index_array = np.arange(0,len(index))[index]
        element_comb = []
        for site, a_list in enumerate(data_pkl['element'][i][index]):

            if disordered_site[site]: # Disordered
                element_index = np.where(a_list > element_acc)[0] + 1
                disordered = True
            else: # Ordered
                element_index = np.argmax(a_list) + 1
                disordered = False                    
            
            if disordered:
                disordered_element = {chemical_symbols[elem]: float(data_pkl['element'][i][site][elem - 1]) for elem in element_index if chemical_symbols[elem] !='Md'} # Md is vacancies
                #disordered_element = {chemical_symbols[elem]: round(float(data_pkl['element'][i][site][elem - 1]),2) for elem in element_index if chemical_symbols[elem] !='Md'} # Md is vacancies
                if len(disordered_element) == 0:  # If no elements are present, skip this site
                    index[index_array[site]] = False  # Mark the site as not present
                else:
                    element_comb.append(disordered_element)
            else:
                if chemical_symbols[element_index] == 'Md':  # If the element is Md, it is a vacancy
                    index[index_array[site]] = False  # Mark the site as not present
                else:
                    element_comb.append({chemical_symbols[element_index]: 1.0})
        
        # Define the Fractional coordinates
        frac_coords = data_pkl['frac_coords'][i][index]
        
        # Define the Wyckoff sites letters and multipliers            
        w_letter = np.array([chr(ord('a') + l - 1) for l in np.argmax(data_pkl['wyckoff_letter'][i][index], axis=1) if l != 0])
        w_multiplier = np.array([m for m in np.argmax(data_pkl['wyckoff_mult'][i][index], axis=1) if m != 0])
        w_site = [str(w) + l for w, l in zip(w_multiplier, w_letter)]

        # Check if the length of Wyckoff letters and multipliers match. A mismatch can happen if either the letter or multiplier is zero.
        if len(w_letter) != len(w_multiplier):
            if verbose:
                print(index)
                print(w_letter, w_multiplier,w_site)
                print(f"Mismatch in length of Wyckoff letters and multipliers for index {i}.")
            failed_count += 1
            continue
        
        # Check if the symmetry matching is correct
        symm_acc = Symmetry_matching_accuracy(w_letter, w_multiplier, spacegroup_group)
        if not symm_acc:
            if verbose:
                print(f"Symmetry accuracy failed for index {i} with spacegroup {spacegroup_int} and Wyckoff sites {w_site}")
            SMA_count += 1
            continue
       
        # Shift fractional coordinates if needed 
        if shift_frac_coord:
            coord_list = []
            for wp_site, coord in zip(w_site, frac_coords):

                # Extra check for symmetry accuracy
                if wp_site not in SG_TO_WP_TO_SITE_SYMM[spacegroup_int].keys():
                    SMA_count += 1
                    symm_acc = False
                    break 

                # Align the fractional coordinates to the Wyckoff position
                coord, _, _ = align_fractional_coordinates(coord, wp_site, spacegroup_int, spacegroup_group)
                coord_list.append(coord)
            
            frac_coords = coord_list
            
            if not symm_acc:
                if verbose:
                    print(f"Wyckoff site {wp_site} not found in spacegroup {spacegroup_int}.")
                continue 

            
        
        # Get the wyckoffgene 
        element_wyckoff = defaultdict(list)
        element_counts = defaultdict(int)
        elements_occ = defaultdict(lambda: defaultdict(list))
        elements_frac_coord = defaultdict(lambda: defaultdict(list))

        for el_dict, wyck, fr in zip(element_comb, w_site, frac_coords):
            for el, occ in el_dict.items():
                element_wyckoff[el].append(wyck)
                element_counts[el] += int(round(int(''.join(filter(str.isdigit, wyck)))))  # assume multiplicity from Wyckoff symbol
                elements_occ[el][wyck].append(occ)  # accumulate occupancy for each element and wyckoff site
                elements_frac_coord[el][wyck].append(fr)  # accumulate fractional coordinates for each elemen        

        # Step 2: Build wyckoffgene
        wyckoffgene = {
            'spacegroup': spacegroup_int,
            'species': list(element_wyckoff.keys()),
            'sites': list(element_wyckoff.values()),
            'numIons': list(element_counts.values()),
            'lattice':px.lattice.Lattice(ltype=spacegroup_group.lattice_type,
                        volume=lattice.volume,
                        matrix=lattice.matrix
                        ),
            'occupancy': elements_occ,  # Assuming full occupancy for simplicity    
            'frac_coord': elements_frac_coord,
            'wyckoff_sites_list':w_site,
            'frac_coord_list': frac_coords,
            'structure_pymatgen': Structure(lattice, element_comb, frac_coords),
            'spacegroup_group':spacegroup_group,
        }

        wyckoffgenes_list.append(wyckoffgene)
        if max_iter is not None and i >= max_iter:
            break
    return wyckoffgenes_list, SMA_count, failed_count

def split_wyckoff(site):
    """
    Split the Wyckoff site into multiplicity and letter.
    
    Args:
        site (str): The Wyckoff site string (e.g., '2a', '3b').
    
    Returns:
        tuple: A tuple containing the multiplicity (int) and the letter (str).
    """
    for i, c in enumerate(site):
        if c.isalpha():
            return int(site[:i]), site[i:]
        

def get_cif_lines(wyckoffgene_dict):
    """
    Generate CIF lines from a wyckoffgene dictionary.

    Args:
        wyckoffgene_dict (dict): Dictionary containing crystal structure information with keys 'spacegroup_group', 'lattice', 'sites', 'species', 'frac_coord', and 'occupancy'.
    
    Returns:
        str: A string containing the CIF lines.
    """

    # Initiate the cif lines
    lines = ""
    # Symmetry information
    spg_group = wyckoffgene_dict['spacegroup_group']
    l_type =spg_group.lattice_type
    number = spg_group.number
    G1 = spg_group[0]
    symbol =spg_group.symbol #if G1.is_standard_setting()

    lines += "data_\n"

    lines += f"\n_symmetry_space_group_name_H-M '{symbol:s}'\n"
    lines += f"_symmetry_Int_Tables_number      {number:>15d}\n"
    lines += f"_symmetry_cell_setting           {l_type:>15s}\n"

    a, b, c, alpha, beta, gamma = wyckoffgene_dict['lattice'].get_para(degree=True)
    lines += f"_cell_length_a        {a:12.1f}\n"
    lines += f"_cell_length_b        {b:12.1f}\n"
    lines += f"_cell_length_c        {c:12.1f}\n"
    lines += f"_cell_angle_alpha     {alpha:12.1f}\n"
    lines += f"_cell_angle_beta      {beta:12.1f}\n"
    lines += f"_cell_angle_gamma     {gamma:12.1f}\n"
    lines += f"_cell_volume          {wyckoffgene_dict['lattice'].volume:12.3f}\n"
    lines += "\nloop_\n"
    lines += " _symmetry_equiv_pos_site_id\n"
    lines += " _symmetry_equiv_pos_as_xyz\n"
    for i, op in enumerate(G1):
        lines += f"{i + 1:d} '{op.as_xyz_str():s}'\n"

    lines += "\nloop_\n"
    lines += " _atom_site_label\n"
    lines += " _atom_site_type_symbol\n"
    lines += " _atom_site_symmetry_multiplicity\n"
    lines += " _atom_site_Wyckoff_symbol\n" # ICSD style
    lines += " _atom_site_fract_x\n"
    lines += " _atom_site_fract_y\n"
    lines += " _atom_site_fract_z\n"
    lines += " _atom_site_occupancy\n"
    #print(wyckoffgene_dict['sites'])
    count= {}
    for i in range(len(wyckoffgene_dict['sites'])):
        wp_list = wyckoffgene_dict['sites'][i]
        for wp_site in wp_list:
            # Split the Wyckoff site into multiplicity and letter
            mul, letter = split_wyckoff(wp_site)
            
            specie = wyckoffgene_dict["species"][i]
            coord = wyckoffgene_dict['frac_coord'][specie][wp_site]
            occ = wyckoffgene_dict['occupancy'][specie][wp_site]

            if len(coord) >1: # if there are 2 frac coordinates at the same site for the same element. Exp. S is at 6c, twich
                if specie not in count.keys():
                    count[specie] = {wp_site: 0}
                else:
                    if wp_site not in count[specie].keys():
                        count[specie][wp_site] = 0

                coord_i = coord[count[specie][wp_site]]
                occ_i = occ[count[specie][wp_site]]
                count[specie][wp_site] += 1
            else:
                coord_i = coord[0]
                occ_i = occ[0]


            lines += f"{specie:6s} {specie:6s} {mul:3d} {letter:s}"
            lines += "{:12.3f}{:12.3f}{:12.3f}".format(*coord_i)
            lines += " {:12.3f} \n".format(occ_i)

            
    lines += "#END\n\n"
    return lines


def _load_reference_labels(reference, label_column='SWORD_label'):
    """
    Get the SWORD labels of one reference as a set.
    reference can be a path (.pkl, .csv, .parquet), a DataFrame with a label_column column,
    or a set / list / Series of SWORD labels.
    """
    if isinstance(reference, (str, os.PathLike)):
        path = str(reference)
        if path.endswith(('.csv', '.csv.gz')):
            reference = pd.read_csv(path, usecols=[label_column])
        elif path.endswith('.parquet'):
            reference = pd.read_parquet(path, columns=[label_column])
        else:
            reference = pd.read_pickle(path)
    if isinstance(reference, pd.DataFrame):
        reference = reference[label_column]
    return set(pd.Series(list(reference)).dropna())


def _split_references(reference):
    """
    Return a dictionary {name: reference} from the reference input of unique_novel_filter.
    """
    if isinstance(reference, dict):
        return dict(reference)
    if isinstance(reference, (list, tuple)):
        # A list of plain label strings is one reference, anything else is a list of references
        is_label_list = all(isinstance(r, str) and not os.path.exists(r) for r in reference)
        if not is_label_list:
            names = [os.path.basename(str(r)).split('.')[0] if isinstance(r, (str, os.PathLike)) else f'ref{i}'
                     for i, r in enumerate(reference)]
            if len(set(names)) < len(names):
                names = [f'{name}_{i}' for i, name in enumerate(names)]
            return dict(zip(names, reference))
    return {'reference': reference}


def unique_novel_filter(all_cifs, cifs_wyckoffgene, reference, unique=True, novel=True,
                        require_spacegroup_match=False, sword_kwargs=None, label_column='SWORD_label',
                        verbose=True):
    """
    Keep only the unique and/or novel structures from the output of generate_cif_files.

    Every structure is labelled with its SWORD label (symmetry + Wyckoff sequence of ordered
    and disordered crystals).
    - Unique: the first structure with a given SWORD label is kept, later duplicates are removed.
    - Novel: the SWORD label is not found in any of the reference datasets (e.g. ICSD, LeMat-Bulk or MP).
    Structures that cannot be labelled by SWORD are removed.

    Parameters:
    all_cifs (list): List of CIF strings, the first output of generate_cif_files.
    cifs_wyckoffgene (list): List of WyckoffGene dictionaries, the second output of generate_cif_files.
    reference: The SWORD labels of the known structures to compare with. Can be
        - a single reference: a path (.pkl, .csv or .parquet), a pd.DataFrame with a label_column column,
          or a set / list / pd.Series of SWORD labels.
        - a list of references, e.g. [icsd_path, lemat_path, mp_path], which are named by their file name.
        - a dictionary of references, e.g. {'ICSD': icsd_path, 'LeMat': lemat_df}, where the keys are the names.
        With several references, a structure is novel if it is in none of them. The novelty against each
        reference is also given in the returned DataFrame.
    unique (bool): If True, remove structures with a SWORD label that already occurred.
    novel (bool): If True, remove structures with a SWORD label that is in any reference.
    require_spacegroup_match (bool): If True, also remove structures where the space group in the SWORD
        label differs from the space group of the generated structure.
    sword_kwargs (dict): Keyword arguments for sword.get_sword_label, which overrides the defaults
        (symprec=1e-2, parser_occ_tolerance=2).
    label_column (str): Name of the SWORD label column in reference DataFrames and files.
    verbose (bool): If True, print a summary.

    Returns:
    unique_novel_cifs (list): CIF strings of the structures that were kept.
    unique_novel_wyckoffgene (list): WyckoffGene dictionaries of the structures that were kept.
    df (pd.DataFrame): One row per input structure with the columns spacegroup, SWORD_label, is_disordered,
        is_unique, is_novel (novel against all references), is_novel_<name> (one per reference) and keep.
    """
    if len(all_cifs) != len(cifs_wyckoffgene):
        raise ValueError("all_cifs and cifs_wyckoffgene must have the same length")

    # Reference labels as one set for each reference
    reference_labels = {name: _load_reference_labels(ref, label_column)
                        for name, ref in _split_references(reference).items()}

    kwargs = dict(symprec=1e-2, parser_occ_tolerance=2)
    if sword_kwargs is not None:
        kwargs.update(sword_kwargs)

    # SWORD label for every structure
    labels = []
    for cif_lines in tqdm(all_cifs, desc='SWORD labels'):
        try:
            labels.append(get_sword_label(cif_lines, **kwargs))
        except Exception:
            labels.append(None)

    df = pd.DataFrame({
        'spacegroup': [gene['spacegroup'] for gene in cifs_wyckoffgene],
        'SWORD_label': labels,
    })
    df['is_disordered'] = df['SWORD_label'].str.contains(r'\+', regex=True, na=False)
    df['is_unique'] = df['SWORD_label'].notna() & ~df['SWORD_label'].duplicated(keep='first')
    for name, labels_ref in reference_labels.items():
        df[f'is_novel_{name}'] = df['SWORD_label'].notna() & ~df['SWORD_label'].isin(labels_ref)
    df['is_novel'] = df['SWORD_label'].notna()
    for name in reference_labels:
        df['is_novel'] &= df[f'is_novel_{name}']

    keep = df['SWORD_label'].notna()
    if require_spacegroup_match:
        sword_sg = df['SWORD_label'].str.extract(r'_(\d+)(?=_(?:[A-Z{]))')[0].astype('Int64')
        keep &= (sword_sg == df['spacegroup'].astype('Int64')).fillna(False)
    # Uniqueness is decided among the structures that pass the previous checks
    if unique:
        keep &= ~df['SWORD_label'].where(keep).duplicated(keep='first')
    if novel:
        keep &= df['is_novel']
    df['keep'] = keep

    index = np.flatnonzero(df['keep'].to_numpy())
    unique_novel_cifs = [all_cifs[i] for i in index]
    unique_novel_wyckoffgene = [cifs_wyckoffgene[i] for i in index]

    if verbose:
        n = len(all_cifs)
        n_labelled = int(df['SWORD_label'].notna().sum())
        print(f"Structures: {n}, SWORD labelled: {n_labelled} ({100*n_labelled/max(n,1):.2f}%)")
        print(f"Unique: {int(df['is_unique'].sum())} ({100*df['is_unique'].sum()/max(n_labelled,1):.2f}% of labelled)")
        for name in reference_labels:
            n_novel = int(df[f'is_novel_{name}'].sum())
            print(f"Novel against {name}: {n_novel} ({100*n_novel/max(n_labelled,1):.2f}% of labelled)")
        if len(reference_labels) > 1:
            print(f"Novel against all references: {int(df['is_novel'].sum())} "
                  f"({100*df['is_novel'].sum()/max(n_labelled,1):.2f}% of labelled)")
        print(f"Kept after filter (unique={unique}, novel={novel}): {len(index)} out of {n}, "
              f"of which {int(df.loc[df['keep'], 'is_disordered'].sum())} disordered")

    return unique_novel_cifs, unique_novel_wyckoffgene, df


def generation_table(latent_space, n_samples, sma_int, failed_int, cif_stats, df_un=None):
    """
    One row of the evaluation table of generated structures (generation accuracy, SMA, space group,
    validity, charge neutrality and U.N.), all in percent.

    Parameters:
    latent_space (str): Name of the row, e.g. 'KDE'.
    n_samples (int): Number of decoded samples that went into generate_wyckoffgene (max_iter if it was set).
    sma_int (int): Second output of generate_wyckoffgene.
    failed_int (int): Third output of generate_wyckoffgene.
    cif_stats (dict): Third output of generate_cif_files(..., return_stats=True).
    df_un (pd.DataFrame): Third output of unique_novel_filter. If None, U.N. is NaN.

    Generation accuracy and SMA are the fractions of the n_samples samples. Space group, validity and charge
    neutrality are the fractions of the structures that were successfully generated (as printed by
    generate_cif_files). U.N. is the fraction of the SWORD labelled structures that are unique and novel.

    Returns:
    pd.DataFrame with one row, which can be combined for several latent spaces with pd.concat.
    """
    n_cif = cif_stats['n_processed']
    row = {
        'Generation accuracy': 100 - failed_int / n_samples * 100,
        'SMA': 100 - sma_int / n_samples * 100,
        'Space group': 100 - cif_stats['failed_symmetry'] / n_cif * 100,
        'Validity': 100 - cif_stats['failed_validity'] / n_cif * 100,
        'Charge neutrality': 100 - cif_stats['failed_charge'] / n_cif * 100,
        'U.N.': np.nan,
    }
    if df_un is not None:
        n_labelled = int(df_un['SWORD_label'].notna().sum())
        n_un = int((df_un['is_unique'] & df_un['is_novel']).sum())
        row['U.N.'] = n_un / max(n_labelled, 1) * 100
    return pd.DataFrame(row, index=pd.Index([latent_space], name='Latent space'))


def print_generation_table(table, latex=False, logger=None):
    """
    Print the table from generation_table (concatenated rows) with percent signs.
    latex (bool): If True, print the rows in the LaTeX format of the paper table.
    logger (Logger): If given, the table is also written to the log.
    """
    formatted = table.apply(lambda col: col.map(lambda v: '-' if pd.isna(v) else f'{v:.2f}%'))
    if latex:
        lines = [' & '.join(['Latent space'] + list(table.columns)) + r' \\']
        for name, row in formatted.iterrows():
            lines.append(' & '.join([str(name)] + [v.replace('%', r'\%') for v in row]) + r' \\')
        text = '\n'.join(lines)
    else:
        text = formatted.to_string()
    print(text)
    if logger is not None:
        logger.info('Evaluation table:\n' + text)
    return text


def generate_cif_files(all_wyckoffgenes_list,maxiter=None, validity_check=True,charge_neutral=True,
                       two_oxidation_state=False,validity_primitive=False,symmetry_analyzer=False, verbose=False,logger=None,
                       return_stats=False,oxidation_time_limit=None):
    """
    Generate CIF files from a list of WyckoffGene dictionaries.
    Parameters:
    all_wyckoffgenes_list (list): List of WyckoffGene dictionaries.
    maxiter (int): Maximum number of structures to process. If None, process all.
    validity_check (bool): If True, check the validity of the structures.
    charge_neutral (bool): If True, check the oxidation state validity.
    two_oxidation_state (bool): If True, allow two oxidation states.
    oxidation_time_limit (float or None): max seconds per structure for the charge-neutrality search; structures exceeding it count as not charge neutral. None = no limit.
    validity_primitive (bool): If True, use the primitive structure for validity checks.
    symmetry_analyzer (bool): If True, use pymatgen's symmetry analyzer to refine the structure and check space group. Also updates the cif lines to the symmetrized structure.
    verbose (bool): If True, print additional information.
    logger (Logger): Logger object for logging information.
    return_stats (bool): If True, also return a dictionary with the number of structures that failed each check
        (used by generation_table).
    Returns:
    all_cif_lines (list): List of CIF lines for valid structures.
    cif_lines_wyckoffgene (list): List of CIF lines with corresponding WyckoffGene dictionaries.
    stats (dict): Only if return_stats is True. The number of processed structures and failed checks.
    """

    all_cif_lines = []
    cif_lines_wyckoffgene = []
    failed_count = 0
    sym_count = 0
    validity_count = 0
    oxidation_state_count = 0
    validity_count_list = []

    struc_valid = True # If they are not chossen as input, they are valid by default
    oxidation_valid = True # If they are not chossen as input, they are valid by default
    if maxiter is not None:
        if logger is not None:
            logger.info(f"Processing {maxiter} structures out of {len(all_wyckoffgenes_list)}")
        else:
            print(f"Processing {maxiter} structures out of {len(all_wyckoffgenes_list)}")

    for i in tqdm(range(len(all_wyckoffgenes_list))):
        if maxiter is not None:
            if i >= maxiter:
                break
        wyckoffgene = all_wyckoffgenes_list[i]

        cif_lines = get_cif_lines(wyckoffgene)
        

        try:
            # primitve cell
            if validity_primitive:
                structure = wyckoffgene['structure_pymatgen']
            # Unit cell
            else:
                # Found that pymatgen had some unknown issues readin some cif files, while ase had no errors. Since the efficiency only increased by 10% we will do it with ase
                #structure = Structure.from_str(cif_lines,fmt='cif')
                #cif_file = StringIO(cif_lines)
                #atoms = read(cif_file, format="cif")
                #structure = AseAtomsAdaptor.get_structure(atoms)
                #parser = CifParser.from_str(cif_lines, frac_tolerance=1e-2)
                parser = CifParser.from_str(cif_lines, frac_tolerance=5e-2,occupancy_tolerance=2,site_tolerance=5e-2)
                structure = parser.parse_structures(primitive=False)[0]
                structure = Structure.from_sites(structure, properties=structure.properties)
        except:
            failed_count += 1
            continue

        if symmetry_analyzer:
            try:
                sga = SpacegroupAnalyzer(structure,symprec=0.01)
                refined_struc = sga.get_refined_structure()
                sga = SpacegroupAnalyzer(refined_struc,symprec=0.01)
                structure = sga.get_symmetrized_structure()
            except:
                sym_count +=1
                continue
            # test if the space group is correct after symmetrization
            if sga.get_space_group_number() != wyckoffgene['spacegroup']:
                sym_count +=1
                if verbose:
                    if logger is not None:
                        logger.info(f"Symmetry matching failed for structure {i} after symmetrization. Expected space group {wyckoffgene['spacegroup']}, but got {sga.get_space_group_number()}.")
                    else:
                        print(f"Symmetry matching failed for structure {i} after symmetrization. Expected space group {wyckoffgene['spacegroup']}, but got {sga.get_space_group_number()}.")
                continue
        
        if validity_check:
            struc_valid =structure_validity(structure)
            if not struc_valid:
                validity_count += 1
        
        if charge_neutral:   
            oxidation_valid = oxidation_state_validity(wyckoffgene['structure_pymatgen'],two_oxidation_state=two_oxidation_state,verbose=verbose,time_limit=oxidation_time_limit) # pymatgen gets the composition correctly
            if not oxidation_valid:
                oxidation_state_count += 1
    
        # if one of them is not valid, skip the structures
        if not struc_valid:
            continue 
        if not oxidation_valid:
            continue

        # The symmetrized structure will update the cif lines:
        if symmetry_analyzer:
            new_wyckoffgene = symmetrized_structure_to_dict(structure)
            new_cif_lines = get_cif_lines(new_wyckoffgene)
            
            # Add the structure to the list
            all_cif_lines.append(new_cif_lines)
            cif_lines_wyckoffgene.append(new_wyckoffgene)
        else:            
            # Add the structure to the list
            all_cif_lines.append(cif_lines)
            cif_lines_wyckoffgene.append(wyckoffgene)

    if maxiter is not None:
        print(f'Failed to parse {failed_count} structures out of {maxiter} Procentage: {100-failed_count/maxiter*100:.2f}%')
        if logger is not None:
            logger.info(f'Failed to parse {failed_count} structures out of {maxiter} Procentage: {100-failed_count/maxiter*100:.2f}%')
        if symmetry_analyzer:
            print(f'Pymatgen Symmetry failed for {sym_count+failed_count} structures out of {maxiter} Procentage: {100-(sym_count+failed_count)/maxiter*100:.2f}%')
            if logger is not None:
                logger.info(f'Pymatgen Symmetry failed for {sym_count+failed_count} structures out of {maxiter} Procentage: {100-(sym_count+failed_count)/maxiter*100:.2f}%')
        if validity_check:
            print(f'Validity check failed for {validity_count+failed_count} structures out of {maxiter} Procentage: {100-(validity_count+failed_count)/maxiter*100:.2f}%')
            if logger is not None:
                logger.info(f'Validity check failed for {validity_count+failed_count} structures out of {maxiter} Procentage: {100-(validity_count+failed_count)/maxiter*100:.2f}%')
        if charge_neutral:
            print(f'Oxidation state check failed for {oxidation_state_count+failed_count} structures out of {maxiter} Procentage: {100-(oxidation_state_count+failed_count)/maxiter*100:.2f}%')
            if logger is not None:
                logger.info(f'Oxidation state check failed for {oxidation_state_count+failed_count} structures out of {maxiter} Procentage: {100-(oxidation_state_count+failed_count)/maxiter*100:.2f}%')
        print(f'Total valid structures: {len(all_cif_lines)} out of {maxiter} Procentage: {100-len(all_cif_lines)/maxiter*100:.2f}%')
        if logger is not None:
            logger.info(f'Total valid structures: {len(all_cif_lines)} out of {maxiter} Procentage: {100-len(all_cif_lines)/maxiter*100:.2f}%')
    else:
        print(f"Failed to parse {failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-failed_count/len(all_wyckoffgenes_list)*100:.2f}%")
        if logger is not None:
            logger.info(f"Failed to parse {failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-failed_count/len(all_wyckoffgenes_list)*100:.2f}%")
        
        
        if symmetry_analyzer:
            print(f"Pymatgen Symmetry failed for {sym_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(sym_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
            if logger is not None:
                logger.info(f"Pymatgen Symmetry failed for {sym_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(sym_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
        if validity_check:
            print(f"Validity check failed for {validity_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(validity_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
            if logger is not None:
                logger.info(f"Validity check failed for {validity_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(validity_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
        if charge_neutral:
            print(f"Oxidation state check failed for {oxidation_state_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(oxidation_state_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
            if logger is not None:
                logger.info(f"Oxidation state check failed for {oxidation_state_count+failed_count} structures out of {len(all_wyckoffgenes_list)} Procentage: {100-(oxidation_state_count+failed_count)/len(all_wyckoffgenes_list)*100:.2f}%")
        print(f"Total valid structures: {len(all_cif_lines)} out of {len(all_wyckoffgenes_list)} Procentage: {100-len(all_cif_lines)/len(all_wyckoffgenes_list)*100:.2f}%")
        if logger is not None:
            logger.info(f"Total valid structures: {len(all_cif_lines)} out of {len(all_wyckoffgenes_list)} Procentage: {100-len(all_cif_lines)/len(all_wyckoffgenes_list)*100:.2f}%")
    if return_stats:
        n_processed = len(all_wyckoffgenes_list) if maxiter is None else min(maxiter, len(all_wyckoffgenes_list))
        stats = {'n_processed': n_processed,
                 'failed_parse': failed_count,
                 'failed_symmetry': sym_count + failed_count,
                 'failed_validity': validity_count + failed_count,
                 'failed_charge': oxidation_state_count + failed_count,
                 'n_valid': len(all_cif_lines)}
        return all_cif_lines, cif_lines_wyckoffgene, stats
    return all_cif_lines, cif_lines_wyckoffgene

