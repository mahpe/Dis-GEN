from pymatgen.core import Structure
import json
import numpy as np
import pandas as pd
import  pickle
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from dis_gen.structure_rep import Crystal_representation
import re, os, argparse

def get_arguments(arg_list=None):
    parser = argparse.ArgumentParser(
        description="Create the Wyckoff-site representation (atomic + crystal features) of a set of crystal structures.")
    parser.add_argument("file", type=str,
                        help="Structure file: a .csv or .pkl (pandas DataFrame) with a 'cif' column and an ID column "
                             "(optionally an 'is_disorder' column), or a .pkl list of pymatgen structure dictionaries "
                             "(with --load_from_pickle).")
    parser.add_argument("--name", type=str, default=None,
                        help="Name of the dataset, used in the output file names. Default: the file name without extension.")
    parser.add_argument("--query_ID_name", type=str, default="CollectionCode",
                        help="Name of the column with the unique identifier of each structure (e.g. CollectionCode, material_id). "
                             "Default is 'CollectionCode'.")
    parser.add_argument("--load_spacegroup_from_cif", action="store_true",
                        help="Compare the space group in the cif (_space_group_IT_number) with the symmetrized structure and skip mismatches.")
    parser.add_argument("--no_save_to_pickle", action="store_true",
                        help="Do not save the pymatgen structures and ids to disk (saving is not recommended for very large datasets).")
    parser.add_argument("--load_from_pickle", action="store_true",
                        help="Load a list of pymatgen structure dictionaries from a .pkl file instead of parsing cif strings.")
    parser.add_argument("--only_disordered", action="store_true",
                        help="Only use structures with is_disorder=True in the input file (default: include ordered structures).")
    return parser.parse_args(arg_list)

def main():
    args = get_arguments()

    file = args.file
    name = args.name if args.name else os.path.splitext(os.path.basename(file))[0]  # Name of the dataset
    query_ID_name = args.query_ID_name # Name of the column in the provided file that contains the unique identifier for each structure (e.g., collection code, material id, etc.)
    load_spacegroup_from_cif = args.load_spacegroup_from_cif # compare spacegroup from cif with symmetrized structure
    save_to_pickle = not args.no_save_to_pickle # Whether to save the pymatgen structures to a pickle file (not recommended for large datasets due to file size)
    load_from_pickle = args.load_from_pickle # Whether to load the pymatgen structures from a pickle file (if False, will parse the cif strings in the provided csv or pkl file)
    include_ordered_structures = not args.only_disordered # Whether to include ordered structures in the dataset (if False, will only include structures with is_disorder=True)

    if file.endswith('.pkl') and load_from_pickle:
        # Load the pymatgen structures from the pickle file
        with open(file, 'rb') as f:
            pymatgen_list = pickle.load(f)

    # Generate the list of collection codes and disorder labels if no json file is provided
    else:
        # Load the dataframe from the provided file (pickle or csv)
        if file.endswith('.pkl'):
            df = pd.read_pickle(file)
        elif file.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            raise ValueError('Unsupported file format. Please provide a .pkl or .csv file.')

        # Remove structures containing elements in the drop list        
        drop_list = ['Tc','Fm','Md','No','Lr','Rf','Db','Sg','Bh','Hs','Mt','Ds','Rg','Cn','Nh','Fl','Mc','Lv','Ts','Og','M2','M3']

        # Define cif, collection code, and disorder labels (if available)
        cifs = df['cif'].values
        query_ID = df[query_ID_name].values
        if 'is_disorder' in df.columns:
            is_disorder = df['is_disorder'].values
        else:
            is_disorder = [True]*len(df) # Assume all structures are disordered if the label is not available. Filtering later will remove non-disordered structures based on the criteria defined in the Crystal_representation class.
        
        if include_ordered_structures:
            is_disorder = [True]*len(df)
        
        if load_spacegroup_from_cif:
            count_spg = 0
        count_error = 0
        count_rare_element = 0

        pymatgen_list = []
        colcode_list = []
        for i in range(len(cifs)):
            cif_str = cifs[i]

            if not is_disorder[i]:
                continue
            
            # Try to parse the cif string and create a pymatgen structure
            try:
                pymatgen_struc = Structure.from_str(cif_str, fmt='cif')
                sga = SpacegroupAnalyzer(pymatgen_struc, symprec=0.1)
                strc_conv = sga.get_refined_structure()
                sga = SpacegroupAnalyzer(strc_conv, symprec=0.01)
            except:
                print(f'Error parsing CIF for collection code {query_ID[i]}. Skipping this structure.')
                count_error += 1
                continue
            
            if load_spacegroup_from_cif:
                space_group_it_number = int(re.search(r"_space_group_IT_number\s+(\d+)", cif_str).group(1))
                if space_group_it_number != sga.get_space_group_number():
                    print(f'Warning: Space group number from CIF ({space_group_it_number}) does not match the one determined by pymatgen ({sga.get_space_group_number()}) for collection code {query_ID[i]}. Using the space group number from CIF.')
                    count_spg += 1
                    continue

            # chekc if Zn, V and O is not present in the structure, if not skip
            #if 'Zn' in pymatgen_struc.symbol_set and 'V' in pymatgen_struc.symbol_set and 'O' in pymatgen_struc.symbol_set:
            #    print(f'Structure with collection code {query_ID[i]} does contain Zn, V and O.')# Skipping this structure.')
                #continue
            #else:
                #print(f'Structure with collection code {query_ID[i]} does not contain Zn, V and O. Skipping this structure.')
            #    continue
            
            
            # Check if the structure contains any elements in the drop list
            drop = False
            for elem in drop_list:
                if elem in pymatgen_struc.formula:
                    print(f'Structure with collection code {query_ID[i]} contains element {elem} in the drop list. Skipping this structure.')
                    drop = True
                    count_rare_element += 1
                    break
            if drop:
                continue

            pymatgen_list.append(pymatgen_struc.as_dict())
            colcode_list.append(query_ID[i])

        print(f'Total structures loaded: {len(pymatgen_list)}')
        if load_spacegroup_from_cif:
            print(f'Total space group mismatches: {count_spg}')
        print(f'Total errors: {count_error}')
        print(f'Total structures containing elements in the drop list: {count_rare_element}')

        if save_to_pickle:
            # Save the pymatgen structures to a pickle file
            with open(f"pymatgen_structures_{name}.pkl", "wb") as f:
                pickle.dump(pymatgen_list, f)
            np.save(f'collection_codes_{name}.npy',colcode_list)

    # Convert the list of pymatgen structures from dictionaries back to pymatgen Structure objects
    pymatgen_list_new = []
    for i in range(len(pymatgen_list)):
        s = Structure.from_dict(pymatgen_list[i])
        pymatgen_list_new.append(s)
    pymatgen_list = pymatgen_list_new

    # Create the crystal representation
    crystal_rep = Crystal_representation(pymatgen_list,verbose=True,
                                        max_wyckoff_sites=9,
                                        max_wyckoff_multiplier=50,
                                        max_element_disorder=6,
                                        max_site_disorder=6, 
                                        remove_P1_spacegroup=True
                                        )
    
    # Save the crystal features, atomic features, and spacegroup to numpy files
    np.save(f'crystal_features_{name}.npy',crystal_rep.total_crystal_features)
    np.save(f'atomic_features_{name}.npy',crystal_rep.total_atomistic_features)
    np.save(f'spacegroup_{name}.npy',crystal_rep.spacegroup_list)

    #Save wyckoff dictionary
    with open(f'wyckoff_dict_{name}.pkl', 'wb') as f:
        pickle.dump(crystal_rep.total_wyckoff_dict, f)

    # Save the symmetrized structures
    with open(f'New_sym_structures_{name}.pkl', 'wb') as f:
        pickle.dump(crystal_rep.total_sym_structures, f)
    
    # Print the total crystal features
    print_value = crystal_rep.total_atomistic_features
    print('---------------------------------------------')
    print('Total crystal features:',crystal_rep.total_crystal_features.shape)
    print('Total number of structures:',print_value.shape[0])
    print('Total atomic representation:',print_value.shape)
    print('One hot:',print_value[:,:,:101].shape, 'Max:',np.max(np.sum(print_value[:,:,:101],axis=2)))
    print('Frac. coordiante:',print_value[:,:,-30:-27].shape, 'Max:',np.max(print_value[:,:,-30:-27]))
    print('Wyckoff multiplier:',print_value[:,:,101:-31].shape, 'Max:',np.max(print_value[:,:,101:-31]))
    print('Wyckoff Letter:',print_value[:,:,-27:].shape, 'Max:',np.max(print_value[:,:,-27:]))
    print('Disordered:',print_value[:,:,-31].shape, 'Max:',np.max(print_value[:,:,-31]))

    total_element_disorder = crystal_rep.total_element_disorder
    total_site_disorder = crystal_rep.total_site_disorder
    print('---------------------------------------------')
    print('Total Element Disorder:',total_element_disorder)
    print('Total Site Disorder:',total_site_disorder)
    print('Total Structures:',len(crystal_rep.total_wyckoff_dict))
    print('Total Lattice Features:',crystal_rep.total_crystal_features.shape)
    print('Total Atomistic Features:',crystal_rep.total_atomistic_features.shape)
    print('---------------------------------------------')
    print('P1 spacegroup removed:',crystal_rep.P1_spacegroup_total_remove)
    print('Max wyckoff sites removed:',crystal_rep.max_wyckoff_sites_total_remove)
    print('Max wyckoff multiplierremoved:',crystal_rep.max_wyckoff_multiplier_total_remove)
    print('Max site disorder removed:',crystal_rep.max_site_disorder_total_remove)
    print('Max element disorder removed:',crystal_rep.max_element_disorder_remove)
    print('Charge disorder removed:',crystal_rep.charge_disorder_total_remove)
    print('---------------------------------------------')

if __name__ == "__main__":
    main()