"""
Modified PepMNet aminoacids_features.py for cyclic peptides dataset
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors
from sklearn.preprocessing import OneHotEncoder


def get_aminoacid_features(aminoacid_dict):
    """
    Pre-compute features for all unique amino acids in the dataset
    
    Args:
        aminoacid_dict: Dictionary mapping peptide_id to aminoacid information
                     Each entry has 'aa_names', 'aa_SMILES', 'num_aa'
    
    Returns:
        aminoacid_features_dict: Dictionary mapping aminoacid keys to feature vectors
    """
    
    # Collect all unique aminoacids
    unique_aminoacids = {}  # {(name, smiles): count}
    
    print("Collecting unique aminoacids...")
    for peptide_id, info in aminoacid_dict.items():
        names = info['aminoacid_names']
        smiles_list = info['aminoacid_smiles']
        
        for name, smiles in zip(names, smiles_list):
            key = (name, smiles)
            if key not in unique_aminoacids:
                unique_aminoacids[key] = 0
            unique_aminoacids[key] += 1
    
    print(f"Found {len(unique_aminoacids)} unique amino acids")
    
    # Compute features for each unique aminoacid
    wt_aminoacid = []
    logp_aminoacid = []
    atoms_aminoacid = []
    hbd_aminoacid = []  # H-bond donors
    hba_aminoacid = []  # H-bond acceptors
    tpsa_aminoacid = []  # Topological polar surface area
    rotatable_bonds_aminoacid = []
    
    aminoacid_keys_list = []
    
    for (name, smiles) in unique_aminoacids.keys():
        try:
            mol = Chem.MolFromSmiles(smiles)
            
            if mol is not None:

                wt = round(Descriptors.MolWt(mol), 4)
                logp = round(Crippen.MolLogP(mol), 4)
                n_atoms = round(float(mol.GetNumAtoms()), 4)
                hbd = round(float(Descriptors.NumHDonors(mol)), 4)
                hba = round(float(Descriptors.NumHAcceptors(mol)), 4)
                tpsa = round(Descriptors.TPSA(mol), 4)
                rot_bonds = round(float(Descriptors.NumRotatableBonds(mol)), 4)
                
                wt_aminoacid.append(wt)
                logp_aminoacid.append(logp)
                atoms_aminoacid.append(n_atoms)
                hbd_aminoacid.append(hbd)
                hba_aminoacid.append(hba)
                tpsa_aminoacid.append(tpsa)
                rotatable_bonds_aminoacid.append(rot_bonds)
                
                key = f"{name}_{wt}_{logp}_{n_atoms}"
                aminoacid_keys_list.append(key)
            else:
                print(f"Warning: Could not parse SMILES for {name}: {smiles}")
                wt_aminoacid.append(0.0)
                logp_aminoacid.append(0.0)
                atoms_aminoacid.append(0.0)
                hbd_aminoacid.append(0.0)
                hba_aminoacid.append(0.0)
                tpsa_aminoacid.append(0.0)
                rotatable_bonds_aminoacid.append(0.0)
                
                aminoacid_keys_list.append(f"{name}_default")
        except Exception as e:
            print(f"Error processing {name}: {str(e)}")
            wt_aminoacid.append(0.0)
            logp_aminoacid.append(0.0)
            atoms_aminoacid.append(0.0)
            hbd_aminoacid.append(0.0)
            hba_aminoacid.append(0.0)
            tpsa_aminoacid.append(0.0)
            rotatable_bonds_aminoacid.append(0.0)
            
            aminoacid_keys_list.append(f"{name}_default")
    
    # Build feature dictionary
    aminoacid_features_dict = {}
    
    for i, key in enumerate(aminoacid_keys_list):
        wt_feature = np.array([wt_aminoacid[i]])
        logp_feature = np.array([logp_aminoacid[i]])
        atoms_feature = np.array([atoms_aminoacid[i]])
        tpsa_feature = np.array([tpsa_aminoacid[i]])
        rot_bonds_feature = np.array([rotatable_bonds_aminoacid[i]])
        hbd_feature = np.array([hbd_aminoacid[i]])
        hba_feature = np.array([hba_aminoacid[i]]) 
      
        aminoacid_feature_vector = np.concatenate([
            wt_feature,
            logp_feature,
            atoms_feature,
            tpsa_feature,
            rot_bonds_feature,
            hbd_feature,
            hba_feature
        ])
        
        aminoacid_features_dict[key] = aminoacid_feature_vector

    default_feature_dim = aminoacid_feature_vector.shape[0]
    
    print(f"Computed {len(aminoacid_features_dict)} aminoacid feature vectors")
    print(f"Feature dimension: {default_feature_dim}")
    
    return aminoacid_features_dict


def get_standard_aminoacid_features():
    """
    Get features for standard 20 amino acids (for compatibility)
    Returns the same format as original get_aminoacid_features()
    NOTE: This function uses standard amino acid SMILES instead of HELM
    """
    wt_amino = []
    logp_amino = []
    atoms_amino = []
    hbd_amino = []
    hba_amino = []
    tpsa_amino = []
    rotatable_bonds_amino = []

    # Standard 20 amino acids with their SMILES
    # These are simplified SMILES for standard amino acids without termini caps
    aminoacids_smiles = {
        "A": "CC(N)C(=O)O",  # Alanine
        "R": "NC(CCCNC(=N)N)C(=O)O",  # Arginine
        "N": "NC(CC(=O)N)C(=O)O",  # Asparagine
        "D": "NC(CC(=O)O)C(=O)O",  # Aspartic acid
        "C": "NC(CS)C(=O)O",  # Cysteine
        "Q": "NC(CCC(=O)N)C(=O)O",  # Glutamine
        "E": "NC(CCC(=O)O)C(=O)O",  # Glutamic acid
        "G": "NCC(=O)O",  # Glycine
        "H": "NC(CC1=CNC=N1)C(=O)O",  # Histidine
        "I": "CCC(C)C(N)C(=O)O",  # Isoleucine
        "L": "CC(C)CC(N)C(=O)O",  # Leucine
        "K": "NCCCCC(N)C(=O)O",  # Lysine
        "M": "CSCCC(N)C(=O)O",  # Methionine
        "F": "NC(CC1=CC=CC=C1)C(=O)O",  # Phenylalanine
        "P": "O=C(O)C1CCCN1",  # Proline
        "S": "NC(CO)C(=O)O",  # Serine
        "T": "CC(O)C(N)C(=O)O",  # Threonine
        "W": "NC(CC1=CNC2=CC=CC=C12)C(=O)O",  # Tryptophan
        "Y": "NC(CC1=CC=C(O)C=C1)C(=O)O",  # Tyrosine
        "V": "CC(C)C(N)C(=O)O"  # Valine
    }

    # Process each amino acid from SMILES
    for amino, smiles in aminoacids_smiles.items():
        try:
            amino_mol = Chem.MolFromSmiles(smiles)

            if amino_mol is not None:
                wt_amino.append(round(Descriptors.MolWt(amino_mol), 4))
                logp_amino.append(round(Crippen.MolLogP(amino_mol), 4))
                atoms_amino.append(round(float(amino_mol.GetNumAtoms()), 4))
                hbd_amino.append(round(float(Descriptors.NumHDonors(amino_mol)), 4))
                hba_amino.append(round(float(Descriptors.NumHAcceptors(amino_mol)), 4))
                tpsa_amino.append(round(Descriptors.TPSA(amino_mol), 4))
                rotatable_bonds_amino.append(round(float(Descriptors.NumRotatableBonds(amino_mol)), 4))
            else:
                wt_amino.append(0.0)
                logp_amino.append(0.0)
                atoms_amino.append(0.0)
                hbd_amino.append(0.0)
                hba_amino.append(0.0)
                tpsa_amino.append(0.0)
                rotatable_bonds_amino.append(0.0)
        except:
            wt_amino.append(0.0)
            logp_amino.append(0.0)
            atoms_amino.append(0.0)
            hbd_amino.append(0.0)
            hba_amino.append(0.0)
            tpsa_amino.append(0.0)
            rotatable_bonds_amino.append(0.0)
    
    # Build feature dictionary
    aminoacids_features_dict = {}

    for i, amino in enumerate(aminoacids_smiles.keys()):
        key = f"{amino}_{wt_amino[i]}_{logp_amino[i]}_{atoms_amino[i]}"

        wt_feature = np.array([wt_amino[i]])
        logp_feature = np.array([logp_amino[i]])
        atoms_feature = np.array([atoms_amino[i]])
        hbd_feature = np.array([hbd_amino[i]])
        hba_feature = np.array([hba_amino[i]])
        tpsa_feature = np.array([tpsa_amino[i]])
        rot_bonds_feature = np.array([rotatable_bonds_amino[i]])

        aminoacid_feature = np.concatenate([
            wt_feature,
            logp_feature,
            atoms_feature,
            hbd_feature,
            hba_feature,
            tpsa_feature,
            rot_bonds_feature
        ])

        aminoacids_features_dict[key] = aminoacid_feature

    return aminoacids_features_dict
