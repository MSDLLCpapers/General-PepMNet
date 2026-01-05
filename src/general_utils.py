"""
Modified PepMNet utils.py for general peptide dataset
"""
from collections import defaultdict
import numpy as np

import torch
from torch_geometric.data import Data

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

from sklearn.preprocessing import OneHotEncoder


def sequences_geodata_general(cc, smiles, peptide_id, y,
                              node_ft_dict, edge_ft_dict, device):
    """
    Build PyTorch Geometric graph for a general peptide

    Args:
        cc: Sample counter
        smiles: Canonical SMILES string (used to create molecule)
        peptide_id: Peptide identifier
        y: Target property value
        node_ft_dict: Pre-computed node feature dictionary
        edge_ft_dict: Pre-computed edge feature dictionary
        device: torch device
    """

    # ========== STEP 1: SMILES to RDKit Molecule ==========
    # if peptide_id == 2273:
    #     print("SMILES:", smiles)
    #     print("Peptide ID:", peptide_id)
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Failed to parse SMILES: {smiles}")
    except Exception as e:
        raise ValueError(f"SMILES parsing error: {str(e)}")
    
    # ========== STEP 2: ATOM-LEVEL FEATURES ========== 
    atomic_number = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    aromaticity = [int(atom.GetIsAromatic()) for atom in molecule.GetAtoms()]
    num_bonds = [atom.GetDegree() for atom in molecule.GetAtoms()]
    bonded_hydrogens = [atom.GetTotalNumHs() for atom in molecule.GetAtoms()]
    hybridization = [atom.GetHybridization().real for atom in molecule.GetAtoms()]
    implicit_valence = [atom.GetImplicitValence() for atom in molecule.GetAtoms()]
    
    # Create node feature keys
    node_keys_features = [
        f"{atomic}_{aromatic}_{bonds}_{hydrogen}_{hybrid}_{impli_vale}" 
        for atomic, aromatic, bonds, hydrogen, hybrid, impli_vale
        in zip(atomic_number, aromaticity, num_bonds, bonded_hydrogens, 
               hybridization, implicit_valence)
    ]
    
    # Map to feature vectors
    nodes_features = torch.tensor(
        np.array([node_ft_dict[x] for x in node_keys_features]), 
        dtype=torch.float32
    )
    
    # ========== STEP 3:  EDGE-LEVEL FEATURES ==========
    edge_key_features = []
    for bond in molecule.GetBonds():
        bond_type = bond.GetBondTypeAsDouble()
        in_ring = int(bond.IsInRing())
        conjugated = int(bond.GetIsConjugated())
        bond_aromatic = int(bond.GetIsAromatic())
        valence_contribution_i = int(bond.GetValenceContrib(bond.GetBeginAtom()))
        valence_contribution_f = int(bond.GetValenceContrib(bond.GetEndAtom()))
        
        edge_key_features.append(
            f"{bond_type:.1f}_{in_ring:.1f}_{conjugated:.1f}_{bond_aromatic:.1f}_"
            f"{valence_contribution_i:.1f}_{valence_contribution_f:.1f}"
        )
    
    edges_features = torch.tensor(
        np.array([edge_ft_dict[x] for x in edge_key_features]), 
        dtype=torch.float32
    )
    
    # Get edge indices (bond connectivity)
    graph_edges = get_edge_indices(molecule)[0]
    # print("graph_edge:", graph_edges)

    # ========== STEP 4: AMINO ACID-LEVEL FEATURES ==========
    # Identify peptide bonds and assign atoms to residues
    edges_peptidic = get_edge_indices(molecule)[1]
    # print("edges_peptidic:", edges_peptidic)
    edges_nonpeptidic = get_non_peptide_idx(molecule)
    # print("edges_nonpeptidic", edges_nonpeptidic)

    # Get atom-to-residue labels, fragment SMILES, and residue connectivity
    labels_aminoacid_atoms, fragment_smiles_list, residue_connectivity = get_label_aminoacid_atoms(
        edges_peptidic, edges_nonpeptidic, molecule
    )
    # print("labels_aminoacid_atoms:", labels_aminoacid_atoms)

    # Determine number of amino acids from fragmentation
    num_aminoacids = len(fragment_smiles_list)

    # Print fragmentation information
    # print("\n" + "="*80)
    # print("FRAGMENTATION RESULTS:")
    # print("="*80)
    # print(f"Input SMILES: {smiles}")
    # print(f"\nFragmented SMILES from molecule:")
    # for i, frag_smiles in enumerate(fragment_smiles_list):
    #     print(f"  [{i}] {frag_smiles}")
    # print(f"Total fragments (amino acids): {num_aminoacids}")
    # print(f"Residue connectivity (peptide bonds): {residue_connectivity}")
    # print("="*80 + "\n")

    # Compute simple aminoacid features from fragment SMILES
    aminoacid_features_list = []
    for frag_smiles in fragment_smiles_list:
        try:
            frag_mol = Chem.MolFromSmiles(frag_smiles)
            if frag_mol is not None:
                # Compute molecular descriptors for each fragment
                wt = Descriptors.MolWt(frag_mol)
                logp = Crippen.MolLogP(frag_mol)
                n_atoms = float(frag_mol.GetNumAtoms())
                n_heavy_atoms = float(frag_mol.GetNumHeavyAtoms())
                tpsa = Descriptors.TPSA(frag_mol)
                n_rotatable = Descriptors.NumRotatableBonds(frag_mol)
                n_h_acceptors = Descriptors.NumHAcceptors(frag_mol)
                n_h_donors = Descriptors.NumHDonors(frag_mol)

                # Create feature vector
                features = [wt, logp, n_atoms, n_heavy_atoms, tpsa,
                           n_rotatable, n_h_acceptors, n_h_donors]
            else:
                features = [0.0] * 8
        except:
            features = [0.0] * 8

        aminoacid_features_list.append(features)

    aminoacid_features = torch.tensor(
        np.array(aminoacid_features_list),
        dtype=torch.float32,
        device=device
    )

    # print("aminoacid_features:", aminoacid_features.shape)

    # ========== STEP 5: SEQUENCE-LEVEL CONNECTIVITY ==========
    # Create connectivity graph based on actual peptide bonds
    amino_index = get_amino_indices(residue_connectivity, device)
    # if peptide_id == 2273:
    #     print("amino_index:", amino_index)
    
    # ========== STEP 6: BUILD PyG DATA OBJECT ==========
    y_tensor = torch.tensor(np.array([y]), dtype=torch.float32, device=device)
    
    geo_dp = Data(
        # Atom-level graph
        x=nodes_features,
        edge_index=graph_edges,
        edge_attr=edges_features,

        # Atom-to-residue mapping
        aminoacid_labels=labels_aminoacid_atoms,

        # Residue-level features
        aminoacids_features=(cc, aminoacid_features),
        amino_index=(cc, amino_index),

        # Target and metadata
        y=y_tensor,
        cc=cc,
        peptide_id=peptide_id,
        sequence=peptide_id,      # For compatibility with general_process.py
        smiles=smiles,            # SMILES representation
        num_aminoacids=num_aminoacids
    )

    return geo_dp


def get_amino_indices(residue_connectivity, device):
    """
    Create connectivity graph for amino acid sequence based on actual peptide bonds

    Args:
        residue_connectivity: List of tuples (residue_i, residue_j) representing peptide bond connectivity
        device: torch device

    Returns:
        torch.Tensor: Edge indices in PyG format [2, num_edges]
    """
    if len(residue_connectivity) == 0:
        # Single aminoacid case or no connections
        return torch.zeros((2, 0), dtype=torch.long, device=device)

    # Create bidirectional edges (both directions for each peptide bond)
    edges = []
    for residue_i, residue_j in residue_connectivity:
        edges.append((residue_i, residue_j))
        edges.append((residue_j, residue_i))  # Add reverse direction

    graph_edges = [[x[0] for x in edges], [x[1] for x in edges]]
    return torch.tensor(graph_edges, dtype=torch.long, device=device)


def get_features(smiles_list=None):
    """
    Pre-compute node and edge feature dictionaries
    
    Args:
        smiles_list: List of SMILES strings from dataset.
    """

    if smiles_list is not None and len(smiles_list) > 0:
        print(f"Building node and edge feature dictionaries from {len(smiles_list)} SMILES...")
        molecules = []
        
        for idx, smiles in enumerate(smiles_list):
            if idx % 5000 == 0:
                print(f"  Processing SMILES {idx}/{len(smiles_list)}")
            
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    molecules.append(mol)
            except:
                continue
        
        print(f"Successfully parsed {len(molecules)} molecules from SMILES")
    
    else:
        raise ValueError(f"No SMILES provided for building node and edge feature dictionaries")

    # nodes feature list
    atomic_number = []
    aromaticity = []
    num_bonds = []
    bonded_hydrogens = []
    hybridization = []
    implicit_valence = []

    # edges feature list
    bond_type = []
    in_ring = []
    conjugated = []
    bond_aromatic = []
    valence_contribution_i = []
    valence_contribution_f = []
    
    # Extract features from all molecules
    print("Extracting atom and bond features...")
    for molecule in molecules:
        # Node features
        for atom in molecule.GetAtoms():
            atomic_number.append(atom.GetAtomicNum())
            aromaticity.append(int(atom.GetIsAromatic()))
            num_bonds.append(atom.GetDegree())
            bonded_hydrogens.append(atom.GetTotalNumHs())
            hybridization.append(atom.GetHybridization().real)
            implicit_valence.append(atom.GetImplicitValence())
        
        # Edge features
        for bond in molecule.GetBonds():
            bond_type.append(bond.GetBondTypeAsDouble())
            in_ring.append(int(bond.IsInRing()))
            conjugated.append(int(bond.GetIsConjugated()))
            bond_aromatic.append(int(bond.GetIsAromatic()))
            valence_contribution_i.append(int(bond.GetValenceContrib(bond.GetBeginAtom())))
            valence_contribution_f.append(int(bond.GetValenceContrib(bond.GetEndAtom())))
    
    # Print statistics
    print(f"\nNode Feature statistics:")
    print(f"  Unique atomic numbers: {len(set(atomic_number))} - {sorted(set(atomic_number))}")
    print(f"  Unique aromaticity values: {len(set(aromaticity))} - {sorted(set(aromaticity))}")
    print(f"  Unique degree values: {len(set(num_bonds))} - {sorted(set(num_bonds))}")
    print(f"  Unique hydrogen counts: {len(set(bonded_hydrogens))} - {sorted(set(bonded_hydrogens))}")
    print(f"  Unique hybridization values: {len(set(hybridization))} - {sorted(set(hybridization))}")
    print(f"  Unique implicit_valence: {len(set(implicit_valence))} - {sorted(set(implicit_valence))}")

    print(f"  Unique bond types: {len(set(bond_type))} - {sorted(set(bond_type))}")
    print(f"  Unique in_ring: {len(set(in_ring))} - {sorted(set(in_ring))}")
    print(f"  Unique conjugated: {len(set(conjugated))} - {sorted(set(conjugated))}")
    print(f"  Unique bond_aromatic: {len(set(bond_aromatic))} - {sorted(set(bond_aromatic))}")
    print(f"  Unique valence_contribution_i: {len(set(valence_contribution_i))} - {sorted(set(valence_contribution_i))}")
    print(f"  Unique valence_contribution_f: {len(set(valence_contribution_f))} - {sorted(set(valence_contribution_f))}")
    
    # Create one-hot encoders for categorical features
    set_atomic_number = sorted(list(set(atomic_number)))
    set_aromaticity = sorted(list(set(aromaticity)))
    set_num_bonds = sorted(list(set(num_bonds)))
    set_bonded_hydrogens = sorted(list(set(bonded_hydrogens)))
    set_hybridization = sorted(list(set(hybridization)))
    set_implicit_valence = sorted(list(set(implicit_valence)))
    
    # Node encoders
    codificador_atomic_number = OneHotEncoder(sparse=False)
    codificador_aromaticity = OneHotEncoder(sparse=False)
    codificador_num_bonds = OneHotEncoder(sparse=False)
    codificador_bonded_hydrogens = OneHotEncoder(sparse=False)
    codificador_hybridization = OneHotEncoder(sparse=False)
    codificador_implicit_valence = OneHotEncoder(sparse=False)
    
    codificador_atomic_number.fit(np.array(set_atomic_number).reshape(-1, 1))
    codificador_aromaticity.fit(np.array(set_aromaticity).reshape(-1, 1))
    codificador_num_bonds.fit(np.array(set_num_bonds).reshape(-1, 1))
    codificador_bonded_hydrogens.fit(np.array(set_bonded_hydrogens).reshape(-1, 1))
    codificador_hybridization.fit(np.array(set_hybridization).reshape(-1, 1))
    codificador_implicit_valence.fit(np.array(set_implicit_valence).reshape(-1, 1))
    
    # Build node feature dictionary
    print("\nBuilding node feature dictionary...")
    node_features_dict = {}
    for atomic, aromatic, bonds, hydrogen, hybrid, impli_vale in zip(
        atomic_number, aromaticity, num_bonds, bonded_hydrogens, 
        hybridization, implicit_valence
    ):
        node_key = f"{atomic}_{aromatic}_{bonds}_{hydrogen}_{hybrid}_{impli_vale}"
        
        if node_key in node_features_dict:
            continue
        
        atomic_feature = codificador_atomic_number.transform([[atomic]]).flatten()
        aromatic_feature = codificador_aromaticity.transform([[aromatic]]).flatten()
        bonds_feature = codificador_num_bonds.transform([[bonds]]).flatten()
        hydrogen_feature = codificador_bonded_hydrogens.transform([[hydrogen]]).flatten()
        hybrid_feature = codificador_hybridization.transform([[hybrid]]).flatten()
        impli_vale_feature = codificador_implicit_valence.transform([[impli_vale]]).flatten()
        
        node_feature_vector = np.concatenate([
            atomic_feature, aromatic_feature, bonds_feature,
            hydrogen_feature, hybrid_feature, impli_vale_feature
        ])
        
        node_features_dict[node_key] = node_feature_vector
    
    # Edge encoders
    set_bond_type = sorted(list(set(bond_type)))
    set_in_ring = sorted(list(set(in_ring)))
    set_conjugated = sorted(list(set(conjugated)))
    set_bond_aromatic = sorted(list(set(bond_aromatic)))
    set_valence_contribution_i = sorted(list(set(valence_contribution_i)))
    set_valence_contribution_f = sorted(list(set(valence_contribution_f)))
    
    codificador_bond_type = OneHotEncoder(sparse=False)
    codificador_in_ring = OneHotEncoder(sparse=False)
    codificador_conjugated = OneHotEncoder(sparse=False)
    codificador_aromatic_bond = OneHotEncoder(sparse=False)
    codificador_valence_contribution_i = OneHotEncoder(sparse=False)
    codificador_valence_contribution_f = OneHotEncoder(sparse=False)
    
    codificador_bond_type.fit(np.array(set_bond_type).reshape(-1, 1))
    codificador_in_ring.fit(np.array(set_in_ring).reshape(-1, 1))
    codificador_conjugated.fit(np.array(set_conjugated).reshape(-1, 1))
    codificador_aromatic_bond.fit(np.array(set_bond_aromatic).reshape(-1, 1))
    codificador_valence_contribution_i.fit(np.array(set_valence_contribution_i).reshape(-1, 1))
    codificador_valence_contribution_f.fit(np.array(set_valence_contribution_f).reshape(-1, 1))
    
    # Build edge feature dictionary
    print("Building edge feature dictionary...")
    edge_features_dict = {}
    for bond, ring, conjugat, aroma, valence_i, valence_f in zip(
        bond_type, in_ring, conjugated, bond_aromatic, 
        valence_contribution_i, valence_contribution_f
    ):
        edge_key = f"{bond:.1f}_{ring:.1f}_{conjugat:.1f}_{aroma:.1f}_{valence_i:.1f}_{valence_f:.1f}"
        
        if edge_key in edge_features_dict:
            continue
        
        bond_feature = codificador_bond_type.transform([[bond]]).flatten()
        ring_feature = codificador_in_ring.transform([[ring]]).flatten()
        conjugated_feature = codificador_conjugated.transform([[conjugat]]).flatten()
        aroma_feature = codificador_aromatic_bond.transform([[aroma]]).flatten()
        valence_feature_i = codificador_valence_contribution_i.transform([[valence_i]]).flatten()
        valence_feature_f = codificador_valence_contribution_f.transform([[valence_f]]).flatten()
        
        edge_feature_vector = np.concatenate([
            bond_feature, ring_feature, conjugated_feature, 
            aroma_feature, valence_feature_i, valence_feature_f
        ])
        
        edge_features_dict[edge_key] = edge_feature_vector
    
    print(f"\nFeature dictionaries created:")
    print(f"  Node feature keys: {len(node_features_dict)}")
    print(f"  Node feature dimension: {len(list(node_features_dict.values())[0])}")
    print(f"  Edge feature keys: {len(edge_features_dict)}")
    print(f"  Edge feature dimension: {len(list(edge_features_dict.values())[0])}")
    
    return node_features_dict, edge_features_dict


def get_edge_indices(molecule):
    """Extract edge indices from molecule"""
    edges_peptidic = []
    for bond in molecule.GetBonds():
        edges_peptidic.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    
    graph_edges = [[x[0] for x in edges_peptidic], [x[1] for x in edges_peptidic]]
    
    return torch.tensor(graph_edges, dtype=torch.long), edges_peptidic


def get_non_peptide_idx(molecule):
    """
    Identifies and returns a list of non-peptide bond indices in a given molecule.

    This function iterates through the bonds of the molecule and evaluates various atomic properties
    to determine if each bond is non-peptidic. It checks the atomic numbers, hybridization,
    neighbors, and hydrogen counts of the atoms involved in each bond. Bonds that do not meet the
    criteria for peptide bonds are added to a list, which is returned as a list of tuples
    containing the indices of the atoms forming these bonds.

    Parameters:
        molecule (rdkit.Chem.Mol): The RDKit molecule representation to be analyzed.

    Returns:
        list: A list of tuples, where each tuple contains the indices of atoms forming non-peptide bonds.
    """
    edges_nonpeptidic = []
    
    for bond in molecule.GetBonds():
        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()
        atomic_num1 = atom1.GetAtomicNum()
        atomic_num2 = atom2.GetAtomicNum()
        
        neighbors_1 = list(atom1.GetNeighbors())
        neighbors_1_list = [neighbor.GetAtomicNum() for neighbor in neighbors_1]
        neighbors_2 = list(atom2.GetNeighbors())
        neighbors_2_list = [neighbor.GetAtomicNum() for neighbor in neighbors_2]
        
        hibrid_1 = str(atom1.GetHybridization())
        hibrid_2 = str(atom2.GetHybridization())
        hidrog_1 = atom1.GetTotalNumHs()
        hidrog_2 = atom2.GetTotalNumHs()
        bond_type = str(bond.GetBondType())
        conjugated = str(bond.GetIsConjugated())
        
        # Check if it's NOT a peptide bond (C-N with specific properties)
        is_peptide_bond_1 = (
            atomic_num1 == 6 and  # C
            atomic_num2 == 7 and  # N
            8 in neighbors_1_list and  # O is neighbor of C
            hibrid_1 == 'SP2' and
            hibrid_2 == 'SP2' and
            hidrog_1 == 0 and  # C
            (hidrog_2 == 1 or hidrog_2 == 0) and  # N (0 for proline)
            conjugated == 'True' and
            bond_type == 'SINGLE'
        )
        
        is_peptide_bond_2 = (
            atomic_num1 == 7 and  # N
            atomic_num2 == 6 and  # C
            8 in neighbors_2_list and  # O is neighbor of C
            hibrid_1 == 'SP2' and
            hibrid_2 == 'SP2' and
            (hidrog_1 == 1 or hidrog_1 == 0) and  # N (0 for proline)
            hidrog_2 == 0 and  # C
            conjugated == 'True' and
            bond_type == 'SINGLE'
        )
        
        if not (is_peptide_bond_1 or is_peptide_bond_2):
            edges_nonpeptidic.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    
    return edges_nonpeptidic


def get_label_aminoacid_atoms(edges_peptidic, edges_nonpeptidic, molecule):
    """
    Labels atoms based on which residue/monomer they belong to
    Fragments molecule at peptide bonds and assigns each atom to its fragment

    Returns:
        torch.Tensor: [num_atoms] where each value indicates which monomer the atom belongs to
        list: List of SMILES strings for each fragment
        list: List of tuples (residue_i, residue_j) representing peptide bond connectivity
    """
    # Find bonds that are peptide bonds (in peptidic but not in nonpeptidic)
    set_with = set(edges_peptidic)
    set_witout = set(edges_nonpeptidic)
    tuplas_diferentes = list(set_with.symmetric_difference(set_witout))

    # Get bond indices to break and store the atom pairs for peptide bonds
    break_idx = []
    peptide_bond_atoms = []  # Store (atom_i, atom_j) for each peptide bond
    for tupla in tuplas_diferentes:
        atom_1, atom_2 = tupla
        bond = molecule.GetBondBetweenAtoms(atom_1, atom_2)
        if bond is not None:
            break_idx.append(bond.GetIdx())
            peptide_bond_atoms.append((atom_1, atom_2))

    # Fragment the molecule at peptide bonds
    fragment_smiles_list = []
    if len(break_idx) > 0:
        mol_f = Chem.FragmentOnBonds(molecule, break_idx, addDummies=False)

        # Get atom indices for each fragment
        frags_atom_indices = Chem.GetMolFrags(mol_f, asMols=False)

        # Also get fragment molecules to extract SMILES
        frags_as_mols = Chem.GetMolFrags(mol_f, asMols=True)

        # Extract SMILES for each fragment
        for frag_mol in frags_as_mols:
            try:
                frag_no_h = Chem.RemoveHs(frag_mol)
                frag_smiles = Chem.MolToSmiles(frag_no_h, canonical=True)
                fragment_smiles_list.append(frag_smiles)
            except:
                fragment_smiles_list.append("ERROR_CONVERTING_SMILES")

        # Create mapping: atom_index -> fragment_index
        num_atoms = molecule.GetNumAtoms()
        peptide_idx = np.zeros(num_atoms, dtype=np.int64)

        for frag_idx, atom_indices in enumerate(frags_atom_indices):
            for atom_idx in atom_indices:
                peptide_idx[atom_idx] = frag_idx

        # Map peptide bonds from atom indices to residue indices
        residue_connectivity = []
        for atom_1, atom_2 in peptide_bond_atoms:
            residue_1 = peptide_idx[atom_1]
            residue_2 = peptide_idx[atom_2]
            if residue_1 != residue_2:  # Should always be true for peptide bonds
                residue_connectivity.append((int(residue_1), int(residue_2)))
    else:
        # No peptide bonds to break (single monomer or fully cyclic)
        num_atoms = molecule.GetNumAtoms()
        peptide_idx = np.zeros(num_atoms, dtype=np.int64)
        residue_connectivity = []  # No connections for single residue

        # Entire molecule is one fragment
        try:
            mol_no_h = Chem.RemoveHs(molecule)
            whole_smiles = Chem.MolToSmiles(mol_no_h, canonical=True)
            fragment_smiles_list.append(whole_smiles)
        except:
            fragment_smiles_list.append("ERROR_CONVERTING_SMILES")

    return torch.tensor(peptide_idx.tolist(), dtype=torch.long), fragment_smiles_list, residue_connectivity