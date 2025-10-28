#!/usr/bin/env python3

#     General-PepMNet is a hierarchical graph neural network for predicting peptide properties.
#     Copyright © 2025 Merck & Co., Inc., Rahway, NJ, USA and its affiliates. All rights reserved.

#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.

#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.

#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <http://www.gnu.org/licenses/>.

from collections import defaultdict
import numpy as np
import re
import torch
from torch_geometric.data import Data

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

from sklearn.preprocessing import OneHotEncoder
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.Align import substitution_matrices

import requests
from typing import List, Dict, Optional
from mordred import Calculator, descriptors
import pandas as pd


def sequences_geodata_1(
    cc,
    smiles,
    helm,
    y,
    aminoacids_ft_dict,
    node_ft_dict,
    edge_ft_dict,
    device,
    has_targets,
):
    print("Song utils.py in sequences_geodata_1")
    # Atoms
    # sequence = get_sequence(sequence)

    # polymer_id = "PEPTIDE1"
    # helm_notation = peptide_to_helm(sequence, polymer_id)
    helm_notation = helm
    # molecule = Chem.MolFromHELM(helm_notation)
    molecule = Chem.MolFromSmiles(smiles)

    atomic_number = [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    aromaticity = [int(atom.GetIsAromatic()) for atom in molecule.GetAtoms()]
    num_bonds = [atom.GetDegree() for atom in molecule.GetAtoms()]
    bonded_hydrogens = [atom.GetTotalNumHs() for atom in molecule.GetAtoms()]
    hybridization = [atom.GetHybridization().real for atom in molecule.GetAtoms()]
    implicit_valence = [atom.GetImplicitValence() for atom in molecule.GetAtoms()]

    node_keys_features = [
        f"{atomic}_{aromatic}_{bonds}_{hydrogen}_{hybrid}_{impli_vale}"
        for atomic, aromatic, bonds, hydrogen, hybrid, impli_vale in zip(
            atomic_number,
            aromaticity,
            num_bonds,
            bonded_hydrogens,
            hybridization,
            implicit_valence,
        )
    ]
    print("in utils.py node_keys_features,", node_keys_features)
    edge_key_features = []
    for bond in molecule.GetBonds():
        bond_type = bond.GetBondTypeAsDouble()
        in_ring = int(bond.IsInRing())
        conjugated = int(bond.GetIsConjugated())
        bond_aromatic = int(bond.GetIsAromatic())
        valence_contribution_i = int(bond.GetValenceContrib(bond.GetBeginAtom()))
        valence_contribution_f = int(bond.GetValenceContrib(bond.GetEndAtom()))

        edge_key_features.append(
            f"{bond_type:.1f}_{in_ring:.1f}_{conjugated:.1f}_{bond_aromatic:.1f}_{valence_contribution_i:.1f}_{valence_contribution_f:.1f}"
        )
    print("in utils.py edge_key_features,", edge_key_features)
    # for  x in node_keys_features:
    #     print(x)
    #     print(np.array(node_ft_dict[x]))
    nodes_features = torch.tensor(
        np.array([node_ft_dict[x] for x in node_keys_features]), dtype=torch.float32
    )
    edges_features = torch.tensor(
        np.array([edge_ft_dict[x] for x in edge_key_features]), dtype=torch.float32
    )
    graph_edges = get_edge_indices(molecule)[0]

    #### Here need to be checked

    edges_peptidic = get_edge_indices(molecule)[1]
    print("edges_peptidic:", edges_peptidic)
    edges_nonpeptidic = get_non_peptide_idx(molecule)
    print("edges_nonpeptidic:", edges_nonpeptidic)
    labels_aminoacid_atoms = get_label_aminoacid_atoms(
        edges_peptidic, edges_nonpeptidic, molecule
    )
    print("labels_aminoacid_atoms,", labels_aminoacid_atoms)

    # amino acid feature:

    ############# temporal for test, change to crafted features later on##############
    # aminoacids_features_dict = aminoacids_ft_dict
    # if smiles == 'N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CS)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N1[C@@]([H])(CCC1)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)NCC(=O)N[C@@]([H])(Cc1ccc(O)cc1)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(Cc1ccc(O)cc1)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC1=CN=C-N1)C(=O)N[C@@]([H])([C@]([H])(CC)C)C(=O)N[C@@]([H])(CCC(=O)N)C(=O)N[C@@]([H])(CCCCN)C(=O)O':
    #     sequence = 'DCDPTTGETDDEGYEDEYVLEDLEVTVADHIQK'
    # elif smiles == 'N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CCC(=O)N)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)N)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(CC(C)C)C(=O)NCC(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)N)C(=O)N[C@@]([H])(C)C(=O)NCC(=O)N[C@@]([H])(CC(=O)O)C(=O)NCC(=O)N1[C@@]([H])(CCC1)C(=O)NCC(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)NCC(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CC1=CN=C-N1)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])':
    #     sequence = 'SSSQDSEVSTVVSNSSGETLGADSDLSSNAGDGPGGEGSVHLASSR'

    # aminoacids =get_aminoacids_2(sequence)

    # aminoacids_mol = [get_molecule(amino) for amino in aminoacids]
    # aminoacids_biopython = [ProteinAnalysis(amino) for amino in aminoacids]
    # wt_amino=[round(Descriptors.MolWt(amino), 4) for amino in aminoacids_mol]
    # aromaticity_amino=[round(amino.aromaticity(), 4) for amino in aminoacids_biopython]
    # hydrophobicity_amino=[round(amino.gravy(), 4) for amino in aminoacids_biopython]
    # net_charge_amino=[round(amino.charge_at_pH(7), 4) for amino in aminoacids_biopython]
    # p_iso_amino=[round(amino.isoelectric_point(), 4) for amino in aminoacids_biopython]
    # logp_amino=[round(Crippen.MolLogP(amino), 4) for amino in aminoacids_mol]
    # atoms_amino=[round(float(amino.GetNumAtoms()), 4) for amino in aminoacids_mol]

    # aminoacids_keys_features = [f"{wt}_{aromaticity}_{hydrophobicity}_{net_charge}_{p_iso}_{logp}_{atoms}"
    #                             for wt, aromaticity, hydrophobicity, net_charge, p_iso, logp, atoms
    #                             in zip(wt_amino, aromaticity_amino, hydrophobicity_amino, net_charge_amino, p_iso_amino, logp_amino, atoms_amino)]

    # aminoacids_features = (cc,torch.tensor(np.array([aminoacids_features_dict[x] for x in aminoacids_keys_features]), dtype=torch.float32, device = device))
    # # blosum62 = (cc, torch.tensor(np.array([construir_matriz_caracteristicas(sequence)]), dtype =torch.float32, device = device))
    # num_aminoacidos = len(sequence)
    # amino_index = (cc, get_amino_indices(num_aminoacidos, device))
    ######################################################################################

    aminoacids_features_dict = aminoacids_ft_dict
    aminoacids = parse_helm_to_dict(helm_string=helm_notation)
    aminoacids_keys_features = []
    num_aminoacidos = 0
    for chain in aminoacids["chains"]:
        for monomer_name in aminoacids["monomers"][chain]:
            aminoacids_keys_features.append(monomer_name)
            num_aminoacidos += 1
    print(aminoacids_keys_features)

    aminoacids_features = (
        cc,
        torch.tensor(
            np.array(
                [
                    aminoacids_features_dict[x]["features"]
                    for x in aminoacids_keys_features
                ]
            ),
            dtype=torch.float32,
            device=device,
        ),
    )
    print(aminoacids_features)

    amino_index = (cc, get_amino_indices(aminoacids, device))
    print(amino_index)
    print("finish amino acid features")

    if has_targets:
        y = torch.tensor(np.array([y]), dtype=torch.float32, device=device)

        geo_dp = Data(
            x=nodes_features,
            y=y,
            edge_index=graph_edges,
            edge_attr=edges_features,
            monomer_labels=labels_aminoacid_atoms,
            aminoacids_features=aminoacids_features,
            # blosumn=blosum62,
            cc=cc,
            # sequence = sequence,
            amino_index=amino_index,
        )
        print("Song utils.py finish sequences_geodata_1")
        return geo_dp

    else:
        geo_dp = Data(
            x=nodes_features,
            edge_index=graph_edges,
            edge_attr=edges_features,
            monomer_labels=labels_aminoacid_atoms,
            aminoacids_features=aminoacids_features,
            # blosumn=blosum62,
            cc=cc,
            # sequence = sequence,
            amino_index=amino_index,
        )
        print("Song utils.py finish sequences_geodata_1")
        return geo_dp


# ---------------------------------- For independet sets with out targets values ---------------------------------------

##### This is only for linear peptide
# def get_amino_indices(num_aminoacid, device):
#     edges = []
#     for i in range(num_aminoacid-1):
#         edges.append((i, i + 1))

#     graph_edges = [[x[0] for x in edges], [x[1] for x in edges]]

#     return torch.tensor(graph_edges, dtype=torch.long, device = device)


# /////////////////// Atomic Features //////////////////////////////////////

# Creating the dictionaries based on the dataset information

# Convert to Helm notation to use Rdkit
# def peptide_to_helm(peptide, polymer_id):
#     sequence = peptide.replace("(ac)", "[ac].").replace("_", "").replace("1", "").replace("2", "").replace("3", "").replace("4", "")
#     sequence_helm = "".join(sequence)

#     sequence_helm = ''.join([c + '.' if c.isupper() else c for i, c in enumerate(sequence_helm)])
#     sequence_helm = sequence_helm.rstrip('.')

#     sequence_helm = f"{polymer_id}{{{sequence_helm}}}$$$$"

#     return sequence_helm


def get_features(peptides_list_smiles):

    print("in get_features")
    print(peptides_list_smiles)

    # Sample sequences to optimize the calculation of nodes and edges features.
    # sequence_list = [
    # "WNSLKIDNLDA",
    # "RIPVMMNWYW",
    # 'PQPPVEEEDEHFDDTVVCLDTYNCDLHFK',
    # "SCRYSQRPSFYRWELYFNGRMWCP",
    # "MNQKHSSDFVVIKAVEDGVNVIGLTRGTDTKFHHSEKLDKGEVIIAQFTEHTSAIKVRGEALIQTAYGEMKSEKK",
    # "VLSIVACSSGCGSGKTAASCVATCGNKCFTNVGSLC",
    # "MKHFLTYLSTAPVLAAIWMTITAGILIEFNRFYPDLLFHPL",
    # "GILGKLWEGFKSIV",
    # "FNQWTTWCYHHMVPYCDYCHFKR",
    # "GLLALLGELAEHLGSKI",
    # "GCKKYRRFRWKFKGKLWLWG",
    # "EIEKFDKSKLK",
    # "GGTIFDCGETCFLGTCYTPGCSCGNYGFCYGTN",
    # "MKVLVLITLAVLGAMFVWTSAAELEERGSDQRDSPAWVKSMERIFQSEERACREWLGGCSKDADCCAHLECRKKWPYHCVWDWTVRK",
    # "LKMLGMLFHNIRNILKTV",
    # "WRPGRWWRPGRWWRPGRWWRPGRW",
    # "GLWQIFSSKEEGKDNSQQKSKGDQAKEL",
    # "RWMAWPTHKERNWYMTW",
    # "HRILMRARQMMT",
    # "RRSRFGRFFKKVRKQLGRVLRHSRITVGGRMRF",
    # "ACDEFGHIKLMNPQRSTVWY",
    # "HRKIFLWAMPCNVGSQYDET"
    # ]
    # sequence_list = ['DCDPTTGETDDEGYEDEYVLEDLEVTVADHIQK', 'SSSQDSEVSTVVSNSSGETLGADSDLSSNAGDGPGGEGSVHLASSR']
    # peptides_list_smiles = ['N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CS)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N1[C@@]([H])(CCC1)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)NCC(=O)N[C@@]([H])(Cc1ccc(O)cc1)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(Cc1ccc(O)cc1)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC1=CN=C-N1)C(=O)N[C@@]([H])([C@]([H])(CC)C)C(=O)N[C@@]([H])(CCC(=O)N)C(=O)N[C@@]([H])(CCCCN)C(=O)O','N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CCC(=O)N)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)N)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)N[C@@]([H])([C@]([H])(O)C)C(=O)N[C@@]([H])(CC(C)C)C(=O)NCC(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)O)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CC(=O)N)C(=O)N[C@@]([H])(C)C(=O)NCC(=O)N[C@@]([H])(CC(=O)O)C(=O)NCC(=O)N1[C@@]([H])(CCC1)C(=O)NCC(=O)NCC(=O)N[C@@]([H])(CCC(=O)O)C(=O)NCC(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(C(C)C)C(=O)N[C@@]([H])(CC1=CN=C-N1)C(=O)N[C@@]([H])(CC(C)C)C(=O)N[C@@]([H])(C)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])(CO)C(=O)N[C@@]([H])']
    # peptides_list_helm = ['PEPTIDE1{D.C.D.P.T.T.G.E.T.D.D.E.G.Y.E.D.E.Y.V.L.E.D.L.E.V.T.V.A.D.H.I.Q.K}$$$$V2.0','PEPTIDE1{S.S.S.Q.D.S.E.V.S.T.V.V.S.N.S.S.G.E.T.L.G.A.D.S.D.L.S.S.N.A.G.D.G.P.G.G.E.G.S.V.H.L.A.S.S.[[CH][NH]]}$$$$V2.0']

    # for i, peptide in enumerate(sequence_list):
    # peptide = get_sequence(peptide)
    # To use Helm notation and RdKit for nodes and bonds features
    # polymer_type = "PEPTIDE"  # Tipo de polímero (en este caso, PEPTIDE)
    # polymer_id = f"{polymer_type}{i + 1}"
    # simple_polymer_helm = peptide_to_helm(peptide, polymer_id)
    # peptides_list_helm.append(simple_polymer_helm) #create the list of peptides in Helm notation

    # nodes
    atomic_number = []
    aromaticity = []
    num_bonds = []
    bonded_hydrogens = []
    hybridization = []
    implicit_valence = []

    # edges
    bond_type = []
    in_ring = []
    conjugated = []
    bond_aromatic = []
    valence_contribution_i = []
    valence_contribution_f = []

    # for helm in peptides_list_helm:
    # molecule = Chem.MolFromHELM(helm)
    for smiles in peptides_list_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        atomic_number.extend([atom.GetAtomicNum() for atom in molecule.GetAtoms()])
        aromaticity.extend([int(atom.GetIsAromatic()) for atom in molecule.GetAtoms()])
        num_bonds.extend([atom.GetDegree() for atom in molecule.GetAtoms()])
        bonded_hydrogens.extend([atom.GetTotalNumHs() for atom in molecule.GetAtoms()])
        hybridization.extend(
            [atom.GetHybridization().real for atom in molecule.GetAtoms()]
        )
        implicit_valence.extend(
            [atom.GetImplicitValence() for atom in molecule.GetAtoms()]
        )

        for bond in molecule.GetBonds():
            bond_type.extend([bond.GetBondTypeAsDouble()])
            in_ring.extend([int(bond.IsInRing())])
            conjugated.extend([int(bond.GetIsConjugated())])
            bond_aromatic.extend([int(bond.GetIsAromatic())])
            valence_contribution_i.extend(
                [int(bond.GetValenceContrib(bond.GetBeginAtom()))]
            )
            valence_contribution_f.extend(
                [int(bond.GetValenceContrib(bond.GetEndAtom()))]
            )

    # nodes
    set_atomic = list(set(atomic_number))
    codificador_atomic = OneHotEncoder()
    codificador_atomic.fit(np.array(set_atomic).reshape(-1, 1))

    set_aromatic = list(set(aromaticity))
    codificador_aromatic = OneHotEncoder()
    codificador_aromatic.fit(np.array(set_aromatic).reshape(-1, 1))

    set_bonds = list(set(num_bonds))
    codificador_bonds = OneHotEncoder()
    codificador_bonds.fit(np.array(set_bonds).reshape(-1, 1))

    set_hydrogen = list(set(bonded_hydrogens))
    codificador_hydrogen = OneHotEncoder()
    codificador_hydrogen.fit(np.array(set_hydrogen).reshape(-1, 1))

    set_hybrid = list(set(hybridization))
    codificador_hybrid = OneHotEncoder()
    codificador_hybrid.fit(np.array(set_hybrid).reshape(-1, 1))

    set_implicit_valence = list(set(implicit_valence))
    codificador_implicit_valence = OneHotEncoder()
    codificador_implicit_valence.fit(np.array(set_implicit_valence).reshape(-1, 1))

    # edges
    set_bond_type = list(set(bond_type))
    codificador_bond_type = OneHotEncoder()
    codificador_bond_type.fit(np.array(set_bond_type).reshape(-1, 1))

    set_in_ring = list(set(in_ring))
    codificador_in_ring = OneHotEncoder()
    codificador_in_ring.fit(np.array(set_in_ring).reshape(-1, 1))

    set_conjugated = list(set(conjugated))
    codificador_conjugated = OneHotEncoder()
    codificador_conjugated.fit(np.array(set_conjugated).reshape(-1, 1))

    set_aromatic_bond = list(set(bond_aromatic))
    codificador_aromatic_bond = OneHotEncoder()
    codificador_aromatic_bond.fit(np.array(set_aromatic_bond).reshape(-1, 1))

    set_valence_contribution_i = list(set(valence_contribution_i))
    codificador_valence_contribution_i = OneHotEncoder()
    codificador_valence_contribution_i.fit(
        np.array(set_valence_contribution_i).reshape(-1, 1)
    )

    set_valence_contribution_f = list(set(valence_contribution_f))
    codificador_valence_contribution_f = OneHotEncoder()
    codificador_valence_contribution_f.fit(
        np.array(set_valence_contribution_f).reshape(-1, 1)
    )

    node_features_dict = defaultdict(list)
    edge_features_dict = defaultdict(list)

    for atom, aromatic, bonds, hydrogen, hybrid, impli_vale in zip(
        atomic_number,
        aromaticity,
        num_bonds,
        bonded_hydrogens,
        hybridization,
        implicit_valence,
    ):

        node_key_features_combined = (
            f"{atom}_{aromatic}_{bonds}_{hydrogen}_{hybrid}_{impli_vale}"
        )

        atomic_feature = codificador_atomic.transform([[atom]]).toarray()[0]
        aromatic_feature = codificador_aromatic.transform([[aromatic]]).toarray()[0]
        bonds_feature = codificador_bonds.transform([[bonds]]).toarray()[0]
        hydrogen_feature = codificador_hydrogen.transform([[hydrogen]]).toarray()[0]
        hybrid_feature = codificador_hybrid.transform([[hybrid]]).toarray()[0]
        impli_vale_feature = codificador_implicit_valence.transform(
            [[impli_vale]]
        ).toarray()[0]

        feature_node = np.concatenate(
            (
                atomic_feature,
                aromatic_feature,
                bonds_feature,
                hydrogen_feature,
                hybrid_feature,
                impli_vale_feature,
            )
        )
        node_features_dict[node_key_features_combined] = feature_node

    for bond, ring, conjugat, aroma, valence_i, valence_f in zip(
        bond_type,
        in_ring,
        conjugated,
        bond_aromatic,
        valence_contribution_i,
        valence_contribution_f,
    ):
        edge_key_features_combined = f"{bond:.1f}_{ring:.1f}_{conjugat:.1f}_{aroma:.1f}_{valence_i:.1f}_{valence_f:.1f}"

        bond_feature = codificador_bond_type.transform([[bond]]).toarray()[0]
        ring_feature = codificador_in_ring.transform([[ring]]).toarray()[0]
        conjugated_feature = codificador_conjugated.transform([[conjugat]]).toarray()[0]
        aroma_feature = codificador_aromatic_bond.transform([[aroma]]).toarray()[0]
        valence_feature_i = codificador_valence_contribution_i.transform(
            [[valence_i]]
        ).toarray()[0]
        valence_feature_f = codificador_valence_contribution_f.transform(
            [[valence_f]]
        ).toarray()[0]

        feature_edge = np.concatenate(
            (
                bond_feature,
                ring_feature,
                conjugated_feature,
                aroma_feature,
                valence_feature_i,
                valence_feature_f,
            )
        )
        edge_features_dict[edge_key_features_combined] = feature_edge

    print("finish get_features")
    return node_features_dict, edge_features_dict


# Getting the edges to the molecule
def get_edge_indices(molecule):
    edges_peptidic = []
    for bond in molecule.GetBonds():
        edges_peptidic.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))

    graph_edges = [[x[0] for x in edges_peptidic], [x[1] for x in edges_peptidic]]

    return torch.tensor(graph_edges, dtype=torch.long), edges_peptidic


# Getting the edges of the peptidic bonds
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
        # print(atom1.GetAtomicNum(), atom2.GetAtomicNum())

        if not (
            atomic_num1 == 6  # C
            and atomic_num2 == 7  # N
            and 8 in neighbors_1_list  # O is neighbor of C
            and hibrid_1 == "SP2"
            and hibrid_2 == "SP2"
            and hidrog_1 == 0  # C
            and (hidrog_2 == 1 or hidrog_2 == 0)  # N  # N in Proline
            and conjugated == "True"
            and bond_type == "SINGLE"
        ):  # ROC---NHR
            if not (
                atomic_num1 == 7  # N
                and atomic_num2 == 6  # C
                and 8 in neighbors_2_list  # O is neighbor of C
                and hibrid_1 == "SP2"
                and hibrid_2 == "SP2"
                and (hidrog_2 == 1 or hidrog_2 == 0)  # N  # N in Proline
                and hidrog_2 == 0  # C
                and conjugated == "True"
                and bond_type == "SINGLE"
            ):
                edges_nonpeptidic.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))

    return edges_nonpeptidic


# Getting the label of the atoms based on the aminoacids e.g: ABC --> [1,1,1,2,2,2,2,2,3,3,3,3,3,3,3]
def get_label_aminoacid_atoms(edges_peptidic, edges_nonpeptidic, molecule):
    """
    Labels atoms in a molecule based on the provided peptide and non-peptide edges.

    This function identifies the unique bonds between peptide and non-peptide components
    using symmetric difference set operations. It then fragments the molecule at these
    unique bonds and assigns an index to each atom based on the fragment it belongs to.

    Parameters:
        edges_peptidic (list of tuples): A list of tuples representing edges in peptide components.
        edges_nonpeptidic (list of tuples): A list of tuples representing edges in non-peptide components.
        molecule (rdkit.Chem.Mol): The RDKit molecule representation to be processed.

    Returns:
        torch.Tensor: A tensor containing the fragment indices for each atom in the molecule,
        indicating which fragment each atom belongs to.
    """
    set_with = set(edges_peptidic)
    set_witout = set(edges_nonpeptidic)
    tuplas_diferentes = list(set_with.symmetric_difference(set_witout))
    # lista_atoms = [elemento for tupla in tuplas_diferentes for elemento in tupla]

    break_idx = []
    for tupla in tuplas_diferentes:
        atom_1, atom_2 = tupla
        bond = molecule.GetBondBetweenAtoms(atom_1, atom_2)
        break_idx.append(bond.GetIdx())

    mol_f = Chem.FragmentOnBonds(molecule, break_idx, addDummies=False)
    fragmentos = list(Chem.GetMolFrags(mol_f, asMols=True))
    peptide_idx = np.empty(0)

    for i, fragme in enumerate(fragmentos):
        atoms_in_fragme = fragme.GetNumAtoms()
        idx_vector = np.ones(atoms_in_fragme) * (i)
        peptide_idx = np.concatenate((peptide_idx, idx_vector))

    return torch.tensor(peptide_idx.tolist(), dtype=torch.long)


# Aminoacids Features
# def get_aminoacids_2(peptide):
#     """
#     This function processes a peptide sequence by performing several string manipulations:
#     The function returns a list of amino acids or sequence components, preserving the intended structure of the peptide.
#     Args:
#     peptide (str): The input peptide sequence.

#     Returns:
#     list: A list of processed amino acids or modifications.
#     """
#     sequence = peptide.replace("(ac)", "[ac]*").replace("_", "").replace("1", "").replace("2", "").replace("3", "").replace("4", "")
#     sequence_helm = "".join(sequence)

#     sequence_helm = ''.join([c + '.' if c.isupper() else c for c in sequence_helm])
#     sequence_helm = sequence_helm.rstrip('.')

#     # Crear una lista a partir de la cadena resultante separada por puntos
#     sequence_list = sequence_helm.split('.')

#     # Reemplazar "_" por "." en cada elemento de la lista
#     sequence_list = [elem.replace('*', '.') for elem in sequence_list]

#     return sequence_list

# def get_aminoacids_2(helm_notation):
#     """
#     modify this function for getting the monomer list
#     """
#     peptide_match = re.search(r'PEPTIDE1\{([^}]+)\}', helm_notation)
#     if not peptide_match:
#         return []

#     peptide_sequence = peptide_match.group(1)

#     # Split by dots and extract monomer names
#     monomers = []
#     parts = peptide_sequence.split('.')

#     for part in parts:
#         part = part.strip()
#         if not part:
#             continue

#         # Remove brackets if present
#         if part.startswith('[') and part.endswith(']'):
#             monomer_name = part[1:-1]
#         else:
#             monomer_name = part

#         # Skip terminal modifications and other non-amino acid monomers
#         skip_monomers = {'ClAc', 'NH2'}  # Add more as needed

#         if monomer_name not in skip_monomers:
#             monomers.append(monomer_name)

#     return monomers


# def get_aminoacids_ft_dict(peptides_list_helm):
#     """
#     modify this function for getting the dictionary of monomers
#     """
#     # Step 1: Extract all unique monomers from all HELM peptides
#     all_monomers = set()

#     for helm_peptide in peptides_list_helm:
#         monomers = get_aminoacids_2(helm_peptide)
#         all_monomers.update(monomers)

#     print(f"Found {len(all_monomers)} unique monomers: {sorted(all_monomers)}")

#     # Step 2: Get monomer data and SMILES for each unique monomer
#     monomer_smiles_dict = {}

#     for monomer in all_monomers:
#         monomer_data = request_monomer_by_id(monomer)
#         if monomer_data:
#             monomer_smiles_dict[monomer] = monomer_data['Complete_SMILES']
#         else:
#             print(f"Warning: Could not retrieve SMILES for monomer {monomer}")

#     # Step 3: Generate molecular descriptors
#     if not monomer_smiles_dict:
#         print("No valid monomers found with SMILES data")
#         return {}

#     # Create calculator for molecular descriptors
#     calc = Calculator(descriptors, ignore_3D=True)

#     # Convert SMILES to RDKit molecules
#     mol_list = []
#     valid_monomers = []

#     for monomer in monomer_smiles_dict:
#         print(f"Processing monomer: {monomer}")
#         smi = monomer_smiles_dict[monomer]
#         mol = Chem.MolFromSmiles(smi)

#         if mol is not None:
#             mol_list.append(mol)
#             valid_monomers.append(monomer)
#         else:
#             print(f"Warning: Could not create molecule from SMILES for {monomer}: {smi}")

#     if not mol_list:
#         print("No valid molecules could be created")
#         return {}

#     # Calculate descriptors
#     print("Calculating molecular descriptors...")
#     df = calc.pandas(mol_list)

#     # Extract first 8 descriptors for each monomer
#     monomer_feature_dict = {}
#     for i, monomer in enumerate(valid_monomers):
#         descriptors_list = df.iloc[i].to_list()[:8]
#         # Handle NaN values by replacing with 0
#         descriptors_list = [0.0 if pd.isna(x) else float(x) for x in descriptors_list]
#         monomer_feature_dict[monomer] = descriptors_list

#     print(f"Successfully generated descriptors for {len(monomer_feature_dict)} monomers")

#     return monomer_feature_dict


def parse_helm_to_dict(helm_string):
    """
    Parse HELM notation string into a dictionary with chains, monomers, and connectivity.

    Args:
        helm_string (str): HELM notation string

    Returns:
        dict: Dictionary with 'chains', 'monomers', and 'connectivity' keys
    """
    # Split the HELM string into main sections
    parts = helm_string.split("$")
    chain_section = parts[0]
    connectivity_section = parts[1] if len(parts) > 1 else ""

    # Initialize result dictionary
    result = {"chains": [], "monomers": {}, "connectivity": {}}

    # Parse chains and monomers
    chains = chain_section.split("|")
    global_index = 0
    chain_start_indices = {}

    for chain in chains:
        if not chain.strip():
            continue

        # Extract chain name and monomers
        chain_parts = chain.split("{")
        chain_name = chain_parts[0]

        if len(chain_parts) < 2:
            continue

        # Extract monomers from the bracket notation
        monomer_section = chain_parts[1].rstrip("}")

        # Parse monomers - split by dots first
        monomers = []
        monomer_parts = monomer_section.split(".")

        for part in monomer_parts:
            part = part.strip()
            if not part:
                continue

            # If it's in brackets, remove them
            if part.startswith("[") and part.endswith("]"):
                monomers.append(part[1:-1])
            else:
                # It's a single amino acid like 'D', 'I', 'G'
                monomers.append(part)

        # Store chain info
        result["chains"].append(chain_name)
        result["monomers"][chain_name] = monomers
        chain_start_indices[chain_name] = global_index

        # For PEPTIDE chains, skip the last monomer ([NH2]) in indexing
        if chain_name.startswith("PEPTIDE") and monomers and monomers[-1] == "NH2":
            global_index += len(monomers) - 1
        else:
            global_index += len(monomers)

    # Parse connectivity
    if connectivity_section:
        connections = connectivity_section.split("|")

        for connection in connections:
            if not connection.strip():
                continue

            # Parse connection format: CHAIN1,CHAIN2,pos1:type1-pos2:type2
            conn_parts = connection.split(",")
            if len(conn_parts) >= 3:
                chain1 = conn_parts[0]
                chain2 = conn_parts[1]
                position_info = conn_parts[2]

                # Parse position info: pos1:type1-pos2:type2
                if "-" in position_info:
                    pos_parts = position_info.split("-")
                    pos1_info = pos_parts[0].split(":")
                    pos2_info = pos_parts[1].split(":")

                    pos1 = int(pos1_info[0]) - 1  # Convert to 0-based indexing
                    pos2 = int(pos2_info[0]) - 1  # Convert to 0-based indexing

                    # Calculate global indices
                    global_pos1 = chain_start_indices[chain1] + pos1
                    global_pos2 = chain_start_indices[chain2] + pos2

                    # Create connectivity key
                    conn_key = f"{chain1}_{chain2}"
                    result["connectivity"][conn_key] = (global_pos1, global_pos2)

    return result


def is_valid_smiles(smiles_string: str) -> bool:
    """Check if a string is a valid SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles_string)
        return mol is not None
    except:
        return False


def get_aminoacids_ft_dict(peptides_list_helm: List[str]) -> Dict:
    """
    Process a list of HELM notations to extract monomers, get SMILES, and calculate features.

    Args:
        peptides_list_helm: List of HELM notation strings

    Returns:
        Dictionary with monomer data including SMILES and molecular features
    """
    # Step 1: Extract all unique monomers from HELM notations
    print("Extracting unique monomers from HELM notations...")
    unique_monomers = set()

    for helm in peptides_list_helm:
        try:
            parsed = parse_helm_to_dict(helm)
            for chain_name, monomers in parsed["monomers"].items():
                unique_monomers.update(monomers)
        except Exception as e:
            print(f"Error parsing HELM notation.")
    print(unique_monomers)
    print(f"Found {len(unique_monomers)} unique monomers")

    # Step 2: Get SMILES for each monomer
    print("\nRetrieving SMILES for monomers...")
    monomer_smiles_dict = {}
    failed_monomers = []

    for monomer in unique_monomers:
        print(f"Processing monomer: {monomer}")

        # First try to get from API
        monomer_data = request_monomer_by_id(monomer)

        if monomer_data and "smiles" in monomer_data:
            monomer_smiles_dict[monomer] = monomer_data["Complete_SMILES"]
            print(f"  Got SMILES from API: {monomer_data['Complete_SMILES']}")
        else:
            # Clean the monomer by removing attachment points
            cleaned_monomer = re.sub(r"\[R\d+\]", "", monomer)
            print(f"  Cleaned monomer: {monomer} -> {cleaned_monomer}")

            # Check if the cleaned monomer is a valid SMILES
            if cleaned_monomer and is_valid_smiles(cleaned_monomer):
                monomer_smiles_dict[monomer] = cleaned_monomer
                print(f"  Using cleaned monomer as SMILES: {cleaned_monomer}")
            else:
                # Also try the original monomer in case it's already a valid SMILES
                if is_valid_smiles(monomer):
                    monomer_smiles_dict[monomer] = monomer
                    print(f"  Using original monomer as SMILES: {monomer}")
                else:
                    failed_monomers.append(monomer)
                    print(f"  Failed to get SMILES for: {monomer}")

    print(f"\nSuccessfully got SMILES for {len(monomer_smiles_dict)} monomers")
    if failed_monomers:
        print(f"Failed monomers: {failed_monomers}")

    # Step 3: Calculate molecular features
    print("\nCalculating molecular features...")

    # Create calculator for molecular descriptors (first 8 descriptors)
    calc = Calculator(descriptors, ignore_3D=True)

    # Convert SMILES to RDKit molecules
    mol_list = []
    valid_monomers = []

    for monomer in monomer_smiles_dict:
        print(f"Processing monomer: {monomer}")
        smi = monomer_smiles_dict[monomer]
        mol = Chem.MolFromSmiles(smi)

        if mol is not None:
            mol_list.append(mol)
            valid_monomers.append(monomer)
        else:
            print(
                f"Warning: Could not create molecule from SMILES for {monomer}: {smi}"
            )

    if not mol_list:
        print("No valid molecules could be created")
        return {}

    # Calculate descriptors
    print("Calculating molecular descriptors...")
    df = calc.pandas(mol_list)

    # Step 4: Build final dictionary
    final_dict = {}

    for i, monomer in enumerate(valid_monomers):
        descriptors_list = df.iloc[i].to_list()[:8]
        # Handle NaN values by replacing with 0
        descriptors_list = [0.0 if pd.isna(x) else float(x) for x in descriptors_list]

        final_dict[monomer] = {
            "SMILES": monomer_smiles_dict[monomer],
            "features": descriptors_list,
        }

    print(f"Successfully generated descriptors for {len(final_dict)} monomers")

    # Print summary
    print(f"\nSummary:")
    print(f"Total unique monomers found: {len(unique_monomers)}")
    print(f"Monomers with SMILES: {len(monomer_smiles_dict)}")
    print(f"Monomers with features: {len(final_dict)}")
    print(f"Failed monomers: {len(failed_monomers)}")

    return final_dict


def get_amino_indices(parsed_helm_dict, device):
    """
    Create edge tensor from HELM connectivity information.

    Args:
        parsed_helm_dict: Dictionary from parse_helm_to_dict function

    Returns:
        torch.Tensor: Edge tensor of shape [2, num_edges] for undirected graph
    """
    # Step 1: Calculate total number of monomers
    total_monomers = 0
    for chain_name in parsed_helm_dict["chains"]:
        monomers = parsed_helm_dict["monomers"][chain_name]
        # For PEPTIDE chains, skip the last monomer ([NH2]) in counting
        if chain_name.startswith("PEPTIDE") and monomers and monomers[-1] == "NH2":
            total_monomers += len(monomers) - 1
        else:
            total_monomers += len(monomers)

    print(f"Total monomers: {total_monomers}")

    # Step 2: Create linear connections (like your method)
    edges = []
    for i in range(total_monomers - 1):
        edges.append((i, i + 1))

    print(f"Linear edges: {edges}")

    # Step 3: Add connectivity edges from HELM notation
    connectivity_edges = []
    for conn_key, (pos1, pos2) in parsed_helm_dict["connectivity"].items():
        connectivity_edges.append((pos1, pos2))
        print(f"Connectivity edge: {conn_key} -> ({pos1}, {pos2})")

    # Combine all edges
    all_edges = edges + connectivity_edges
    print(f"All directed edges: {all_edges}")

    # Step 4: Create undirected graph by adding reverse edges
    undirected_edges = []
    for edge in all_edges:
        undirected_edges.append(edge)  # Original direction
        undirected_edges.append((edge[1], edge[0]))  # Reverse direction

    print(f"Undirected edges: {undirected_edges}")

    # Step 5: Convert to tensor format (same as your method)
    if undirected_edges:
        graph_edges = [
            [x[0] for x in undirected_edges],
            [x[1] for x in undirected_edges],
        ]
        edge_tensor = torch.tensor(graph_edges, dtype=torch.long, device=device)
    else:
        # Empty graph case
        edge_tensor = torch.empty((2, 0), dtype=torch.long, device=device)

    print(f"Edge tensor shape: {edge_tensor.shape}")
    print(f"Edge tensor:\n{edge_tensor}")

    return edge_tensor


# peptides_list_helm = ['PEPTIDE1{D.C.D.P.T.T.G.E.T.D.D.E.G.Y.E.D.E.Y.V.L.E.D.L.E.V.T.V.A.D.H.I.Q.K}$$$$V2.0','PEPTIDE1{S.S.S.Q.D.S.E.V.S.T.V.V.S.N.S.S.G.E.T.L.G.A.D.S.D.L.S.S.N.A.G.D.G.P.G.G.E.G.S.V.H.L.A.S.S.[[CH][NH]]}$$$$V2.0']
# Returns molecule from an aminoacid
# def get_molecule(amino):
#     polymer_id = "PEPTIDE1"
#     helm_notation = peptide_to_helm(amino, polymer_id)
#     molecule = Chem.MolFromHELM(helm_notation)

#     return molecule

# BLOSUM
# def get_sequence(peptide):
#     sequence = peptide.replace("(ac)", "[ac].").replace("_", "").replace("1", "").replace("2", "").replace("3", "").replace("4", "")

#     return sequence

# def construir_matriz_caracteristicas(sequence):
#     secuencia = get_sequence(sequence)
#     blosum62 = substitution_matrices.load("BLOSUM62")
#     num_aminoacidos = len(blosum62.alphabet)
#     longitud_secuencia = len(secuencia)

#     matriz_caracteristicas = np.zeros((num_aminoacidos, longitud_secuencia))

#     for i in range(longitud_secuencia):
#         for j, aminoacido in enumerate(blosum62.alphabet[:num_aminoacidos]):
#             puntuacion = blosum62[secuencia[i], aminoacido]
#             matriz_caracteristicas[j, i] = puntuacion

#     return matriz_caracteristicas.T
