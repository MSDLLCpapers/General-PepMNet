"""
Modified PepMNet data.py for general peptide dataset
"""
import pandas as pd
import os
import torch
from torch_geometric.data import InMemoryDataset

from src.general_utils import sequences_geodata_general, get_features
from src.device import device_info

#---------------------------------------(Training, Validation, Testing) with target values ---------------------------------------
class GeneralGeoDatasetBase(InMemoryDataset):
    def __init__(self, root, raw_name, property_name,
                 transform=None, pre_transform=None, **kwargs):
        """
        Args:
            root: Root directory for processed data
            raw_name: Path to CSV file (HELMGPT_prior_data_processed.csv)
            property_name: Which property to predict ('permeability', 'kras_kd', or 'LogP')
        """
        self.filename = raw_name
        self.property_name = property_name

        # Load the CSV data
        self.df = pd.read_csv(self.filename)

        # Extract Peptide_ID, SMILES and target property
        self.peptide_ids = self.df['Peptide_ID'].values
        self.targets = self.df[property_name].values
        self.smiles = self.df['cano_smi'].values

        print(f"Loaded {len(self.df)} peptides for {property_name} prediction")

        super(GeneralGeoDatasetBase, self).__init__(
            root=os.path.join(root, f'{property_name}_processed'),
            transform=transform,
            pre_transform=pre_transform,
            **kwargs
        )
        
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.data, self.slices = torch.load(self.processed_paths[0], map_location=device)

    def process(self):
        data_list = []

        # Extract all SMILES from the dataset for comprehensive feature extraction
        all_smiles = self.smiles.tolist()

        # Pre-compute graph feature dictionary using all SMILES from dataset
        print("Computing node and edge feature dictionaries from all SMILES...")
        node_features_dict, edge_features_dict = get_features(smiles_list=all_smiles)

        device_info_instance = device_info()
        device = device_info_instance.device

        # Process all peptides
        num_to_process = len(self.peptide_ids)
        print(f"Processing all {num_to_process} peptides...")

        # Process each peptide
        for idx, (smiles, peptide_id, target) in enumerate(zip(
            self.smiles,
            self.peptide_ids,
            self.targets
        )):
            # print(f"\n{'#'*80}")
            # print(f"Processing peptide {idx+1}/{num_to_process}")
            # print(f"{'#'*80}")

            try:
                # Build graph representation (SMILES-based only, no aminoacid info needed)
                data = sequences_geodata_general(
                    cc=idx,
                    smiles=smiles,
                    peptide_id=peptide_id,
                    y=target,
                    node_ft_dict=node_features_dict,
                    edge_ft_dict=edge_features_dict,
                    device=device
                )

                data_list.append(data)

            except Exception as e:
                print(f"Error processing peptide {peptide_id} (index {idx}): {str(e)}")
                continue

        print(f"Successfully processed {len(data_list)} peptides")

        # Save processed data
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class GeneralGeoDataset(GeneralGeoDatasetBase):
    def __init__(self, root, raw_name, property_name,
                 transform=None, pre_transform=None, **kwargs):
        super(GeneralGeoDataset, self).__init__(
            root=root,
            raw_name=raw_name,
            property_name=property_name,
            transform=transform,
            pre_transform=pre_transform,
            **kwargs
        )

    def processed_file_names(self):
        return [f'{self.property_name}_data.pt']
