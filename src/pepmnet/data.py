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

import pandas as pd
import os
import torch
from torch_geometric.data import InMemoryDataset

from src.utils import sequences_geodata_1, get_features, get_aminoacids_ft_dict
from src.device import device_info
from src.aminoacids_features import get_aminoacid_features


# ---------------------------------------(Training, Validation, Testing) with target values ---------------------------------------
class GeoDatasetBase_1(InMemoryDataset):
    def __init__(
        self,
        root,
        raw_name,
        index_x_smiles,
        index_x_helm,
        index_y,
        has_targets,
        transform=None,
        pre_transform=None,
        **kwargs,
    ):
        self.filename = raw_name  # La ruta completa ya se proporciona

        self.df = pd.read_csv(self.filename)
        self.x_smiles = self.df[self.df.columns[index_x_smiles]].values
        self.x_helm = self.df[self.df.columns[index_x_helm]].values
        self.has_targets = has_targets

        if has_targets:
            self.y = self.df[self.df.columns[index_y]].values
        else:
            self.y = None

        # self.df_samples = pd.read_csv('data/RT/sample_sequences.csv', header=None)  # 'header=0' es opcional si ya hay un encabezado
        # self.samples = self.df_samples.iloc[:, index_x].values

        super(GeoDatasetBase_1, self).__init__(
            root=os.path.join(root, f'{raw_name.split(".")[0]}_processed'),
            transform=transform,
            pre_transform=pre_transform,
            **kwargs,
        )
        # self.data, self.slices = torch.load(self.processed_paths[0], map_location= 'cuda:0' if torch.cuda.is_available() else 'cpu')
        ### Comment out this for using the process function
        print("Song Data.py finish GeoDatasetBase_1")

    def process(self):
        print("Song Data.py In process")
        data_list = []
        cc = 0

        node_features_dict, edge_features_dict = get_features(
            peptides_list_smiles=self.x_smiles
        )
        print("in data.py node_features_dict:", node_features_dict)
        print("in data.py edge_features_dict:", edge_features_dict)
        aminoacids_ft_dict = get_aminoacids_ft_dict(peptides_list_helm=self.x_helm)
        print("in data.py aminoacids_ft_dict:", aminoacids_ft_dict)

        device_info_instance = device_info()
        device = device_info_instance.device

        if self.has_targets:
            for i, (x_smiles, x_helm, y) in enumerate(
                zip(self.x_smiles, self.x_helm, self.y)
            ):
                data_list.append(
                    sequences_geodata_1(
                        cc=cc,
                        smiles=x_smiles,
                        helm=x_helm,
                        y=y,
                        aminoacids_ft_dict=aminoacids_ft_dict,
                        node_ft_dict=node_features_dict,
                        edge_ft_dict=edge_features_dict,
                        device=device,
                        has_targets=self.has_targets,
                    )
                )

                cc += 1
        # else:
        #     for cc, x in enumerate(self.x):
        #         data_list.append(sequences_geodata_1(   cc=cc,
        #                                                 sequence=x,
        #                                                 y=self.y,
        #                                                 aminoacids_ft_dict=aminoacids_ft_dict,
        #                                                 node_ft_dict=node_features_dict,
        #                                                 edge_ft_dict=edge_features_dict,
        #                                                 device=device,
        #                                                 has_targets= self.has_targets
        #                                                 )
        #                         )
        #     cc += 1

        data, slices = self.collate(data_list)
        # torch.save((data, slices), self.processed_paths[0])
        #### remeber to save pt file later
        print("Song Data.py Finish process")


class GeoDataset_1(GeoDatasetBase_1):
    def __init__(
        self,
        root,
        raw_name,
        index_x_smiles,
        index_x_helm,
        index_y,
        has_targets,
        transform=None,
        pre_transform=None,
        **kwargs,
    ):
        super(GeoDataset_1, self).__init__(
            root=root,
            raw_name=raw_name,
            index_x_smiles=index_x_smiles,
            index_x_helm=index_x_helm,
            index_y=index_y,
            has_targets=has_targets,
            transform=transform,
            pre_transform=pre_transform,
            **kwargs,
        )

    def processed_file_names(self):
        # print("in processed_file_names")
        #### this is for loading the training .pt file
        return [f"{os.path.splitext(os.path.basename(self.filename))[0]}.pt"]
