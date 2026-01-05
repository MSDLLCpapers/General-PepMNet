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


import torch


class device_info:
    def __init__(self):
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            self.device_str = "\n ///////// Running on the GPU /////////"
        else:
            self.device = torch.device("cpu")
            self.device_str = "\n //////// Running on the CPU ////////"

    def __str__(self):
        return self.device_str

    def print_device_info(self):
        print("Device: {}".format(self.device))
