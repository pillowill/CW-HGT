# -*- coding: utf-8 -*-
"""
@Time ： 2024/5/12 17:08
@Auth ： He Yu
@File ：rna_cgrna_sim.py
@IDE ：PyCharm
@Function ：Function of the script
"""
import pandas as pd
import numpy as np
from tqdm import tqdm

from CGRepresentation import CGR


def cal_cgrna_sim(nc_info, grid_size=2**3, outer_representation=np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]])):
    num_nc = len(nc_info)
    gcrna_dim = 3 * grid_size * grid_size  # x, y, z
    gcrna_vec_arr = np.zeros((num_nc, gcrna_dim))
    for i in tqdm(range(num_nc)):
        nc_seq = str(nc_info.iloc[i, 2]).upper().replace('T', 'U').replace("N", "")
        nc_fold = nc_info.iloc[i, 3]
        cgrna_vec = CGR(nc_seq, seq_type="RNA", outer_representation=outer_representation,
                        rna_2structure=nc_fold).grid_representation(grid_size=grid_size).reshape(1, -1)
        gcrna_vec_arr[i, :] = cgrna_vec
    gcrna_sim = np.corrcoef(gcrna_vec_arr)
    return gcrna_vec_arr, gcrna_sim


if __name__ == '__main__':
    outer_representation = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]])
    outer_representation1 = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1], [0, 0]])
    mi_info = pd.read_csv('../mi_info.txt', sep='\t', header=None)
    lnc_info = pd.read_csv('../lnc_info.txt', sep='\t', header=None)
    mi_gcrna_arr, mi_gcrna_sim = cal_cgrna_sim(mi_info, outer_representation=outer_representation1)
    lnc_gcrna_arr, lnc_gcrna_sim = cal_cgrna_sim(lnc_info, outer_representation=outer_representation1)
    # np.savez('./mi/mi_gcrna_sim.npz', mi_gcrna_sim)
    # np.savez('./lnc/lnc_gcrna_sim.npz', lnc_gcrna_sim)
    # np.savez('./mi/mi_gcrna_arr.npz', mi_gcrna_arr)
    # np.savez('./lnc/lnc_gcrna_arr.npz', lnc_gcrna_arr)
