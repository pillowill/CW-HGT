# -*- coding: utf-8 -*-
"""
@Time ： 2024/5/13 14:05
@Auth ： He Yu
@File ：stress_sem_sim.py
@IDE ：PyCharm
@Function ：Function of the script
"""
import numpy as np

stress_ft_arr = np.load('./stress/stress_vec_array.npz')['arr_0']
stress_sem_sim_arr = np.corrcoef(stress_ft_arr)
np.savez('./stress/stress_sem_sim.npz', {'stress_sem_sim_arr': stress_sem_sim_arr})
