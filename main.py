import time
#import cahn_hilliard2 as ch
import cahn_hilliard1d_v2 as ch
import allen_cahn2 as ac
import cahn_hilliard_BDF2 as ch2
from plot2 import plot2d, plot3d, animation, plot_errors, plot_energies, plot_combined_energies, plot_modified_energies
import matplotlib.pyplot as plt




iterations, errors, energies, modified_energies = ch.cahn_hilliard_1d(
        type_of_linearisation="hybrid",              
        nb_of_spatial_steps=600,                                   
        nb_of_time_steps=5,   
        final_time=5*1e-4, 
        eps=1e-2,
        ic = "random",
        error_threshold= 1e-6
    )


plot_errors(iterations, errors, timesteps=list(range(0, 6, 1)), method = "hybrid")
plot_energies(iterations, energies, timesteps=list(range(0, 6, 1)), y_percentiles=None)
plot_modified_energies(iterations, modified_energies, energies=energies, timesteps=list(range(0, 6, 1)))

"""
animation()
"""