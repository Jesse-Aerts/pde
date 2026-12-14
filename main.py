import time
import cahn_hilliard as ch
import allen_cahn as ac
import cahn_hilliard_BDF2 as ch2
from plot2 import plot2d, plot3d, animation, plot_errors, plot_energies, plot_combined_energies, plot_modified_energies
import matplotlib.pyplot as plt




iterations, errors, energies, modified_energies = ch2.cahn_hilliard(
        type_of_linearisation="L",              
        nb_of_spatial_steps=300,                                   
        nb_of_time_steps=5,   
        final_time=0.0005, 
        eps=0.01,
        ic = "random",
        error_threshold= 10**(-6)
    )


plot_errors(iterations, errors, list(range(0,6,1)))

plot_energies(iterations, energies, list(range(0,6,1)))

plot_modified_energies(iterations, modified_energies, list(range(1,6,1)))



