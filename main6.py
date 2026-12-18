import time
import pde.cahn_hilliard2 as ch
import allen_cahn as ac
import cahn_hilliard_BDF2 as ch2
from plot2 import plot2d, plot3d, animation, plot_errors, plot_energies, plot_combined_energies, plot_modified_energies
import matplotlib.pyplot as plt




iterations, errors, energies, modified_energies = ac.allen_cahn(
        type_of_linearisation="newton",              
        nb_of_spatial_steps=300,                                   
        nb_of_time_steps=200,   
        final_time=0.05, 
        eps=0.01,
        ic = "random",
        error_threshold= 10**(-6)
    )



plot_errors(iterations, errors, list(range(0,6,1)))

plot_energies(iterations, energies, list(range(0,6,1)))

plot_modified_energies(iterations, modified_energies, list(range(0,6,1)))



