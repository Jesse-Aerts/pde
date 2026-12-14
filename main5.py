import cahn_hilliard_BDF2 as ch
import plot2 as pm  
import numpy as np

# 1. Definieer de waarden voor epsilon die je wilt vergelijken
values = [ 0.5, 0.1, 0.05, 0.01, 0.005]

# Lijsten om de resultaten per eps-waarde op te slaan
all_iterations = []
all_errors = []
all_energies = []
all_modified_energies = []
labels = []

# 2. Lus over de eps-waarden en voer de simulaties uit
for value in values:
    print(f"Simulatie starten voor eps = {value}...")
    
    iterations, errors, energies, modified_energies = ch.cahn_hilliard(
        type_of_linearisation="newton",              
        nb_of_spatial_steps=300,                                   
        nb_of_time_steps=1,   
        final_time=0.0001, 
        eps=value,
        ic = "random",
        error_threshold= 10**(-6)
    )
    
    # Resultaten verzamelen
    all_iterations.append(iterations)
    all_errors.append(errors)
    all_energies.append(energies)
    all_modified_energies.append(modified_energies)
    labels.append(rf"$\epsilon = {value}$")

# 3. Genereer de vergelijkende plots
print("\nPlots genereren...")

# Plot 1: H1-norm error convergentie per eps
pm.plot_errors(
    iterations_per_timestep=all_iterations,
    errors=all_errors,
    timesteps=1,
    labels=labels
)


# Plot 3: Ginzburg-Landau energie E(u) voor de eerste run 
pm.plot_energies(
    iterations_per_timestep=all_iterations[0],
    energies=all_energies[0],
    timesteps=[1]
)

# Plot 4: Aangepaste functionaal J(u) voor de eerste run (
pm.plot_modified_energies(
    iterations_per_timestep=all_iterations[0],
    energies=all_modified_energies[0],
    timesteps=[1]
)
