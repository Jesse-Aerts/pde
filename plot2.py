import os
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

# Globale lettergroottes voor alle Matplotlib-grafieken
plt.rcParams.update({
    'axes.labelsize': 18,    # Grootte van x- en y-as labels
    'axes.titlesize': 18,    # Grootte van grafiektitels
    'xtick.labelsize': 16,   # Grootte van de getallen langs de x-as
    'ytick.labelsize': 16,   # Grootte van de getallen langs de y-as
    'legend.fontsize': 16,   # Grootte van de legenda
})

"""
def plot2d(time_step):
    #reader = pv.get_reader("graphs/output_solution.pvd")
    reader = pv.get_reader("outputs-archief/Cahn-Hilliard/S2/graphs/output_solution.pvd")
    reader.set_active_time_value(reader.time_values[time_step])
    grid = reader.read()[0]
    
    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars="c", cmap="coolwarm", clim=[-1, 1])
    plotter.show()

"""
def get_unique_filename(directory, base_name, extension):
    """
    Genereert een unieke bestandsnaam in de opgegeven map.
    Als 'plot2d.png' al bestaat, wordt dit 'plot2d_1.png', 'plot2d_2.png', enz.
    """
    os.makedirs(directory, exist_ok=True)
    filename = f"{base_name}.{extension}"
    filepath = os.path.join(directory, filename)
    
    counter = 1
    while os.path.exists(filepath):
        filename = f"{base_name}_{counter}.{extension}"
        filepath = os.path.join(directory, filename)
        counter += 1
        
    return filepath

def plot2d(file_path, time_step):
    reader = pv.get_reader(file_path)
    reader.set_active_time_value(reader.time_values[time_step])
    grid = reader.read()[0]
    
    # 1. Stel venstergrootte in op verhouding 8:6 (bijv. 800x600 pixels, of 1600x1200 voor hoge resolutie)
    plotter = pv.Plotter(window_size=[800, 600])
    
    plotter.add_mesh(
        grid, 
        scalars="c", 
        cmap="coolwarm", 
        clim=[-1, 1],
        scalar_bar_args={
            "title": "u",
            "title_font_size": 24,
            "label_font_size": 20,
            "width": 0.55,          # Breedte van de balk (55% van het venster, passend bij een vierkant in 8:6)
            "height": 0.05,         # Hoogte van de balk
            "position_x": 0.225,    # Centreert de balk horizontaal: (1.0 - 0.55) / 2 = 0.225
            "position_y": 0.06,     # Afstand vanaf de onderkant
            "fmt": "%.1f",          # Kortere getallen (-1.0 i.p.v. -1.00) zodat ze niet overlappen
        }
    )
    
    plotter.view_xy()
    plotter.enable_parallel_projection()
    
    # 2. Schuif de camera iets omlaag zodat het vierkant boven de kleurenbalk gecentreerd staat
    plotter.camera.focal_point = (
        plotter.camera.focal_point[0],
        plotter.camera.focal_point[1] - 0.08 * (grid.bounds[3] - grid.bounds[2]),
        plotter.camera.focal_point[2]
    )
    
    os.makedirs("outputs", exist_ok=True)
    output_path = os.path.join("outputs", f"plot2d_{time_step}.png")
    
    # Slaat de afbeelding op zodra het venster opent (en toont het venster aan jou)
    plotter.show(screenshot=output_path)

def plot3d(time_step):
    reader = pv.get_reader("graphs/output_solution.pvd")
    reader.set_active_time_value(reader.time_values[time_step])
    grid = reader.read()[0]

    warp_factor = 0.1 
    grid_3d = grid.warp_by_scalar(scalars="u", factor=warp_factor)

    plotter = pv.Plotter()
    plotter.add_text(f"Time Step {time_step} (3D Warp)", font_size=12)
    plotter.add_mesh(grid_3d, scalars="u", cmap="coolwarm", clim=[-1, 1], show_edges=True)
    plotter.camera_position = 'iso'
    plotter.show()


def animation():
    reader = pv.get_reader("graphs/output_solution.pvd")
    plotter = pv.Plotter(off_screen=True)

    reader.set_active_time_value(reader.time_values[0])
    grid = reader.read()[0]
    plotter.add_mesh(grid, scalars="c", cmap="coolwarm", clim=[-1, 1])

    save_path = get_unique_filename("simulations", "simulation", "mp4")
    plotter.open_movie(save_path, framerate=10)

    for time in reader.time_values:
        reader.set_active_time_value(time)
        new_grid = reader.read()[0]
        grid["c"] = new_grid["c"]
        plotter.write_frame()

    plotter.close()
    print(f"Animatie opgeslagen als: {save_path}")

def _process_data_and_timesteps(iterations_list, data_list, timesteps):
    """Helper om data-runs te filteren op gewenste tijdsstappen en startindexen te bepalen."""
    if not isinstance(iterations_list[0], list):
        iterations_list = [iterations_list]
    if not isinstance(data_list[0], list):
        data_list = [data_list]

    processed_results = []
    start_indices_list = []

    for iters_per_ts, values in zip(iterations_list, data_list):
        total_ts = len(iters_per_ts)
        
        if timesteps == -1:
            selected_ts = [total_ts]
        elif isinstance(timesteps, int):
            selected_ts = [timesteps]
        elif isinstance(timesteps, list):
            selected_ts = [t for t in timesteps if 1 <= t <= total_ts]
        else:
            raise TypeError("timesteps moet een int, list of -1 zijn.")

        ts_ranges = []
        curr = 0
        for n in iters_per_ts:
            ts_ranges.append((curr, curr + n))
            curr += n

        chained_data = []
        ts_start_indices = []
        for t in selected_ts:
            start, end = ts_ranges[t - 1]
            # Sla de huidige lengte op als startindex voor deze tijdstap
            if end > start:
                ts_start_indices.append(len(chained_data))
            chained_data.extend(values[start:end])

        processed_results.append(chained_data)
        start_indices_list.append(ts_start_indices)

    return processed_results, start_indices_list, selected_ts


def plot_errors(iterations_per_timestep, errors, timesteps=-1, labels=None):
    """
    Plot H1-norm verschilfouten ||u^i - u^{i-1}||_H1 voor 1 of meerdere methodes/epsilons.
    """
    processed_errors, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, errors, timesteps
    )

    plt.figure(figsize=(8, 5))
    colors = ['crimson', 'navy', 'forestgreen', 'darkorange', 'purple']

    for i, (err_data, start_idxs) in enumerate(zip(processed_errors, start_indices_list)):
        # Zwart als er geen labels zijn meegegeven, anders een kleur per curve
        color = 'black' if labels is None else colors[i % len(colors)]
        
        # Plot de volledige lijn met bolletjes
        plt.plot(
            err_data, 
            marker='o', 
            markersize=4,
            color=color,
            linestyle='-', 
            linewidth=1.5,
            label=labels[i] if labels is not None else None
        )
        
        if labels is None:
            plt.plot(
                start_idxs,
                [err_data[idx] for idx in start_idxs],
                marker='X',
                markersize=8,
                color='red',
                markeredgecolor='black',
                markeredgewidth=0.8,
                linestyle='None',
                zorder=5                # Teken bovenop de lijn en bolletjes
            )

    plt.yscale('log')
    plt.xlabel(r'number of iterations')
    plt.ylabel(r'$\Vert{}u^i - u^{i-1}\Vert{}_{H^1}$')
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    
    # Toon enkel een legende als er effectief labels zijn meegegeven
    if labels is not None:
        plt.legend()
        
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "error_plot.png"), dpi=300)
    plt.show()


def plot_energies(iterations_per_timestep, energies, timesteps=-1):
    """
    Plot Ginzburg-Landau energie E(u) voor een enkele run.
    """
    processed_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, energies, timesteps
    )
    energy_data = processed_energies[0]
    start_idxs = start_indices_list[0]

    plt.figure(figsize=(8, 5))
    
    # Plot de volledige lijn met bolletjes
    plt.plot(
        energy_data, 
        marker='o', 
        markersize=4,
        color='black', 
        linestyle='-', 
        linewidth=1.5 
    )

    # Plot een kruisje (X) op de start van elke nieuwe tijdstap
    plt.plot(
        start_idxs,
        [energy_data[idx] for idx in start_idxs],
        marker='X',
        markersize=8,
        color='red',              # Contrasterende kleur voor duidelijke markering
        markeredgecolor='red',
        markeredgewidth=0.8,
        linestyle='None',
        zorder=5
    )

    plt.xlabel(r'number of iterations')
    plt.ylabel(r'$E(u^i)$')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "energy_plot.png"), dpi=300)
    plt.show()


def plot_modified_energies(iterations_per_timestep, energies, timesteps=-1):
    """
    Plot aangepaste functionaal J(u) voor een enkele run.
    """
    processed_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, energies, timesteps
    )
    energy_data = processed_energies[0]
    start_idxs = start_indices_list[0]

    plt.figure(figsize=(8, 5))
    plt.plot(
        energy_data, 
        marker='s', 
        markersize=4,
        color='black', 
        linestyle='--', 
        linewidth=1.5
    )

    # Markeer nieuwe tijdstap met een kruisje
    plt.plot(
        start_idxs,
        [energy_data[idx] for idx in start_idxs],
        marker='X',
        markersize=8,
        color='red',
        markeredgecolor='red',
        markeredgewidth=0.8,
        linestyle='None',
        zorder=5
    )

    plt.xlabel(r'number of iterations')
    plt.ylabel(r'$J(u^i)$')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "modified_functional_plot.png"), dpi=300)
    plt.show()


def plot_combined_energies(iterations_per_timestep, energies, modified_energies, timesteps=-1):
    """
    Vergelijk E(u) en J(u) op één plot voor een enkele run.
    """
    proc_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, energies, timesteps
    )
    proc_mod_energies, mod_start_indices_list, _ = _process_data_and_timesteps(
        iterations_per_timestep, modified_energies, timesteps
    )

    energy_data = proc_energies[0]
    mod_energy_data = proc_mod_energies[0]
    start_idxs = start_indices_list[0]
    mod_start_idxs = mod_start_indices_list[0]

    plt.figure(figsize=(8, 5))
    plt.yscale('log')
    
    # E(u) lijn + kruisjes in dezelfde lijnkleur (teal)
    plt.plot(
        energy_data, 
        marker='o', 
        markersize=4,
        color='black', 
        linestyle='-', 
        linewidth=1.5
    )
    plt.plot(
        start_idxs,
        [energy_data[idx] for idx in start_idxs],
        marker='X',
        markersize=8,
        color='teal',
        markeredgecolor='black',
        markeredgewidth=0.8,
        linestyle='None',
        zorder=5
    )

    # J(u) lijn + kruisjes in dezelfde lijnkleur (crimson)
    plt.plot(
        mod_energy_data, 
        marker='s', 
        markersize=4,
        color='crimson', 
        linestyle='--', 
        linewidth=1.5
    )
    plt.plot(
        mod_start_idxs,
        [mod_energy_data[idx] for idx in mod_start_idxs],
        marker='X',
        markersize=8,
        color='crimson',
        markeredgecolor='black',
        markeredgewidth=0.8,
        linestyle='None',
        zorder=5
    )

    plt.xlabel(r'number of iterations')
    plt.ylabel(r'energy')
    plt.title(f'Energy & Functional Evolution')
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "combined_energies_plot.png"), dpi=300)
    plt.show()