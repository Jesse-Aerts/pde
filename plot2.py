import os
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

# Globale lettergroottes voor alle Matplotlib-grafieken
plt.rcParams.update({
    'axes.labelsize': 26,    # Grootte van x- en y-as labels
    'axes.titlesize': 26,    # Grootte van grafiektitels
    'xtick.labelsize': 22,   # Grootte van de getallen langs de x-as
    'ytick.labelsize': 22,   # Grootte van de getallen langs de y-as
    'legend.fontsize': 22,   # Grootte van de legenda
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


def plot_errors(iterations_per_timestep, errors, timesteps=-1, labels=None, method = "hybrid"):
    """
    Plot H1-norm verschilfouten ||u^i - u^{i-1}||_H1 voor 1 of meerdere methodes/epsilons,
    zonder verbindingslijn tussen verschillende tijdstappen.
    """
    processed_errors, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, errors, timesteps
    )

    plt.figure(figsize=(8, 5))
    colors = ['crimson', 'navy', 'forestgreen', 'darkorange', 'purple']

    for i, (err_data, start_idxs) in enumerate(zip(processed_errors, start_indices_list)):
        # Zwart als er geen labels zijn meegegeven, anders een kleur per curve
        color = 'black' if labels is None else colors[i % len(colors)]

        # Splits err_data op in losse segmenten per tijdstap
        boundaries = list(start_idxs) + [len(err_data)]
        current_x = 1

        for j in range(len(boundaries) - 1):
            segment = err_data[boundaries[j]:boundaries[j + 1]]
            x_vals = list(range(current_x, current_x + len(segment)))

            # Plot dit segment (geef het label alleen bij het eerste segment mee)
            plt.plot(
                x_vals,
                segment,
                marker='o',
                markersize=4,
                color=color,
                linestyle='-',
                linewidth=1.5,
                label=labels[i] if (labels is not None and j == 0) else None
            )

            # Rode X op de laatste iteratie van elke tijdstap
            if labels is None:
                plt.plot(
                    x_vals[-1],
                    segment[-1],
                    marker='X',
                    markersize=8,
                    color='red',
                    markeredgecolor='black',
                    markeredgewidth=0.8,
                    linestyle='None',
                    zorder=5
                )

            # Schuif door naar de volgende vrije x-positie (geen overlap)
            current_x += len(segment)

    plt.yscale('log')
    plt.xlabel(r'number of iterations')
    if method == "hybrid":
        plt.ylabel(r'$\Vert{}u^i - u_{\text{ref}} \Vert{}_{H^1}$')
    else:
        plt.ylabel(r'$\Vert{}u^i - u^{i-1}\Vert{}_{H^1}$')
    plt.grid(True, which="both", linestyle="--", alpha=0.5)

    # Toon enkel een legende als er effectief labels zijn meegegeven
    if labels is not None:
        plt.legend()

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "error_plot.png"), dpi=300)
    plt.show()


def plot_energies(iterations_per_timestep, energies, e0=None, timesteps=-1, y_percentiles=(2, 98), ylim=None):
    """
    Plot Ginzburg-Landau energie E(u) voor een enkele run als een continue lijn,
    inclusief beginenergie E(u^0) op x = 0.
    Werkt zowel als E(u^0) al op energies[0] staat, als wanneer je `e0` los meegeeft.
    """
    has_e0_in_list = (len(energies) == sum(iterations_per_timestep) + 1)

    if has_e0_in_list:
        e0_val = energies[0]
        processed_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
            iterations_per_timestep, energies[1:], timesteps
        )
        energy_data = [e0_val] + list(processed_energies[0])
        start_idxs = [idx + 1 for idx in start_indices_list[0]]
    elif e0 is not None:
        processed_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
            iterations_per_timestep, energies, timesteps
        )
        energy_data = [e0] + list(processed_energies[0])
        start_idxs = [idx + 1 for idx in start_indices_list[0]]
    else:
        processed_energies, start_indices_list, selected_ts = _process_data_and_timesteps(
            iterations_per_timestep, energies, timesteps
        )
        energy_data = list(processed_energies[0])
        start_idxs = list(start_indices_list[0])

    plt.figure(figsize=(8, 5))

    # Plot de volledige continue lijn met bolletjes (inclusief E(u^0) op x = 0)
    plt.plot(
        energy_data,
        marker='o',
        markersize=4,
        color='black',
        linestyle='-',
        linewidth=1.5
    )

    # Rode X op het laatste punt van elke tijdstap (sla x = 0 over)
    end_idxs = [idx - 1 for idx in start_idxs[1:] if idx > 1]
    if len(energy_data) > 0:
        end_idxs.append(len(energy_data) - 1)

    plt.plot(
        end_idxs,
        [energy_data[idx] for idx in end_idxs],
        marker='X',
        markersize=8,
        color='red',
        markeredgecolor='red',
        markeredgewidth=0.8,
        linestyle='None',
        zorder=5
    )

    # Robuuste y-as schaling op lineaire schaal
    if ylim is not None:
        plt.ylim(ylim)
    elif y_percentiles is not None:
        valid_vals = [val for val in energy_data if np.isfinite(val)]
        if len(valid_vals) > 0:
            p_low, p_high = np.percentile(valid_vals, y_percentiles)
            spread = p_high - p_low
            margin = 0.08 * spread if spread > 0 else 1.0
            plt.ylim(p_low - margin, p_high + margin)

    plt.xlabel(r'number of iterations')
    plt.ylabel(r'$E(u^{n,i})$')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(os.path.join("outputs", "energy_plot.png"), dpi=300)
    plt.show()


def plot_modified_energies(iterations_per_timestep, modified_energies, energies=None, timesteps=-1, y_percentiles=None, ylim=None):
    """
    Plot aangepaste functionaal J_{CH}^n(u) als losse segmenten per tijdstap.
    Verwacht dat `energies[0]` de beginenergie E(u^0) is en `energies[1:]`
    de energieën na elke iteratie (gelijke lengte als `modified_energies`).
    """
    processed_mod, start_indices_list, selected_ts = _process_data_and_timesteps(
        iterations_per_timestep, modified_energies, timesteps
    )
    mod_data = processed_mod[0]
    start_idxs = start_indices_list[0]

    # Haal E(u^0) en de gewone energieën E(u^{n,i}) op
    e0 = None
    raw_energy_data = None
    if energies is not None:
        e0 = energies[0]
        processed_e, _, _ = _process_data_and_timesteps(
            iterations_per_timestep, energies[1:], timesteps
        )
        raw_energy_data = processed_e[0]

    plt.figure(figsize=(8, 5))

    boundaries = list(start_idxs) + [len(mod_data)]
    current_x = 0

    for j in range(len(boundaries) - 1):
        segment = list(mod_data[boundaries[j]:boundaries[j + 1]])
        if len(segment) == 0:
            continue

        if raw_energy_data is not None:
            if j == 0:
                # Start van tijdstap 1: J_{CH}^1(u^{1,0}) = E(u^0)
                segment = [e0] + segment
            else:
                # Start van tijdstap n: J_{CH}^n(u^{n,0}) = E(u^{n-1})
                e_prev_final = raw_energy_data[boundaries[j] - 1]
                segment = [e_prev_final] + segment

        x_vals = list(range(current_x, current_x + len(segment)))

        # Plot dit tijdstapsegment als een losse lijn
        plt.plot(
            x_vals,
            segment,
            marker='s',
            markersize=4,
            color='black',
            linestyle='--',
            linewidth=1.5
        )

        # Rode X op het laatste punt van elke tijdstap: J^{n-1}(u^{n-1})
        plt.plot(
            x_vals[-1],
            segment[-1],
            marker='X',
            markersize=8,
            color='red',
            markeredgecolor='red',
            markeredgewidth=0.8,
            linestyle='None',
            zorder=5
        )

        # Subtiele verticale stippellijn exact op de overgang
        if j > 0:
            plt.axvline(current_x, color='gray', linestyle=':', alpha=0.5)

        # Laat het volgende segment op DEZELFDE x-coordinaat starten als het vorige eindpunt
        if raw_energy_data is not None:
            current_x += len(segment) - 1
        else:
            current_x += len(segment)

    # Optioneel: robuuste y-as schaling tegen uitschieters
    if ylim is not None:
        plt.ylim(ylim)
    elif y_percentiles is not None:
        valid_vals = [val for val in mod_data if np.isfinite(val)]
        if len(valid_vals) > 0:
            p_low, p_high = np.percentile(valid_vals, y_percentiles)
            spread = p_high - p_low
            margin = 0.08 * spread if spread > 0 else 1.0
            plt.ylim(p_low - margin, p_high + margin)

    plt.xlabel(r'number of iterations')
    plt.ylabel(r'$J^n(u^{n,i})$')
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