import os
import shutil
import numpy as np
import ufl
from basix.ufl import element, mixed_element
import dolfinx
from dolfinx import default_real_type
from dolfinx.fem import Function, functionspace, form, assemble_scalar
from dolfinx.fem.petsc import LinearProblem, assemble_matrix, assemble_vector
from dolfinx.mesh import create_unit_interval
from mpi4py import MPI
from petsc4py import PETSc


def cahn_hilliard_1d(
    type_of_linearisation="L",
    nb_of_spatial_steps=50,
    nb_of_time_steps=100,
    final_time=1.0,
    eps=10**(-4),
    ic_type="two_droplets"  # Keuze uit: "noise", "interval", "two_droplets"
):
    """
    =============================================================
    1. PARAMETER DEFINITIONS
    =============================================================
    """
    T = final_time
    dt = T / nb_of_time_steps
    eps = eps**2
    t = 0.0

    """
    =============================================================
    2. DOMAIN, MESH GENERATION AND FINITE ELEMENT SPACE (1D)
    =============================================================
    """
    # 1D eenheidsinterval [0, 1]
    msh = create_unit_interval(MPI.COMM_WORLD, nb_of_spatial_steps)
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    ME = functionspace(msh, mixed_element([P1, P1]))
    V = functionspace(msh, P1)

    """
    =================================================================
    3. INITIAL CONDITIONS (1D)
    =================================================================
    """
    initial = Function(ME)

    def random_noise(x):
        rng = np.random.default_rng(42)
        return rng.uniform(-0.05, 0.05, x.shape[1])

    def initial_interval(x):
        # 1D equivalent van initial_square: interval [0.35, 0.65]
        x_min, x_max = 0.35, 0.65
        d_interval = np.maximum(x_min - x[0], x[0] - x_max)
        return -np.tanh(d_interval / (np.sqrt(2) * np.sqrt(eps)))

    def initial_two_droplets(x):
        # 1D equivalent van twee druppels op x = 0.30 en x = 0.70
        r_1, r_2 = 0.12, 0.12
        d1 = np.abs(x[0] - 0.30)
        d2 = np.abs(x[0] - 0.70)
        effective_dist = np.maximum(r_1 - d1, r_2 - d2)
        return np.tanh(effective_dist / (np.sqrt(2) * np.sqrt(eps)))

    if ic_type == "interval":
        initial.sub(0).interpolate(initial_interval)
    elif ic_type == "two_droplets":
        initial.sub(0).interpolate(initial_two_droplets)
    else:
        initial.sub(0).interpolate(random_noise)

    initial.x.scatter_forward()

    # Let op: gebruik initial.sub(0) voor de scalaire concentratie u
    u_init = initial.sub(0)
    compiled_energy = form((0.5 * ufl.inner(ufl.grad(u_init), ufl.grad(u_init)) + (0.25 / eps) * (1 - u_init**2)**2) * ufl.dx)
    energy = assemble_scalar(compiled_energy)
    print(f"Initial energy = {energy}")

    """
    =================================================================
    4. Weak formulation of linear elliptic problem at each time step
    =================================================================
    """
    solution = Function(ME)
    solution_previous_time = Function(ME)
    solution_previous_iteration = Function(ME)

    u, mu = ufl.split(solution)
    u_previous_time, mu_previous_time = ufl.split(solution_previous_time)
    u_previous_iteration, mu_previous_iteration = ufl.split(solution_previous_iteration)

    if type_of_linearisation == "newton":
        L = 3 * u_previous_iteration**2
    elif type_of_linearisation == "L":
        L = dolfinx.fem.Constant(msh, dolfinx.default_scalar_type(3.0))

    u_trial, mu_trial = ufl.TrialFunctions(ME)
    phi, v = ufl.TestFunctions(ME)

    F1 = (
        ufl.inner(u_trial, phi) * ufl.dx
        + dt * ufl.inner(ufl.grad(mu_trial), ufl.grad(phi)) * ufl.dx
        - ufl.inner(u_previous_time, phi) * ufl.dx
    )

    F2 = (
        -eps * ufl.inner(ufl.grad(u_trial), ufl.grad(v)) * ufl.dx
        + eps * ufl.inner(mu_trial, v) * ufl.dx
        - ufl.inner(L * u_trial, v) * ufl.dx
        - ufl.inner(u_previous_iteration**3, v) * ufl.dx
        + ufl.inner(L * u_previous_iteration, v) * ufl.dx
        + ufl.inner(u_previous_time, v) * ufl.dx
    )

    F = F1 + F2
    a = ufl.lhs(F)
    f_linear = ufl.rhs(F)

    if type_of_linearisation == "newton":
        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "petsc",
        }
        problem = LinearProblem(
            a, f_linear, u=solution, petsc_options=petsc_options, petsc_options_prefix="CH"
        )
    else:
        a_form = form(a)
        L_form = form(f_linear)

        A = assemble_matrix(a_form)
        A.assemble()

        solver = PETSc.KSP().create(msh.comm)
        solver.setOperators(A)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.getPC().setType(PETSc.PC.Type.LU)
        solver.getPC().setFactorSolverType("petsc")  # 'petsc' werkt altijd in 1D zonder extra dependencies
        solver.setUp()

        b = assemble_vector(L_form)

    """
    =================================================================
    5. Defining weak problem for computing H-1 norm
    =================================================================
    """
    solution_p = Function(V)
    u1 = ufl.TrialFunction(V)
    v1 = ufl.TestFunction(V)

    lhs2 = ufl.inner(ufl.grad(u1), ufl.grad(v1)) * ufl.dx
    rhs2 = ufl.inner(u - u_previous_time, v1) * ufl.dx

    petsc_options1 = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "petsc",
    }

    problem2 = LinearProblem(
        lhs2, rhs2, u=solution_p, bcs=[], petsc_options=petsc_options1, petsc_options_prefix="CH_H1"
    )

    """
    =================================================================
    6. Output preparation (1D NumPy arrays i.p.v. VTK)
    =================================================================
    """
    if msh.comm.rank == 0:
        if os.path.exists("outputs"):
            shutil.rmtree("outputs")
        os.makedirs("outputs", exist_ok=True)
    msh.comm.Barrier()

    V0, _ = ME.sub(0).collapse()
    c_output = Function(V0)
    
    # Haal gesorteerde 1D x-coördinaten op voor eenvoudig plotten (bijv. met Matplotlib)
    x_coords = V0.tabulate_dof_coordinates()[:, 0]
    sort_idx = np.argsort(x_coords)
    x_sorted = x_coords[sort_idx]

    c_output.interpolate(initial.sub(0))
    u_history = [c_output.x.array[sort_idx].copy()]
    time_history = [0.0]

    """
    =================================================================
    7. Time stepping and iteration loop
    =================================================================
    """
    errors = []
    energies = [energy]
    modified_energies = []
    iterations = []

    solution_previous_time.x.array[:] = initial.x.array[:]
    solution_previous_iteration.x.array[:] = initial.x.array[:]
    step = 0

    while t < T - 1e-12:
        t += dt
        error = 1.0
        nb_of_iterations = 0

        while error > 10**(-8):
            if type_of_linearisation == "newton":
                _ = problem.solve()
            else:
                with b.localForm() as b_local:
                    b_local.set(0.0)
                assemble_vector(b, L_form)
                b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
                solver.solve(b, solution.x.petsc_vec)
                solution.x.scatter_forward()

            compiled_error = form(
                ufl.inner(u - u_previous_iteration, u - u_previous_iteration) * ufl.dx
                + ufl.inner(ufl.grad(u - u_previous_iteration), ufl.grad(u - u_previous_iteration)) * ufl.dx
            )
            error = np.sqrt(assemble_scalar(compiled_error))
            errors.append(error)

            compiled_energy = form((0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * ufl.dx)
            energy = assemble_scalar(compiled_energy)
            energies.append(energy)

            _ = problem2.solve()

            modified_energy_expr = (
                (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * ufl.dx
                + (2 / eps) * ufl.inner(u - u_previous_time, u - u_previous_time) * ufl.dx
                + (1 / (2 * dt)) * ufl.inner(ufl.grad(solution_p), ufl.grad(solution_p)) * ufl.dx
            )
            modified_energy = assemble_scalar(form(modified_energy_expr))
            modified_energies.append(modified_energy)

            solution_previous_iteration.x.array[:] = solution.x.array[:]
            nb_of_iterations += 1

        iterations.append(nb_of_iterations)
        solution_previous_time.x.array[:] = solution.x.array[:]
        solution_previous_iteration.x.array[:] = solution.x.array[:]

        # Sla het 1D-profiel op voor deze tijdstap
        c_output.interpolate(solution.sub(0))
        u_history.append(c_output.x.array[sort_idx].copy())
        time_history.append(t)

        step += 1
        print(f"step = {step} | t = {t:.4f} | iters = {nb_of_iterations} | energy = {energy:.4f}")

    """
    =================================================================
    8. Output generator
    =================================================================
    """
    np.savetxt(os.path.join("outputs", "errors.txt"), errors)
    np.savetxt(os.path.join("outputs", "energies.txt"), energies)
    np.savetxt(os.path.join("outputs", "modified_energies.txt"), modified_energies)
    np.savetxt(os.path.join("outputs", "iterations.txt"), iterations)
    np.save(os.path.join("outputs", "x_coords.npy"), x_sorted)
    np.save(os.path.join("outputs", "u_history.npy"), np.array(u_history))

    return x_sorted, np.array(u_history), time_history, iterations, errors, energies, modified_energies