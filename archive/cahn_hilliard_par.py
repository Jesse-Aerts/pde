import os
import shutil
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_real_type, default_scalar_type
from dolfinx.fem import Constant, Function, assemble_scalar, form, functionspace
from dolfinx.fem.petsc import LinearProblem, assemble_matrix, assemble_vector
from dolfinx.io import VTKFile
from dolfinx.mesh import CellType, create_unit_square
from mpi4py import MPI
from petsc4py import PETSc


def cahn_hilliard(
    type_of_linearisation="newton",
    nb_of_spatial_steps=50,
    nb_of_time_steps=100,
    final_time=1.0,
    eps=10**(-4),
    ic="random",
    error_tol=1e-6,
):
    comm = MPI.COMM_WORLD
    rank = comm.rank

    """
    =============================================================
    1. PARAMETER DEFINITIONS & MESH
    =============================================================
    """
    T = final_time
    dt = T / nb_of_time_steps
    t = 0.0

    msh = create_unit_square(
        comm, nb_of_spatial_steps, nb_of_spatial_steps, CellType.triangle
    )
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    ME = functionspace(msh, mixed_element([P1, P1]))
    V = functionspace(msh, P1)

    """
    =============================================================
    2. INITIAL CONDITIONS (MPI-SAFE)
    =============================================================
    """
    initial = Function(ME)

    def random_noise(x):
        # Offset seed by rank so each MPI partition gets independent noise
        rng = np.random.default_rng(42 + rank)
        return rng.uniform(-0.9, 0.9, x.shape[1])

    def initial_square(x):
        x_min, x_max = 0.35, 0.65
        y_min, y_max = 0.35, 0.65
        dx = np.maximum(x_min - x[0], x[0] - x_max)
        dy = np.maximum(y_min - x[1], x[1] - y_max)
        d_square = np.maximum(dx, dy)
        return -np.tanh(d_square / (np.sqrt(2) * eps))

    def initial_two_droplets(x):
        r_1, r_2 = 0.17, 0.17
        center1 = np.array([0.325, 0.5])
        center2 = np.array([0.675, 0.5])
        d1 = np.sqrt((x[0] - center1[0]) ** 2 + (x[1] - center1[1]) ** 2)
        d2 = np.sqrt((x[0] - center2[0]) ** 2 + (x[1] - center2[1]) ** 2)
        effective_dist = np.maximum(r_1 - d1, r_2 - d2)
        return np.tanh(effective_dist / (np.sqrt(2) * eps))

    if ic == "random":
        initial.sub(0).interpolate(random_noise)
    elif ic == "two_droplets":
        initial.sub(0).interpolate(initial_two_droplets)
    elif ic == "square":
        initial.sub(0).interpolate(initial_square)

    initial.x.scatter_forward()

    # Global energy reduction across all MPI ranks
    u_init, _ = ufl.split(initial)
    compiled_init_energy = form(
        (0.5 * eps * ufl.inner(ufl.grad(u_init), ufl.grad(u_init))
         + (0.25 / eps) * (1 - u_init**2) ** 2) * ufl.dx
    )
    energy = comm.allreduce(assemble_scalar(compiled_init_energy), op=MPI.SUM)
    if rank == 0:
        print(f"Initial energy = {energy}")

    """
    =============================================================
    3. WEAK FORMULATION & PARALLEL SOLVER SETUP
    =============================================================
    """
    solution = Function(ME)
    solution_previous_time = Function(ME)
    solution_previous_iteration = Function(ME)

    u, mu = ufl.split(solution)
    u_previous_time, _ = ufl.split(solution_previous_time)
    u_previous_iteration, _ = ufl.split(solution_previous_iteration)

    if type_of_linearisation == "newton":
        L = 3 * u_previous_iteration**2
    elif type_of_linearisation == "L":
        L = Constant(msh, default_scalar_type(3.0))

    u_trial, mu_trial = ufl.TrialFunctions(ME)
    phi, v = ufl.TestFunctions(ME)

    F1 = (
        ufl.inner(u_trial, phi) * ufl.dx
        + dt * ufl.inner(ufl.grad(mu_trial), ufl.grad(phi)) * ufl.dx
        - ufl.inner(u_previous_time, phi) * ufl.dx
    )

    F2 = (
        -(eps**2) * ufl.inner(ufl.grad(u_trial), ufl.grad(v)) * ufl.dx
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
        # MUST use MUMPS or SuperLU_DIST for parallel direct solves
        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        }
        problem = LinearProblem(
            a,
            f_linear,
            u=solution,
            petsc_options=petsc_options,
            petsc_options_prefix="CH_newton",
        )
    else:
        a_form = form(a)
        L_form = form(f_linear)

        A = assemble_matrix(a_form)
        A.assemble()

        solver = PETSc.KSP().create(comm)
        solver.setOperators(A)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.getPC().setType(PETSc.PC.Type.LU)
        solver.getPC().setFactorSolverType("mumps")
        solver.setUp()

        b = assemble_vector(L_form)

    """
    =============================================================
    4. H^-1 NORM PROBLEM (WITH NEUMANN NULLSPACE)
    =============================================================
    """
    solution_p = Function(V)
    u1 = ufl.TrialFunction(V)
    v1 = ufl.TestFunction(V)

    lhs2 = ufl.inner(ufl.grad(u1), ufl.grad(v1)) * ufl.dx
    rhs2 = ufl.inner(u - u_previous_time, v1) * ufl.dx

    # Pure Neumann Laplacian has a constant nullspace; inform MUMPS/KSP
    petsc_options_h1 = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_24": 1,  # Enables null pivot detection in MUMPS
    }

    problem2 = LinearProblem(
        lhs2,
        rhs2,
        u=solution_p,
        bcs=[],
        petsc_options=petsc_options_h1,
        petsc_options_prefix="CH_h1",
    )

    # Pre-compile all diagnostic forms ONCE outside the loop
    compiled_mass = form(u * ufl.dx)
    compiled_error = form(
        ufl.inner(u - u_previous_iteration, u - u_previous_iteration) * ufl.dx
        + ufl.inner(ufl.grad(u - u_previous_iteration), ufl.grad(u - u_previous_iteration)) * ufl.dx
    )
    compiled_energy = form(
        (0.5 * eps * ufl.inner(ufl.grad(u), ufl.grad(u))
         + (0.25 / eps) * (1 - u**2) ** 2) * ufl.dx
    )
    compiled_mod_energy = form(
        (0.5 * eps * ufl.inner(ufl.grad(u), ufl.grad(u))
         + (0.25 / eps) * (1 - u**2) ** 2) * ufl.dx
        + (1 / (2 * eps)) * ufl.inner(u - u_previous_time, u - u_previous_time) * ufl.dx
        + (1 / (2 * dt)) * ufl.inner(ufl.grad(solution_p), ufl.grad(solution_p)) * ufl.dx
    )

    """
    =============================================================
    5. OUTPUT PREPARATION
    =============================================================
    """
    if rank == 0:
        if os.path.exists("graphs"):
            shutil.rmtree("graphs")
        if os.path.exists("outputs"):
            shutil.rmtree("outputs")
        os.makedirs("graphs", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)

    comm.Barrier()

    V0, _ = ME.sub(0).collapse()
    c_output = Function(V0, name="c")
    vtk_filepath = os.path.join("graphs", "output_solution.pvd")
    vtk_file = VTKFile(comm, vtk_filepath, "w")

    """
    =============================================================
    6. TIME STEPPING AND ITERATION LOOP
    =============================================================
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

        while error > error_tol:
            if type_of_linearisation == "newton":
                problem.solve()
            else:
                with b.localForm() as b_local:
                    b_local.set(0.0)
                assemble_vector(b, L_form)
                b.ghostUpdate(
                    addv=PETSc.InsertMode.ADD_VALUES,
                    mode=PETSc.ScatterMode.REVERSE,
                )
                solver.solve(b, solution.x.petsc_vec)
                solution.x.scatter_forward()

            # Parallel scalar reductions
            mass = comm.allreduce(assemble_scalar(compiled_mass), op=MPI.SUM)
            err_sq = comm.allreduce(assemble_scalar(compiled_error), op=MPI.SUM)
            error = np.sqrt(err_sq)
            errors.append(error)

            energy = comm.allreduce(assemble_scalar(compiled_energy), op=MPI.SUM)
            energies.append(energy)

            problem2.solve()
            modified_energy = comm.allreduce(
                assemble_scalar(compiled_mod_energy), op=MPI.SUM
            )
            modified_energies.append(modified_energy)

            if rank == 0:
                print(
                    f"Iter {nb_of_iterations + 1} | Mass: {mass:.6f} | "
                    f"Error: {error:.3e} | Energy: {energy:.6f} | ModEnergy: {modified_energy:.6f}"
                )

            solution_previous_iteration.x.array[:] = solution.x.array[:]
            nb_of_iterations += 1

        iterations.append(nb_of_iterations)

        solution_previous_time.x.array[:] = solution.x.array[:]
        solution_previous_iteration.x.array[:] = solution.x.array[:]

        # VTKFile natively writes parallel .pvtu + .vtu pieces per rank
        c_output.interpolate(solution.sub(0))
        vtk_file.write_function(c_output, t)

        step += 1
        if rank == 0:
            print(f"Step {step} completed (t = {t:.4f})")

    """
    =============================================================
    7. RANK-0 TEXT OUTPUT
    =============================================================
    """
    if rank == 0:
        metrics = {
            "errors.txt": errors,
            "energies.txt": energies,
            "modified_energies.txt": modified_energies,
            "iterations.txt": iterations,
        }
        for filename, data in metrics.items():
            with open(os.path.join("outputs", filename), "w") as f:
                for val in data:
                    f.write(f"{val}\n")

    vtk_file.close()
    return iterations, errors, energies, modified_energies


