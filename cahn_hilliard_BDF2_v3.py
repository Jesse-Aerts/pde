"""
=================================================================
FINITE ELEMENT METHOD (FEM) SOLVER FOR CAHN-HILLIARD EQUATION (2D)
=================================================================
This script simulates the motion of phase boundaries (interfaces)
using the Cahn-Hilliard equation on a unit square domain.

PDE:
1: Cahn-Hilliard equation in mixed formulation form
2: Boundary Conditions: homogeneous Neumann
3: Initial condition: square, random noise, two droplets

Numerical Method:
1. Convex-Concave split of the potential term
2. Time Discretization: Second order BDF2 scheme (with Euler startup).
3. Linearization: iterative scheme Newton, modified, hybrid or L-scheme
4. Spatial Discretization: FEM with P1 Finite Elements (CG)
=================================================================
"""


"""
=============================================================
0. Importing modules & packages
=============================================================
"""

import os
from pathlib import Path
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import default_real_type, log, plot
from dolfinx.fem import Function, functionspace, form, assemble_scalar, Constant
from dolfinx.fem.petsc import LinearProblem, assemble_vector, create_vector, assemble_matrix
from dolfinx.io import XDMFFile
from dolfinx.mesh import CellType, create_unit_square
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx.io
import pyvista as pv
import pyvistaqt as pvqt
import shutil


def cahn_hilliard(
    type_of_linearisation="newton",
    nb_of_spatial_steps=50,
    nb_of_time_steps=100,
    final_time=1,
    eps=10**(-4),
    ic="random",
    error_threshold=10**(-8),
):
    """
    =============================================================
    1. PARAMETER DEFINITIONS
    =============================================================
    """
    T = final_time
    dt_start = T / nb_of_time_steps
    eps = eps**2
    t = 0.0

    """
    =============================================================
    2. DOMAIN, MESH GENERATION AND FINITE ELEMENT SPACE
    =============================================================
    """

    msh = create_unit_square(
        MPI.COMM_WORLD, nb_of_spatial_steps, nb_of_spatial_steps, CellType.triangle
    )
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    ME = functionspace(msh, mixed_element([P1, P1]))
    V = functionspace(msh, P1)
    dt = Constant(msh, default_real_type(dt_start))
    dx = ufl.Measure("dx", domain=msh)

    """
    =================================================================
    3. INITIAL CONDITIONS
    =================================================================
    """

    initial = Function(ME)

    def random_noise(x):
        # Genereer ruis tussen -0.05 en +0.05 voor elk punt x
        rng = np.random.default_rng(42)
        return rng.uniform(-0.05, 0.05, x.shape[1])

    def initial_square(x):
        # Bepaal afstand tot de randen van het vierkant
        x_min, x_max = 0.35, 0.65
        y_min, y_max = 0.35, 0.65
        dx_sq = np.maximum(x_min - x[0], x[0] - x_max)
        dy_sq = np.maximum(y_min - x[1], x[1] - y_max)

        # Signed distance veld voor een rechthoek
        d_square = np.maximum(dx_sq, dy_sq)

        return -np.tanh(d_square / (np.sqrt(2) * eps))

    def initial_two_droplets(x):
        r_1 = 0.17
        r_2 = 0.17

        # Centra van de twee druppels
        center1 = np.array([0.30, 0.5])
        center2 = np.array([0.70, 0.5])

        # 1. Bepaal de afstand van elk punt x tot beide centra
        d1 = np.sqrt((x[0] - center1[0])**2 + (x[1] - center1[1])**2)
        d2 = np.sqrt((x[0] - center2[0])**2 + (x[1] - center2[1])**2)

        # 2. Bepaal voor elk punt de AFSTAND TOT DE DICHTSTBIJZIJNDE DRUPPEL
        val1 = r_1 - d1
        val2 = r_2 - d2
        effective_dist = np.maximum(val1, val2)

        # 3. Bereken één enkele, hele strakke tanh overgang
        return np.tanh(effective_dist / (np.sqrt(2) * np.sqrt(eps)))

    if ic == "random":
        initial.sub(0).interpolate(random_noise)
    elif ic == "two_droplets":
        initial.sub(0).interpolate(initial_two_droplets)
    elif ic == "square":
        initial.sub(0).interpolate(initial_square)

    initial.x.scatter_forward()
    u_init, _ = ufl.split(initial)
    compiled_init_energy = form(
        (0.5 * ufl.inner(ufl.grad(u_init), ufl.grad(u_init))
         + (0.25 / eps) * (1 - u_init**2)**2) * dx
    )
    init_energy = assemble_scalar(compiled_init_energy)
    print(f"Initial energy = {init_energy}")

    """
    =================================================================
    4. Weak formulation of linear elliptic problem at each time step
    =================================================================
    """

    # 1. Defining functions over MIXED-ELEMENT SPACE
    solution = Function(ME)  # current solution
    solution_previous_time = Function(ME)
    solution_previous_previous_time = Function(ME)
    solution_previous_iteration = Function(ME)

    # 2. Splitting FEM-functions into components
    u, mu = ufl.split(solution)
    u_previous_time, mu_previous_time = ufl.split(solution_previous_time)
    u_previous_previous_time, mu_previous_previous_time = ufl.split(
        solution_previous_previous_time
    )
    u_previous_iteration, mu_previous_iteration = ufl.split(solution_previous_iteration)

    V_u, _ = ME.sub(0).collapse()
    L_value = Function(V_u)

    newton_expr = dolfinx.fem.Expression(
        3 * u_previous_iteration**2,
        V_u.element.interpolation_points,
    )

    M = 0.1
    modified_expr = dolfinx.fem.Expression(
        ufl.max_value((3 * u_previous_iteration**2) + M, M),
        V_u.element.interpolation_points,
    )

    # 3. Weak forms of linearized time discrete problem of CH
    u_trial, mu_trial = ufl.TrialFunctions(ME)
    phi, v = ufl.TestFunctions(ME)

    # --- Orde 2: BDF2 ---
    F1 = (
        ufl.inner(3 * u_trial, phi) * dx
        + 2 * dt * ufl.inner(ufl.grad(mu_trial), ufl.grad(phi)) * dx
        - ufl.inner(4 * u_previous_time, phi) * dx
        + ufl.inner(u_previous_previous_time, phi) * dx
    )

    F2 = (
        eps * ufl.inner(mu_trial, v) * dx
        - eps * ufl.inner(ufl.grad(u_trial), ufl.grad(v)) * dx
        - ufl.inner(L_value * u_trial, v) * dx
        - ufl.inner(u_previous_iteration**3, v) * dx
        + ufl.inner(L_value * u_previous_iteration, v) * dx
        + ufl.inner(2 * u_previous_time, v) * dx
        - ufl.inner(u_previous_previous_time, v) * dx
    )

    F = F1 + F2
    a = ufl.lhs(F)
    f_linear = ufl.rhs(F)

    # --- Orde 1: Euler (opstartstap step == 0) ---
    G1 = (
        ufl.inner(u_trial, phi) * dx
        + dt * ufl.inner(ufl.grad(mu_trial), ufl.grad(phi)) * dx
        - ufl.inner(u_previous_time, phi) * dx
    )

    G2 = (
        -eps * ufl.inner(ufl.grad(u_trial), ufl.grad(v)) * dx
        + eps * ufl.inner(mu_trial, v) * dx
        - ufl.inner(L_value * u_trial, v) * dx
        - ufl.inner(u_previous_iteration**3, v) * dx
        + ufl.inner(L_value * u_previous_iteration, v) * dx
        + ufl.inner(u_previous_time, v) * dx
    )

    G = G1 + G2
    aG = ufl.lhs(G)
    fG_linear = ufl.rhs(G)

    L_value.interpolate(newton_expr)
    petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "petsc",
    }

    problem_order_1 = LinearProblem(
        aG,
        fG_linear,
        u=solution,
        petsc_options=petsc_options,
        petsc_options_prefix="CH1",
    )

    problem_order_2 = LinearProblem(
        a,
        f_linear,
        u=solution,
        petsc_options=petsc_options,
        petsc_options_prefix="CH2",
    )

    # --- Pre-factoriseer matrices voor L-scheme (L = 3) ---
    L_value.x.array[:] = 3.0

    # BDF2 matrix A & solver
    a_form = form(a)
    L_form = form(f_linear)
    A = assemble_matrix(a_form)
    A.assemble()

    solver = PETSc.KSP().create(msh.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)
    solver.getPC().setFactorSolverType("mumps")
    solver.setUp()
    b = dolfinx.fem.petsc.assemble_vector(L_form)

    # Euler (step 0) matrix B & solver2
    a_form1 = form(aG)
    L_form1 = form(fG_linear)
    B = assemble_matrix(a_form1)
    B.assemble()

    solver2 = PETSc.KSP().create(msh.comm)
    solver2.setOperators(B)
    solver2.setType(PETSc.KSP.Type.PREONLY)
    solver2.getPC().setType(PETSc.PC.Type.LU)
    solver2.getPC().setFactorSolverType("mumps")
    solver2.setUp()
    b2 = dolfinx.fem.petsc.assemble_vector(L_form1)

    """
    =================================================================
    5. Defining weak problem for computing H-1 norm
    =================================================================
    """

    petsc_options1 = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }

    solution_p = Function(V)
    u1 = ufl.TrialFunction(V)
    v1 = ufl.TestFunction(V)

    lhs2 = ufl.inner(ufl.grad(u1), ufl.grad(v1)) * dx
    rhs2 = ufl.inner(u - u_previous_time, v1) * dx

    problem2 = LinearProblem(
        lhs2,
        rhs2,
        u=solution_p,
        bcs=[],
        petsc_options=petsc_options1,
        petsc_options_prefix="CH_p",
    )

    solution_q = Function(V)
    u3 = ufl.TrialFunction(V)
    v3 = ufl.TestFunction(V)

    lhs3 = ufl.inner(ufl.grad(u3), ufl.grad(v3)) * dx
    rhs3 = ufl.inner(u - 2 * u_previous_time + u_previous_previous_time, v3) * dx

    problem3 = LinearProblem(
        lhs3,
        rhs3,
        u=solution_q,
        bcs=[],
        petsc_options=petsc_options1,
        petsc_options_prefix="CH_q",
    )

    """
    =================================================================
    6. Output preparation
    =================================================================
    """

    if msh.comm.rank == 0:
        if os.path.exists("graphs"):
            shutil.rmtree("graphs")
        if os.path.exists("outputs"):
            shutil.rmtree("outputs")
        os.makedirs("graphs", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)

    msh.comm.Barrier()

    V0, _ = ME.sub(0).collapse()
    topology, cell_types, x = plot.vtk_mesh(V0)
    grid = pv.UnstructuredGrid(topology, cell_types, x)

    c_visual = Function(V0)
    c_visual.x.array[:] = solution.sub(0).collapse().x.array

    grid.point_data["c"] = c_visual.x.array.real
    grid.set_active_scalars("c")

    solution.name = "c"
    vtk_filepath = os.path.join("graphs", "output_solution.pvd")
    vtk_file = dolfinx.io.VTKFile(msh.comm, vtk_filepath, "w")
    c_output = dolfinx.fem.Function(V0, name="c")

    """
    =================================================================
    7. Time stepping and iteration loop
    =================================================================
    """

    errors = []
    energies = []
    modified_energies = []
    iterations = []

    solution_previous_time.x.array[:] = initial.x.array[:]
    solution_previous_previous_time.x.array[:] = initial.x.array[:]
    solution_previous_iteration.x.array[:] = initial.x.array[:]

    solution_ref = Function(ME)
    u_ref, _ = ufl.split(solution_ref)

    # --- Pre-compile alle forms buiten de while-lussen ---
    u_compare = u_ref if type_of_linearisation == "hybrid" else u_previous_iteration

    compiled_err_ref = form(
        ufl.inner(u - u_previous_iteration, u - u_previous_iteration) * dx
        + ufl.inner(ufl.grad(u - u_previous_iteration), ufl.grad(u - u_previous_iteration)) * dx
    )

    compiled_error = form(
        ufl.inner(u - u_compare, u - u_compare) * dx
        + ufl.inner(ufl.grad(u - u_compare), ufl.grad(u - u_compare)) * dx
    )

    compiled_energy = form(
        (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * dx
    )

    compiled_energy_0 = form(
        (0.5 * ufl.inner(ufl.grad(u_previous_time), ufl.grad(u_previous_time))
         + (0.25 / eps) * (1 - u_previous_time**2)**2) * dx
    )

    modified_energy_expr = (
        (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * dx
        + (1 / (2 * eps)) * ufl.inner(
            u - 2 * u_previous_time + u_previous_previous_time,
            u - 2 * u_previous_time + u_previous_previous_time,
        ) * dx
        + (1 / (2 * dt)) * ufl.inner(ufl.grad(solution_p), ufl.grad(solution_p)) * dx
        + (1 / (4 * dt)) * ufl.inner(ufl.grad(solution_q), ufl.grad(solution_q)) * dx
    )
    compiled_modified_energy = form(modified_energy_expr)

    # --- Bereken en voeg beginenergie E(u^0) toe op index 0 van energies ---
    e0 = assemble_scalar(compiled_energy_0)
    energies.append(e0)
    print(f"E(u^0) = {e0}")

    step = 0

    while t < T:
        t += dt.value
        active_problem = problem_order_1 if step == 0 else problem_order_2
        active_solver = solver2 if step == 0 else solver
        active_b = b2 if step == 0 else b
        active_L_form = L_form1 if step == 0 else L_form

        # -----------------------------------------------------------------
        # STAP A: Bereken eerst de "exacte" referentie-oplossing met Newton
        # -----------------------------------------------------------------
        if type_of_linearisation == "hybrid":
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]
            error_ref = 1.0

            while error_ref > 1e-9:
                L_value.interpolate(newton_expr)
                _ = active_problem.solve()

                error_ref = np.sqrt(assemble_scalar(compiled_err_ref))
                print(error_ref)
                solution_previous_iteration.x.array[:] = solution.x.array[:]

            # Sla de geconvergeerde Newton-oplossing op als referentie
            solution_ref.x.array[:] = solution.x.array[:]

            # Reset voor de adaptive lus!
            solution.x.array[:] = solution_previous_time.x.array[:]
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]

        # -----------------------------------------------------------------
        # STAP B: Normale iteratielus
        # -----------------------------------------------------------------
        error = 1.0
        nb_of_iterations = 0

        while error > error_threshold:
            if type_of_linearisation == "hybrid" and nb_of_iterations > 10:
                L_value.interpolate(newton_expr)
                _ = active_problem.solve()
            elif type_of_linearisation == "modified":
                L_value.interpolate(modified_expr)
                _ = active_problem.solve()
            elif type_of_linearisation == "newton":
                L_value.interpolate(newton_expr)
                _ = active_problem.solve()
            else:
                L_value.x.array[:] = 3.0
                with active_b.localForm() as b_local:
                    b_local.set(0.0)
                assemble_vector(active_b, active_L_form)
                active_b.ghostUpdate(
                    addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
                )
                active_solver.solve(active_b, solution.x.petsc_vec)
                solution.x.scatter_forward()

            error = np.sqrt(assemble_scalar(compiled_error))
            print(error)
            errors.append(error)

            energy = assemble_scalar(compiled_energy)
            energies.append(energy)

            _ = problem2.solve()
            _ = problem3.solve()

            modified_energy = assemble_scalar(compiled_modified_energy)
            modified_energies.append(modified_energy)

            solution_previous_iteration.x.array[:] = solution.x.array[:]
            solution_previous_iteration.x.scatter_forward()
            nb_of_iterations += 1

        iterations.append(nb_of_iterations)

        solution_previous_previous_time.x.array[:] = solution_previous_time.x.array[:]
        solution_previous_previous_time.x.scatter_forward()

        solution_previous_time.x.array[:] = solution.x.array[:]
        solution_previous_time.x.scatter_forward()

        solution_previous_iteration.x.array[:] = solution.x.array[:]
        solution_previous_iteration.x.scatter_forward()

        c_output.interpolate(solution.sub(0))
        vtk_file.write_function(c_output, t)

        step += 1
        print(f"step = {step}")

    """
    =================================================================
    8. Output generator
    =================================================================
    """

    errors_path = os.path.join("outputs", "errors.txt")
    energies_path = os.path.join("outputs", "energies.txt")
    modified_energies_path = os.path.join("outputs", "modified_energies.txt")
    iterations_path = os.path.join("outputs", "iterations.txt")

    with open(errors_path, "w") as f:
        for error in errors:
            f.write(f"{error}\n")

    with open(energies_path, "w") as f:
        for energy in energies:
            f.write(f"{energy}\n")

    with open(modified_energies_path, "w") as f:
        for modified_energy in modified_energies:
            f.write(f"{modified_energy}\n")

    with open(iterations_path, "w") as f:
        for iteration in iterations:
            f.write(f"{iteration}\n")

    vtk_file.close()
    return iterations, errors, energies, modified_energies