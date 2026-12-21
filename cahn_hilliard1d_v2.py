"""
=================================================================
FINITE ELEMENT METHOD (FEM) SOLVER FOR CAHN-HILLIARD EQUATION (1D)
=================================================================
This script simulates the motion of phase boundaries (interfaces)
using the Cahn-Hilliard equation on the 1D unit interval [0, 1].

PDE:
1: Cahn-Hilliard equation in mixed formulation form
2: Boundary Conditions: homogeneous Neumann
3: Initial condition: interval, random noise, two droplets

Numerical Method:
1. Convex-Concave split of the potential term
2. Time Discretization: First order IMEX Euler scheme.
3. Linearization: iterative scheme Newton, L-scheme, modified, or hybrid
4. Spatial Discretization: FEM with P1 Finite Elements (CG)
=================================================================
"""

import os
import shutil
import numpy as np
import ufl
from basix.ufl import element, mixed_element
import dolfinx.io
from dolfinx import default_real_type
from dolfinx.fem import Function, functionspace, form, assemble_scalar, Constant
from dolfinx.fem.petsc import LinearProblem, assemble_vector, assemble_matrix
from dolfinx.mesh import create_unit_interval
from mpi4py import MPI
from petsc4py import PETSc


def cahn_hilliard_1d(
    type_of_linearisation="newton",
    nb_of_spatial_steps=200,
    nb_of_time_steps=100,
    final_time=1.0,
    eps=1e-2,
    ic="random",
    error_threshold=1e-8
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
    2. DOMAIN, MESH GENERATION AND FINITE ELEMENT SPACE (1D)
    =============================================================
    """
    msh = create_unit_interval(MPI.COMM_WORLD, nb_of_spatial_steps)
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    ME = functionspace(msh, mixed_element([P1, P1]))
    V = functionspace(msh, P1)
    dt = Constant(msh, default_real_type(dt_start))

    """
    =================================================================
    3. INITIAL CONDITIONS (1D on [0, 1])
    =================================================================
    """
    initial = Function(ME)

    def random_noise(x):
        # Genereer ruis tussen -0.05 en +0.05 voor elk punt x in [0, 1]
        rng = np.random.default_rng(42)
        return rng.uniform(-0.05, 0.05, x.shape[1])

    def initial_interval(x):
        # 1D-equivalent van het vierkant: een interval [0.35, 0.65]
        x_min, x_max = 0.35, 0.65
        d_interval = np.maximum(x_min - x[0], x[0] - x_max)
        return -np.tanh(d_interval / (np.sqrt(2) * np.sqrt(eps)))

    def initial_two_droplets(x):
        # 1D-equivalent van twee druppels gecentreerd op 0.30 en 0.70
        r_1 = 0.12
        r_2 = 0.12
        center1 = 0.30
        center2 = 0.70

        d1 = np.abs(x[0] - center1)
        d2 = np.abs(x[0] - center2)

        val1 = r_1 - d1
        val2 = r_2 - d2
        effective_dist = np.maximum(val1, val2)

        return np.tanh(effective_dist / (np.sqrt(2) * np.sqrt(eps)))

    if ic == "random":
        initial.sub(0).interpolate(random_noise)
    elif ic == "two_droplets":
        initial.sub(0).interpolate(initial_two_droplets)
    elif ic == "interval":
        initial.sub(0).interpolate(initial_interval)
    else:
        raise ValueError(f"Onbekende beginvoorwaarde: {ic}")

    initial.x.scatter_forward()

    u_init, _ = ufl.split(initial)
    compiled_init_energy = form(
        (0.5 * ufl.inner(ufl.grad(u_init), ufl.grad(u_init))
         + (0.25 / eps) * (1 - u_init**2)**2) * ufl.dx
    )
    init_energy = assemble_scalar(compiled_init_energy)
    print(f"Initial energy = {init_energy}")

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

    V_u, _ = ME.sub(0).collapse()
    L_value = Function(V_u)

    newton_expr = dolfinx.fem.Expression(
        3 * u_previous_iteration**2,
        V_u.element.interpolation_points
    )

    M = 0.1
    modified_expr = dolfinx.fem.Expression(
        ufl.max_value((3 * u_previous_iteration**2) + M, M),
        V_u.element.interpolation_points
    )

    # Weak forms of linearized time discrete problem of CH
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
        - ufl.inner(L_value * u_trial, v) * ufl.dx
        - ufl.inner(u_previous_iteration**3, v) * ufl.dx
        + ufl.inner(L_value * u_previous_iteration, v) * ufl.dx
        + ufl.inner(u_previous_time, v) * ufl.dx
    )

    F = F1 + F2
    a = ufl.lhs(F)
    f_linear = ufl.rhs(F)

    L_value.interpolate(newton_expr)
    petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "petsc",
    }

    problem = LinearProblem(
        a,
        f_linear,
        u=solution,
        petsc_options=petsc_options,
        petsc_options_prefix="CH"
    )

    # Voor de L-scheme (vaste L = 3)
    L_value.x.array[:] = 3.0
    a_form = form(a)
    L_form = form(f_linear)

    A = assemble_matrix(a_form)
    A.assemble()

    solver = PETSc.KSP().create(msh.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)
    solver.getPC().setFactorSolverType("petsc")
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
        lhs2,
        rhs2,
        u=solution_p,
        bcs=[],
        petsc_options=petsc_options1,
        petsc_options_prefix="H1inv"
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

    vtk_filepath = os.path.join("graphs", "output_solution.pvd")
    vtk_file = dolfinx.io.VTKFile(msh.comm, vtk_filepath, "w")
    c_output = Function(V_u, name="c")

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
    solution_previous_iteration.x.array[:] = initial.x.array[:]

    solution_ref = Function(ME)
    u_ref, _ = ufl.split(solution_ref)

    u_compare = u_ref if type_of_linearisation == "hybrid" else u_previous_iteration

    compiled_err_ref = form(
        ufl.inner(u - u_previous_iteration, u - u_previous_iteration) * ufl.dx
        + ufl.inner(ufl.grad(u - u_previous_iteration), ufl.grad(u - u_previous_iteration)) * ufl.dx
    )

    compiled_error = form(
        ufl.inner(u - u_compare, u - u_compare) * ufl.dx
        + ufl.inner(ufl.grad(u - u_compare), ufl.grad(u - u_compare)) * ufl.dx
    )

    compiled_energy = form(
        (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * ufl.dx
    )

    compiled_energy_0 = form(
        (0.5 * ufl.inner(ufl.grad(u_previous_time), ufl.grad(u_previous_time))
         + (0.25 / eps) * (1 - u_previous_time**2)**2) * ufl.dx
    )

    modified_energy_expr = (
        (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * ufl.dx
        + (1 / (2 * eps)) * ufl.inner(u - u_previous_time, u - u_previous_time) * ufl.dx
        + (1 / (2 * dt)) * ufl.inner(ufl.grad(solution_p), ufl.grad(solution_p)) * ufl.dx
    )
    compiled_modified_energy = form(modified_energy_expr)

    e0 = assemble_scalar(compiled_energy_0)
    energies.append(e0)
    print(f"E(u^0) = {e0}")

    step = 0
    while t < T:
        t += dt.value

        # STAP A: Referentie-oplossing voor hybrid scheme
        if type_of_linearisation == "hybrid":
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]
            error_ref = 1.0

            while error_ref > 1e-7:
                L_value.interpolate(newton_expr)
                _ = problem.solve()

                error_ref = np.sqrt(assemble_scalar(compiled_err_ref))
                solution_previous_iteration.x.array[:] = solution.x.array[:]

            solution_ref.x.array[:] = solution.x.array[:]
            solution.x.array[:] = solution_previous_time.x.array[:]
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]

        # STAP B: Iteratielus
        error = 1.0
        nb_of_iterations = 0

        while error > error_threshold:
            if type_of_linearisation == "hybrid" and nb_of_iterations > 10:
                L_value.interpolate(newton_expr)
                _ = problem.solve()
            elif type_of_linearisation == "modified":
                L_value.interpolate(modified_expr)
                _ = problem.solve()
            elif type_of_linearisation == "newton":
                L_value.interpolate(newton_expr)
                _ = problem.solve()
            else:
                L_value.x.array[:] = 3.0
                with b.localForm() as b_local:
                    b_local.set(0.0)
                assemble_vector(b, L_form)
                b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
                solver.solve(b, solution.x.petsc_vec)
                solution.x.scatter_forward()

            error = np.sqrt(assemble_scalar(compiled_error))
            errors.append(error)

            energy = assemble_scalar(compiled_energy)
            energies.append(energy)

            _ = problem2.solve()

            modified_energy = assemble_scalar(compiled_modified_energy)
            modified_energies.append(modified_energy)

            solution_previous_iteration.x.array[:] = solution.x.array[:]
            nb_of_iterations += 1

        iterations.append(nb_of_iterations)
        solution_previous_time.x.array[:] = solution.x.array[:]
        solution_previous_iteration.x.array[:] = solution.x.array[:]

        c_output.interpolate(solution.sub(0))
        vtk_file.write_function(c_output, t)

        step += 1
        print(f"step = {step}, t = {t:.4f}, iters = {nb_of_iterations}, err = {error:.2e}")

    """
    =================================================================
    8. Output generator
    =================================================================
    """
    with open(os.path.join("outputs", "errors.txt"), "w") as f:
        for e in errors:
            f.write(f"{e}\n")

    with open(os.path.join("outputs", "energies.txt"), "w") as f:
        for en in energies:
            f.write(f"{en}\n")

    with open(os.path.join("outputs", "modified_energies.txt"), "w") as f:
        for me in modified_energies:
            f.write(f"{me}\n")

    with open(os.path.join("outputs", "iterations.txt"), "w") as f:
        for it in iterations:
            f.write(f"{it}\n")

    vtk_file.close()
    return iterations, errors, energies, modified_energies

