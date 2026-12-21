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
2. Time Discretization: First order IMEX Euler scheme.
3. Linearization: iterative scheme Newton or L-scheme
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
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.fem.petsc import NonlinearProblem, assemble_vector, create_vector, assemble_matrix
from dolfinx.io import XDMFFile
from dolfinx.mesh import CellType, create_unit_square
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx.io
import pyvista as pv
import pyvistaqt as pvqt
import shutil
   

def cahn_hilliard(
    type_of_linearisation = "newton", 
    nb_of_spatial_steps =50, 
    nb_of_time_steps = 100, 
    final_time = 1, 
    eps = 10**(-4),
    ic = "random", 
    error_threshold = 10**(-8)
    ):


    """
    =============================================================
    1. PARAMETER DEFINITIONS
    =============================================================
    """
    T = final_time                                                      
    dt_start = T/nb_of_time_steps
    eps = eps**2                                                                                                                  
    t = 0.0 


    """
    =============================================================
    2. DOMAIN, MESH GENERATION AND FINITE ELEMENT SPACE
    =============================================================
    """

    msh = create_unit_square(MPI.COMM_WORLD, nb_of_spatial_steps, nb_of_spatial_steps, CellType.triangle)
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    ME = functionspace(msh, mixed_element([P1, P1]))
    V = functionspace(msh,P1)
    dt = Constant(msh, default_real_type(dt_start))



    """
    =================================================================
    3. INITIAL CONDITIONS
    =================================================================
    """

    initial = Function(ME)  

    def random_noise(x):
    # Generereer ruis tussen -0.05 en +0.05 voor elk punt x
        rng = np.random.default_rng(42)
        return rng.uniform(-0.05, 0.05, x.shape[1])

    def initial_square(x):
        # Bepaal afstand tot de randen van het vierkant
        x_min, x_max = 0.35, 0.65
        y_min, y_max = 0.35, 0.65
        dx = np.maximum(x_min - x[0], x[0] - x_max)
        dy = np.maximum(y_min - x[1], x[1] - y_max)
        
        # Signed distance veld voor een rechthoek
        d_square = np.maximum(dx, dy)
        
        return -np.tanh(d_square / (np.sqrt(2) * eps))
    
    def initial_two_droplets(x):
        r_1 = 0.17  # Maak de druppels iets groter (bijv. 0.18 ipv 0.15) voor meer massa!
        r_2 = 0.17 
    
        # Centra van de twee druppels
        center1 = np.array([0.30, 0.5])
        center2 = np.array([0.70, 0.5])
        
        # 1. Bepaal de afstand van elk punt x tot beide centra
        d1 = np.sqrt((x[0] - center1[0])**2 + (x[1] - center1[1])**2)
        d2 = np.sqrt((x[0] - center2[0])**2 + (x[1] - center2[1])**2)
        
        # 2. Bepaal voor elk punt de AFSTAND TOT DE DICHTSTBIJZIJNDE DRUPPEL
        # We berekenen de "effectieve straal min afstand"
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
         + (0.25 / eps) * (1 - u_init**2)**2) * ufl.dx
    )
    init_energy = assemble_scalar(compiled_init_energy)
    print(f"Initial energy = {init_energy}")

    """
    =================================================================
    4. Weak formulation of linear elliptic problem at each time step
    =================================================================
    """


    #1. Defining functions over MIXED-ELEMENT SPACE
    solution = Function(ME)  # current solution
    solution_previous_time = Function(ME)
    solution_previous_iteration = Function(ME)
    
    #2. Splitting FEM-functions into components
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

    # Vervang newton_expr door mitra_expr:
    modified_expr = dolfinx.fem.Expression(
        ufl.max_value(
            (3 * u_previous_iteration**2)+M, M
        ),
        V_u.element.interpolation_points 
    )

    #4. Weak forms of linearized time discrete problem of CH
    u_trial, mu_trial = ufl.TrialFunctions(ME)
    phi, v = ufl.TestFunctions(ME)
    F1 = (
        ufl.inner(u_trial, phi)*ufl.dx 
        + dt *ufl.inner(ufl.grad(mu_trial), ufl.grad(phi))*ufl.dx 
        - ufl.inner(u_previous_time, phi)*ufl.dx
    )

    F2 = (
        -eps * ufl.inner(ufl.grad(u_trial), ufl.grad(v))*ufl.dx 
        + eps*ufl.inner(mu_trial, v)*ufl.dx
        - ( ufl.inner(L_value*u_trial, v))*ufl.dx 
        - ufl.inner(u_previous_iteration**3, v)*ufl.dx 
        + ( ufl.inner(L_value*u_previous_iteration, v))*ufl.dx 
        + ufl.inner(u_previous_time, v)*ufl.dx
    )

    F = F1+F2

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
        petsc_options_prefix= "CH"
    )
    
    L_value.x.array[:] = 3
    a_form = form(a)
    L_form = form(f_linear)

    # Assembleer matrix A EENMALIG (geen Dirichlet RV's bij Neumann)
    A = assemble_matrix(a_form)
    A.assemble()

    # Pre-factoriseer A via PETSc KSP (EENMALIG)
    solver = PETSc.KSP().create(msh.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)
    solver.getPC().setFactorSolverType("mumps")  # Gebruik MUMPS (of "petsc" / "superlu_dist")
    solver.setUp()  #HIER vindt de MUMPS LU-factorisatie plaats!

    # Pre-allocatie van de b-vector
    b = dolfinx.fem.petsc.assemble_vector(L_form)

 

    """
    =================================================================
    5. Defining weak problem for computing H-1 norm
    =================================================================
    """

    
    solution_p = Function(V)
    u1 = ufl.TrialFunction(V)
    v1 = ufl.TestFunction(V)

    #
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
        u = solution_p,
        bcs=[],
        petsc_options=petsc_options1, 
        petsc_options_prefix="CH"
    )


    """
    =================================================================
    6. Output preparation
    =================================================================
    """


    #1. Clean and Prepare the Output Directory ---

    if msh.comm.rank == 0:
        # If the folder already exists, delete it and all its contents
        if os.path.exists("graphs"):
            shutil.rmtree("graphs")
        if os.path.exists("outputs"):
            shutil.rmtree("outputs")
        # Create a fresh, empty directory
        os.makedirs("graphs", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)

    # MPI Barrier: Forces all processor ranks to wait until rank 0 
    msh.comm.Barrier()

    V0, _ = ME.sub(0).collapse()
    topology, cell_types, x = plot.vtk_mesh(V0)
    grid = pv.UnstructuredGrid(topology, cell_types, x)

    c_visual = Function(V0)
    c_visual.x.array[:] = solution.sub(0).collapse().x.array

    
    grid.point_data["c"] = c_visual.x.array.real
    grid.set_active_scalars("c")  

  
    #2. Initialize the VTK Writer ---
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
    solution_previous_iteration.x.array[:] = initial.x.array[:]

    solution_ref = Function(solution.function_space)
    u_ref, _ = ufl.split(solution_ref)  # Pas aan als jouw ruimte niet gemengd (mixed) is

    # --- Pre-compile alle forms buiten de while-lussen ---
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

    # --- Bereken en voeg beginenergie E(u^0) toe op index 0 van energies ---
    e0 = assemble_scalar(compiled_energy_0)
    energies.append(e0)
    print(f"E(u^0) = {e0}")

    step = 0
    error = 1.0
    nb_of_iterations = 0

    while t < T:
        t += dt.value
        # -----------------------------------------------------------------
        # STAP A: Bereken eerst de "exacte" referentie-oplossing met Newton
        # -----------------------------------------------------------------
        if type_of_linearisation == "hybrid":
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]
            error_ref = 1.0

            while error_ref > 1e-9:
                L_value.interpolate(newton_expr)
                _ = problem.solve()

                error_ref = np.sqrt(assemble_scalar(compiled_err_ref))
                print(error_ref)
                solution_previous_iteration.x.array[:] = solution.x.array[:]

            # Sla de geconvergeerde Newton-oplossing op als referentie
            solution_ref.x.array[:] = solution.x.array[:]

            # Reset voor de adaptive lus!
            solution.x.array[:] = solution_previous_time.x.array[:]
            solution_previous_iteration.x.array[:] = solution_previous_time.x.array[:]

        # -----------------------------------------------------------------
        # STAP B: Jouw normale iteratielus
        # -----------------------------------------------------------------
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
            print(error)
            errors.append(error)

            energy = assemble_scalar(compiled_energy)
            energies.append(energy)
            # print(energy)

            _ = problem2.solve()

            modified_energy = assemble_scalar(compiled_modified_energy)
            modified_energies.append(modified_energy)
            # print(modified_energy)

            # ... (jouw energie- en massaberekeningen) ...

            solution_previous_iteration.x.array[:] = solution.x.array[:]
            nb_of_iterations += 1

        iterations.append(nb_of_iterations)
        solution_previous_time.x.array[:] = solution.x.array[:]
        solution_previous_iteration.x.array[:] = solution.x.array[:]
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

    # Write errors to errors.txt
    with open(errors_path, "w") as f:
        for error in errors:
            f.write(f"{error}\n")

    # Write energies to energies.txt
    with open(energies_path, "w") as f:
        for energy in energies:
            f.write(f"{energy}\n")

    # Write modified energies to modified_energies.txt
    with open(modified_energies_path, "w") as f:
        for modified_energy in modified_energies:
            f.write(f"{modified_energy}\n")

    # Write iterations to iterations.txt
    with open(iterations_path, "w") as f:
        for iteration in iterations:
            f.write(f"{iteration}\n")

    vtk_file.close()
    return iterations, errors, energies, modified_energies



    

