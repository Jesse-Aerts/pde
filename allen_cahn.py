"""
=================================================================
FINITE ELEMENT METHOD (FEM) SOLVER FOR ALLEN-CAHN EQUATION (2D)
=================================================================
This script simulates the motion of phase boundaries (interfaces)
using the Cahn-Hilliard equation on a unit square domain.

PDE:
1: Allen Cahn equation
2: Boundary Conditions: homogeneous Neumann
3: Initial condition:  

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
from dolfinx.fem import Function, functionspace, form, assemble_scalar
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.mesh import CellType, create_unit_square
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx.fem.petsc import NonlinearProblem, assemble_vector, create_vector, assemble_matrix
import dolfinx.io
import pyvista as pv
import pyvistaqt as pvqt
import shutil
   

def allen_cahn(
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

    #type_of_linearisation = type_of_linearisation               #Scheme: "newton" (quadratic convergence), "L" (simple linear), or "M" (modified stabilized)
    #nb_of_spatial_steps = 50                                    #Mesh resolution (number of segments per boundary edge)
    #nb_of_time_steps=100                                        #Total number of time steps (N_T)
    T = final_time                                               #Total simulation time (T)
    dt = T/nb_of_time_steps                                     #Time step size (dt)
    eps =eps**2                                                 #Interfacial width parameter (epsilon^2)
    M = 0.1                                                     #Stabilization constant used only in the "M" scheme                                
    t = 0.0 

    print(final_time)
    """
    =============================================================
    2. DOMAIN, MESH GENERATION AND FINITE ELEMENT SPACE
    =============================================================
    """

    msh = create_unit_square(MPI.COMM_WORLD, nb_of_spatial_steps, nb_of_spatial_steps, CellType.triangle)
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    V = functionspace(msh, P1)


    """
    =================================================================
    3. INITIAL CONDITIONS
    =================================================================
    """


    u0 = Function(V)                                        #Solution from the previous converged step
    


    def initial_circle(x):
        center_x, center_y = 0.5, 0.5
        r = np.sqrt((x[0] - center_x)**2 + (x[1] - center_y)**2)
        dist = r - 0.35
        return -np.tanh(dist / (np.sqrt(2) * eps))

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
        r_1 = 0.10  # Maak de druppels iets groter (bijv. 0.18 ipv 0.15) voor meer massa!
        r_2 = 0.10  
    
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
        return np.tanh(effective_dist / (np.sqrt(2) * 0.001))


    def random_noise(x):
        # Generereer ruis tussen -0.05 en +0.05 voor elk punt x
        rng = np.random.default_rng(42)
        return rng.uniform(-0.05, 0.05, x.shape[1])

    if ic == "random":
        u0.interpolate(random_noise)
      
    elif ic == "two_droplets":
        u0.interpolate(initial_two_droplets)

    elif ic == "square":
        u0.interpolate(initial_circle)
   
    
    
    u0.x.scatter_forward()

    



    """
    =================================================================
    4. Weak formulation of each linear elliptic problem 
    =================================================================
    """
    u = Function(V)  
    solution_previous_time = Function(V)                   
    solution_previous_iteration = Function(V)

    u_trial = ufl.TrialFunction(V)
    v_test = ufl.TestFunction(V)

    L_value = Function(V)
    
    
    newton_expr = dolfinx.fem.Expression(
        3 * solution_previous_iteration**2, 
        V.element.interpolation_points
    )

    if type_of_linearisation == "newton":
        L = 3*solution_previous_iteration**2
    elif type_of_linearisation == "L":
        L = 3


    F = (
        dt * ufl.inner(ufl.grad(u_trial), ufl.grad(v_test)) * ufl.dx 
        + (1 + (dt * L) / eps) * ufl.inner(u_trial, v_test) * ufl.dx 
        - (dt * L) / eps * ufl.inner(solution_previous_iteration, v_test) * ufl.dx 
        + (dt / eps) * ufl.inner(solution_previous_iteration**3, v_test) * ufl.dx 
        - ((dt / eps) + 1) * ufl.inner(solution_previous_time, v_test) * ufl.dx
    )


    a = ufl.lhs(F)
    f_linear = ufl.rhs(F)



    petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "petsc",
    }

    problem = LinearProblem(
        a, 
        f_linear, 
        u=u, 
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
    solver.setUp()  # <--- HIER vindt de kostbare LU-factorisatie plaats!

    # Pre-allocatie van de b-vector
    b = dolfinx.fem.petsc.assemble_vector(L_form)
    """
    =================================================================
    5. Output preparation
    =================================================================
    """


    # --- 1. Clean and Prepare the Output Directory ---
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
    # is done deleting and recreating the directory.
    msh.comm.Barrier()


    # --- 2. PyVista Mesh and Plotter Setup ---
    topology, cell_types, x = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(topology, cell_types, x)

    c_visual = Function(V)
    c_visual.x.array[:] = u.x.array

    grid.point_data["c"] = c_visual.x.array.real
    grid.set_active_scalars("c")

    # --- 3. Initialize the VTK Writer ---
    u.name = "c"
    vtk_filepath = os.path.join("graphs","output_solution.pvd")
    vtk_file = dolfinx.io.VTKFile(msh.comm, vtk_filepath, "w")


    """
    =================================================================
    6. Time stepping and iteration loop
    =================================================================
    """

    errors = []
    energies = []
    modified_energies = []
    iterations = []

    solution_previous_time.x.array[:] = u0.x.array[:]
    solution_previous_iteration.x.array[:] = u0.x.array[:]
    step = 1
    error = 1
    nb_of_iterations = 0
    while t < T:
        t += dt
        while error > error_threshold:
            if type_of_linearisation == "newton":
                L_value.interpolate(newton_expr)
                _ = problem.solve()
            else:
                L_value.x.array[:] = 3.0
                with b.localForm() as b_local:
                    b_local.set(0.0)
                assemble_vector(b, L_form)
                b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
                solver.solve(b, u.x.petsc_vec)
                u.x.scatter_forward()
           

            compiled_error = form(ufl.inner(u - solution_previous_iteration, u - solution_previous_iteration) * ufl.dx)
            error = np.sqrt(assemble_scalar(compiled_error))
            errors.append(error)
            print(error)

            compiled_energy = form((0.5*ufl.inner(ufl.grad(u), ufl.grad(u))+(0.25/eps)*(1-u**2)**2)*ufl.dx)
            energy = assemble_scalar(compiled_energy)
            energies.append(energy)
            print(energy)

            modified_energy_expr = (
                (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u)) + (0.25 / eps) * (1 - u**2)**2) * ufl.dx
                + ((1 /(2*eps)) +(1/(2*dt))) * ufl.inner(u - solution_previous_time, u - solution_previous_time) * ufl.dx
            )
            modified_energy = assemble_scalar(form(modified_energy_expr))
            modified_energies.append(modified_energy)
            print(modified_energy)

            solution_previous_iteration.x.array[:] = u.x.array[:]
            nb_of_iterations += 1
        
        solution_previous_time.x.array[:] = u.x.array[:]
        solution_previous_iteration.x.array[:] = u.x.array[:]

        iterations.append(nb_of_iterations)
        nb_of_iterations = 0

        vtk_file.write_function(u, t)

        error = 1
        step += 1
        print("step = " + str(step))

    

    """
    =================================================================
    7. Output generator
    =================================================================
    """

    vtk_file.close()
    errors_path = os.path.join("outputs", "errors.txt")
    energies_path = os.path.join("outputs", "energies.txt")
    iterations_path = os.path.join("outputs", "iterations.txt")

    # Write errors to errors.txt
    with open(errors_path, "w") as f:
        for error in errors:
            f.write(f"{error}\n")

    # Write energies to energies.txt
    with open(energies_path, "w") as f:
        for energy in energies:
            f.write(f"{energy}\n")
    vtk_file.close()

    with open(iterations_path, "w") as f:
        for iteration in iterations:
            f.write(f"{iteration}\n")



    return iterations, errors, energies, modified_energies



    

