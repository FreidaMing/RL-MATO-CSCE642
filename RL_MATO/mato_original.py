from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Tuple
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.cm import get_cmap
from matplotlib.patches import Patch
from scipy.ndimage import zoom, distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
@dataclass
class MaterialParams:
    Emax: np.ndarray
    cost: np.ndarray
    density: np.ndarray
    Emin: float
    v: float
    P: float
@dataclass
class GeometryParams:
    ngp: int
    noph: int
    els: float
    lx: float
    ly: float
    cutout_size: float
@dataclass
class OptimizationParams:
    NOI: int
    Tho: np.ndarray
    delta_T: float
    wComp: float
    wCostCon: float
    CostLimitRatio: float
    CostLimit: float
    VC0: np.ndarray
    Mu: np.ndarray
    nRelax: np.ndarray
    Gamma: np.ndarray
    dGamma: np.ndarray
    maxGamma: np.ndarray
    OrderingMargin: np.ndarray
    MinThickness: np.ndarray
    ThicknessBufferFactor: float
    ProjectionEvery: int
    ProjectionMargin: float
    PlotEvery: int
    PlotResult: int
def make_gaussian_point(ng: int) -> Tuple[np.ndarray, np.ndarray]:
    if ng == 1:
        return (np.array([0.0]), np.array([2.0]))
    if ng == 2:
        return (np.array([-0.577, 0.577]), np.array([1.0, 1.0]))
    if ng == 3:
        return (np.array([-0.774, 0.0, 0.774]), np.array([0.555, 0.888, 0.555]))
    if ng == 4:
        return (np.array([-0.861, -0.34, 0.34, 0.861]), np.array([0.348, 0.652, 0.652, 0.348]))
    if ng == 5:
        return (np.array([-0.906, -0.538, 0.0, 0.538, 0.906]), np.array([0.237, 0.478, 0.568, 0.478, 0.237]))
    raise ValueError(f'Unsupported number of Gauss points: {ng}')
def nodal_accumulate(el_nodes: np.ndarray, elem_values: np.ndarray, nn: int) -> np.ndarray:#el_nodes =[[0, 1, 4, 3],[1, 2, 5, 4],[3, 4, 7, 6]], 3 elements with 4 nodes(with their nodes id)
    out = np.zeros(nn, dtype=float)# nn is the number of nodes
    values = 0.25 * elem_values[:, None] * np.ones((el_nodes.shape[0], 4))# average the element value to the four nodes of each element
    np.add.at(out, el_nodes.ravel(), values.ravel())# accumulate the node info through the elements connected with it(not average)
    return out
def mesh_generation(lx: float, ly: float, els: float, noph: int, cutout_size: float) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    nelx = int(round(lx / els))
    nely = int(round(ly / els))
    nonx = nelx + 1
    nony = nely + 1
    x_node = np.linspace(0.0, lx, nonx)
    y_node = np.linspace(0.0, ly, nony)
    X, Y = np.meshgrid(x_node, y_node, indexing='xy')
    node_coord = np.column_stack([X.ravel(), Y.ravel()])
    nn = node_coord.shape[0]
    phi = 0.1 * np.ones((nn, noph), dtype=float)
    cutout_nodes = (node_coord[:, 0] >= lx - cutout_size) & (node_coord[:, 1] >= ly - cutout_size)
    phi[cutout_nodes, :] = -1.0
    el_nodes = []
    for iy in range(nely):
        for ix in range(nelx):
            n0 = iy * nonx + ix
            el_nodes.append([n0, n0 + 1, n0 + nonx, n0 + nonx + 1])
    el_nodes = np.asarray(el_nodes, dtype=int)
    noe = el_nodes.shape[0]
    ndof = 2 * nn
    edof_mat = np.empty((noe, 8), dtype=int)
    edof_mat[:, 0::2] = 2 * el_nodes
    edof_mat[:, 1::2] = 2 * el_nodes + 1
    node_rep = np.bincount(el_nodes.ravel(), minlength=nn)
    ic = np.arange(nn, dtype=int)
    return (ndof, noe, node_coord, edof_mat, el_nodes, node_rep, phi, ic, nelx, nely)
def transfer_phi_to_new_mesh(phi_old: np.ndarray,node_coord_old: np.ndarray,nelx_old: int,nely_old: int,node_coord_new: np.ndarray,gp: GeometryParams,) -> np.ndarray:
    x_old = np.linspace(0.0, gp.lx, nelx_old + 1)
    y_old = np.linspace(0.0, gp.ly, nely_old + 1)
    points_new = np.column_stack([node_coord_new[:, 1], node_coord_new[:, 0]])
    phi_new = np.zeros((node_coord_new.shape[0], phi_old.shape[1]),dtype=float,)
    for i in range(phi_old.shape[1]):
        phi_grid_old = phi_old[:, i].reshape((nely_old + 1, nelx_old + 1))
        interp = RegularGridInterpolator((y_old, x_old),phi_grid_old,method="linear",bounds_error=False,fill_value=None,)
        phi_new[:, i] = interp(points_new)
    return np.clip(phi_new, -1.0, 1.0)
def boundary_conditions_implementation(ndof: int,node_coord: np.ndarray,total_load_y: float,) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dis = np.full(ndof, np.nan, dtype=float)
    force = np.zeros(ndof, dtype=float)
    top_nodes = np.isclose(node_coord[:, 1], np.max(node_coord[:, 1]))
    fixed_nodes = np.where(top_nodes)[0]
    dis[2 * fixed_nodes] = 0.0
    dis[2 * fixed_nodes + 1] = 0.0
    right_nodes = np.isclose(node_coord[:, 0], np.max(node_coord[:, 0]))
    mid_y = (60.0 - 36.0) / 2.0
    load_nodes = np.where(right_nodes & (np.abs(node_coord[:, 1] - mid_y) < 1.0))[0]
    if load_nodes.size == 0:
        raise RuntimeError("No right-boundary load nodes were found.")
    force_per_node = total_load_y / load_nodes.size
    force[2 * load_nodes + 1] = force_per_node
    unknown_dofs = np.isnan(dis)
    known_dofs = ~unknown_dofs
    return (force, dis, fixed_nodes, unknown_dofs, known_dofs)
def plane_element_stiffness_calculation(ngp: int, els: float, v: float) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    eXcor = np.array([0.0, els, 0.0, els])
    eYcor = np.array([0.0, 0.0, els, els])
    emat = 1.0 / (1.0 - v ** 2) * np.array([[1.0, v, 0.0], [v, 1.0, 0.0], [0.0, 0.0, (1.0 - v) / 2.0]])
    bmat = np.zeros((3, 8), dtype=float)
    vole = 0.0
    ke = np.zeros((8, 8), dtype=float)
    gp, wgp = make_gaussian_point(ngp)
    for j, s in enumerate(gp):
        for k, r in enumerate(gp):
            N_r = 0.25 * np.array([-(1 - s), 1 - s, -(1 + s), 1 + s])
            N_s = 0.25 * np.array([-(1 - r), -(1 + r), 1 - r, 1 + r])
            X_r = N_r @ eXcor
            Y_r = N_r @ eYcor
            X_s = N_s @ eXcor
            Y_s = N_s @ eYcor
            jac = np.array([[X_r, Y_r], [X_s, Y_s]])
            N_X_Y = np.linalg.solve(jac, np.vstack([N_r, N_s]))
            bmat[:, :] = 0.0
            bmat[0, 0::2] = N_X_Y[0, :]
            bmat[1, 1::2] = N_X_Y[1, :]
            bmat[2, 0::2] = N_X_Y[1, :]
            bmat[2, 1::2] = N_X_Y[0, :]
            volg = np.linalg.det(jac) * wgp[k] * wgp[j]
            vole += volg
            ke += bmat.T @ emat @ bmat * volg
    return (ke, vole, bmat.copy(), emat)
def rd_t1_t2_generator(ngp: int, els: float) -> Tuple[np.ndarray, np.ndarray]:
    eXcor = np.array([0.0, els, 0.0, els])
    eYcor = np.array([0.0, 0.0, els, els])
    t1e = np.zeros((4, 4), dtype=float)
    t2e = np.zeros((4, 4), dtype=float)
    gp, wgp = make_gaussian_point(ngp)
    for j, s in enumerate(gp):
        for k, r in enumerate(gp):
            N = 0.25 * np.array([(1 - r) * (1 - s), (1 + r) * (1 - s), (1 - r) * (1 + s), (1 + r) * (1 + s)])
            N_r = 0.25 * np.array([-(1 - s), 1 - s, -(1 + s), 1 + s])
            N_s = 0.25 * np.array([-(1 - r), -(1 + r), 1 - r, 1 + r])
            X_r = N_r @ eXcor
            Y_r = N_r @ eYcor
            X_s = N_s @ eXcor
            Y_s = N_s @ eYcor
            jac = np.array([[X_r, Y_r], [X_s, Y_s]])
            N_X_Y = np.linalg.solve(jac, np.vstack([N_r, N_s]))
            volg = np.linalg.det(jac) * wgp[k] * wgp[j]
            t1e += np.outer(N, N) * volg
            t2e += N_X_Y.T @ N_X_Y * volg
    return (t1e, t2e)
def apply_cutout_phi(phi: np.ndarray, node_coord: np.ndarray, gp: GeometryParams) -> np.ndarray:
    cutout = ((node_coord[:, 0] >= gp.lx - gp.cutout_size) &(node_coord[:, 1] >= gp.ly - gp.cutout_size))
    phi[cutout, :] = -1.0
    return np.clip(phi, -1.0, 1.0)
def apply_fixed_phi(phi: np.ndarray, node_coord: np.ndarray, gp: GeometryParams) -> np.ndarray:
    right_width = 1.0  # preserve the original physical width when the mesh is refined
    right = (node_coord[:, 0] >= gp.lx - right_width) & (node_coord[:, 0] <= gp.lx) & (node_coord[:, 1] >= (gp.ly - gp.cutout_size) / 2.0 - 1.0) & (node_coord[:, 1] <= (gp.ly - gp.cutout_size) / 2.0 + 1.0)
    top = (node_coord[:, 0] >= 0.0) & (node_coord[:, 0] <= 24.0) & (node_coord[:, 1] >= gp.ly - gp.els) & (node_coord[:, 1] <= gp.ly)
    cutout = (node_coord[:, 0] >= gp.lx - gp.cutout_size) & (node_coord[:, 1] >= gp.ly - gp.cutout_size)
    phi[right, :] = np.array([1.0, 1.0, 1.0, 0.5, 0.05])
    # phi[top, :] = np.array([0.05, -0.45, -0.50, -0.55, -0.60])
    phi[cutout, :] = -1.0
    return np.clip(phi, -1.0, 1.0)
def enforce_phase_ordering(phi: np.ndarray,margins: np.ndarray) -> np.ndarray:
    out = phi.copy()
    margins = np.asarray(margins, dtype=float).ravel()
    for i in range(1, out.shape[1]):
        mask = out[:, i - 1] < 0.0
        out[mask, i] = (out[mask, i - 1]- margins[i - 1])
    return np.clip(out, -1.0, 1.0)
def max_ordering_violation(phi: np.ndarray, margins: np.ndarray) -> float:
    if phi.shape[1] <= 1:
        return 0.0
    margins = np.asarray(margins, dtype=float).ravel()
    worst = 0.0
    for i in range(1, phi.shape[1]):
        mask = phi[:, i - 1] < 0.0
        if not np.any(mask):
            continue
        target = np.clip(phi[mask, i - 1] - margins[i - 1],-1.0,1.0,)
        violation = phi[mask, i] - target
        worst = max(worst, float(np.max(violation)))
    return max(0.0, worst)
def enforce_actual_thickness_by_distance(
    phi: np.ndarray,
    mesh: dict,
    gp: GeometryParams,
    op: OptimizationParams,
) -> np.ndarray:
    """
    Enforce physical minimum thickness by GROWING the parent phase
    around the child phase, rather than eroding/deleting the child.
    Phase hierarchy:
        phi_(n-1) is inside phi_(n-2), ..., phi_1 is inside phi_0.
    Therefore the projection is applied from the innermost phase outward:
        phi_6 -> grow phi_5 -> grow phi_4 -> ... -> grow phi_0
    The mesh-dependent buffer is used as a numerical correction for the
    difference between nodal EDT distance and the approximate zero-level
    interface location.
    """
    nelx, nely = mesh["nelx"], mesh["nely"]
    noph = phi.shape[1]
    out = phi.copy()
    h = float(gp.els)
    buffer = float(op.ThicknessBufferFactor) * h
    # Innermost -> outermost
    for i in range(noph - 2, -1, -1):
        Tmin = float(op.MinThickness[i])
        if Tmin <= 0.0:
            continue
        parent = out[:, i].reshape((nely + 1, nelx + 1))
        child = out[:, i + 1].reshape((nely + 1, nelx + 1))
        child_inside = child > 0.0
        if not np.any(child_inside):
            continue
        # EDT is evaluated on ~child_inside:
        #   child nodes = 0
        #   points outside child = 1
        # Hence dist_to_child is the physical distance from points outside
        # the child to the nearest child node.
        dist_to_child = distance_transform_edt(
            ~child_inside,
            sampling=(h, h),
        )
        effective_Tmin = Tmin + buffer
        # Parent must occupy the child region and the required surrounding band.
        required_parent = dist_to_child <= effective_Tmin
        # Grow parent instead of shrinking child.
        parent[required_parent] = np.maximum(
            parent[required_parent],
            op.ProjectionMargin,
        )
        out[:, i] = parent.reshape(-1)
    # Restore the explicit hierarchical sign ordering after geometric growth.
    out = enforce_phase_ordering(out, op.OrderingMargin)
    return np.clip(out, -1.0, 1.0)
def apply_design_constraints(
    phi: np.ndarray,
    node_coord: np.ndarray,
    mesh: dict,
    gp: GeometryParams,
    op: OptimizationParams,
    enforce_thickness: bool,
) -> np.ndarray:
    """
    Apply the design constraints in a stable order.
    1) Restore prescribed terminal/cutout level-set values.
    2) Enforce explicit alloy ordering.
    3) When scheduled, enforce physical Tmin using parent growth.
    4) Re-enforce ordering.
    5) Restore exact fixed terminal values.
    6) Restore the cutout.
    The minimum-thickness projection is applied only once per scheduled
    projection event to avoid repeated/cascading geometric corrections.
    """
    out = apply_fixed_phi(phi, node_coord, gp)
    out = enforce_phase_ordering(out, op.OrderingMargin)
    if enforce_thickness:
        out = enforce_actual_thickness_by_distance(
            out,
            mesh,
            gp,
            op,
        )
        out = enforce_phase_ordering(out, op.OrderingMargin)
    # Fixed terminal values get final priority.
    out = apply_fixed_phi(out, node_coord, gp)
    # Cutout is always void.
    out = apply_cutout_phi(out, node_coord, gp)
    return np.clip(out, -1.0, 1.0)
def material_colors(noph: int) -> list[tuple[float, float, float]]:
    colors = [(0.000, 0.447, 0.698), (0.929, 0.694, 0.125), (0.850, 0.325, 0.098), (0.000, 0.620, 0.451), (0.000, 0.000, 0.000)]
    if noph > len(colors):
        cmap = get_cmap("tab20")
        colors.extend([cmap(i)[:3] for i in range(noph - len(colors))])
    return colors[:noph]
def plot_results(phi: np.ndarray, dis: np.ndarray, node_coord: np.ndarray, el_nodes: np.ndarray, edof_mat: np.ndarray, er_model: np.ndarray, bmat: np.ndarray, mp: MaterialParams, gp: GeometryParams, nelx: int, nely: int, material_names: list[str], iteration: int) -> None:
    colors = material_colors(gp.noph)
    scale = 4
    phi_fine = np.zeros((scale * (nely + 1), scale * (nelx + 1), gp.noph))
    for i in range(gp.noph):
        phi_grid = phi[:, i].reshape((nely + 1, nelx + 1))
        phi_fine[:, :, i] = zoom(phi_grid, scale, order=3)
    ny_f, nx_f = phi_fine.shape[:2]
    x_fine = np.linspace(0.0, gp.lx, nx_f)
    y_fine = np.linspace(0.0, gp.ly, ny_f)
    Xf, Yf = np.meshgrid(x_fine, y_fine)
    plt.figure(97)
    plt.clf()
    ax1 = plt.gca()
    for i in range(gp.noph):
        grid = phi_fine[:, :, i]
        zmin = float(np.nanmin(grid))
        zmax = float(np.nanmax(grid))
        if zmax <= 0.0:
            continue
        ax1.contourf(Xf, Yf, grid, levels=[0.0, zmax], colors=[colors[i]], alpha=1.0)
        if zmin < 0.0 < zmax:
            ax1.contour(Xf, Yf, grid, levels=[0.0], colors='black', linewidths=0.8)
    white_mask = phi_fine[:, :, 0] < 0.0
    ax1.contourf(Xf, Yf, white_mask.astype(float), levels=[0.5, 1.5], colors=['white'], alpha=1.0, zorder=10)
    if np.nanmin(phi_fine[:, :, 0]) < 0.0 < np.nanmax(phi_fine[:, :, 0]):
        ax1.contour(Xf, Yf, phi_fine[:, :, 0], levels=[0.0], colors='black', linewidths=2.0, zorder=20)
    patches = [Patch(facecolor=colors[i], edgecolor='black', label=material_names[i]) for i in range(gp.noph)]
    ax1.legend(handles=patches, loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=14)
    ax1.axis('off')
    ax1.set_aspect('equal')
    ax1.set_title(f'Multiphase Material Distribution, Iteration {iteration}', fontsize=18)
    plt.tight_layout()
    plt.pause(0.001)
    ux = dis[0::2]
    uy = dis[1::2]
    u_mag = np.sqrt(ux ** 2 + uy ** 2)
    has_material = np.any(phi > 0.0, axis=1)
    plt.figure(98)
    plt.clf()
    plt.scatter(node_coord[has_material, 0], node_coord[has_material, 1], c=u_mag[has_material], s=5)
    plt.colorbar()
    plt.title('Displacement Magnitude Contour')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('equal')
    plt.tight_layout()
    plt.pause(0.001)
    num_elements = el_nodes.shape[0]
    element_stress = np.zeros(num_elements, dtype=float)
    for elem in range(num_elements):
        dofs = edof_mat[elem, :]
        u_elem = dis[dofs]
        E = er_model[elem]
        v = mp.v
        emat = E / (1.0 - v ** 2) * np.array([[1.0, v, 0.0], [v, 1.0, 0.0], [0.0, 0.0, (1.0 - v) / 2.0]])
        strain = bmat @ u_elem
        stress = emat @ strain
        sxx, syy, txy = stress
        element_stress[elem] = np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * txy ** 2)
    has_material_node = np.any(phi > 0.0, axis=1)
    has_material_elem = np.any(has_material_node[el_nodes], axis=1)
    vertices = [node_coord[nodes, :] for nodes in el_nodes[has_material_elem, :]]
    colors = element_stress[has_material_elem]
    plt.figure(99)
    plt.clf()
    collection = PolyCollection(vertices, array=colors, edgecolors='none', cmap='jet')
    collection.set_clim(0.0, np.nanmax(colors))
    ax = plt.gca()
    ax.add_collection(collection)
    ax.autoscale_view()
    cbar = plt.colorbar(collection, ax=ax)
    cbar.set_label('Von Mises Stress')
    plt.title('Element Von Mises Stress Patch Contour')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('equal')
    plt.tight_layout()
    plt.pause(0.001)
def plot_convergence(compliance: np.ndarray, VC: np.ndarray, material_names: list[str], iteration: int) -> None:
    it = np.arange(1, iteration + 1)
    plt.figure(100)
    plt.clf()
    plt.plot(it, compliance[:iteration], linewidth=2.0, label='Compliance')
    if iteration >= 281:
        plt.axvline(280.5, linestyle='--', linewidth=1.2, label='els: 0.50 -> 0.25')
    if iteration >= 286:
        plt.axvline(285.5, linestyle='--', linewidth=1.2, label='els: 0.25 -> 0.20')
    plt.xlabel('Iteration')
    plt.ylabel('Compliance')
    plt.title(f'Compliance Convergence, Iteration {iteration}')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.pause(0.001)
    plt.figure(101)
    plt.clf()
    colors = material_colors(VC.shape[0])
    for i in range(VC.shape[0]):
        plt.plot(it, VC[i, :iteration], linewidth=2.0, color=colors[i], label=material_names[i])
    if iteration >= 281:
        plt.axvline(280.5, linestyle='--', linewidth=1.2, label='els: 0.50 -> 0.25')
    if iteration >= 286:
        plt.axvline(285.5, linestyle='--', linewidth=1.2, label='els: 0.25 -> 0.20')
    plt.xlabel('Iteration')
    plt.ylabel('Volume Fraction')
    plt.title(f'Material Phase Volume Convergence, Iteration {iteration}')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.pause(0.001)
def main() -> None:
    start_time = time.time()
    mp = MaterialParams(Emax=np.array([68.405142683649, 96.090699492646, 132.727000433091, 170.348605626284, 218.414597967840]), cost=np.array([8.099772214979, 41.471075156649, 90.889586586910, 124.638634879095, 167.624706738279]), density=np.array([2.699682251058, 3.767833520692, 5.986902077024, 6.887493667942, 8.375090854609]), Emin=0.001, v=0.3, P=1.5)
    gp = GeometryParams(ngp=4, noph=5, els=0.5, lx=60.0, ly=60.0, cutout_size=36.0)
    total_load_y = -300.0
    # Basic consistency checks for the five-material setup.
    assert len(mp.Emax) == gp.noph
    assert len(mp.cost) == gp.noph
    assert len(mp.density) == gp.noph
    op = OptimizationParams(
        NOI=300,
        Tho=0.8 * np.ones(5, dtype=float),
        delta_T=0.1,
        wComp=1.0,
        wCostCon=0.1,
        CostLimitRatio=0.8,
        CostLimit=np.nan,
        # Augmented-Lagrangian target phase volumes, matching the MATLAB baseline.
        # Assumption for the 5-material system:
        # keep the original outer/inner target pattern and assign 0.01
        # to each newly inserted intermediate phase.
        VC0=np.array([0.15, 0.01, 0.01, 0.01, 0.15]),
        Mu=20.0 * np.ones(5, dtype=float),
        nRelax=40 * np.ones(5, dtype=int),
        Gamma=np.ones(5, dtype=float),
        dGamma=0.05 * np.ones(5, dtype=float),
        maxGamma=15.0 * np.ones(5, dtype=float),
        # Same conditional ordering offset as the no-thickness/MATLAB baseline.
        OrderingMargin=0.5 * np.ones(4, dtype=float),
        # Physical minimum thickness between adjacent alloy interfaces.
        MinThickness=0.45 * np.ones(4, dtype=float),
        # Global mesh-dependent buffer used by the physical thickness projection.
        # buffer = ThicknessBufferFactor * els
        ThicknessBufferFactor=0.5,
        ProjectionEvery=5,
        ProjectionMargin=0.05,
        PlotEvery=5,
        PlotResult=1,)
    ndof, noe, node_coord, edof_mat, el_nodes, node_rep, phi, ic, nelx, nely = mesh_generation(gp.lx, gp.ly, gp.els, gp.noph, gp.cutout_size)
    mesh = {'nelx': nelx, 'nely': nely}
    phi = apply_design_constraints(phi, node_coord, mesh, gp, op, enforce_thickness=True)
    force, dis, fixed_nodes, unknown_dofs, known_dofs = boundary_conditions_implementation(ndof, node_coord, total_load_y)
    print(f'Initial total vertical load: {np.sum(force[1::2]):.2f}')
    nn = node_coord.shape[0]
    iK = np.repeat(edof_mat, 8, axis=1).ravel()
    jK = np.tile(edof_mat, (1, 8)).ravel()
    ke, vole, bmat, emat = plane_element_stiffness_calculation(gp.ngp, gp.els, mp.v)
    t1e, t2e = rd_t1_t2_generator(gp.ngp, gp.els)
    iT = np.repeat(el_nodes, 4, axis=1).ravel()
    jT = np.tile(el_nodes, (1, 4)).ravel()
    st1 = np.tile(t1e.ravel(), noe)
    st2 = np.tile(t2e.ravel(), noe)
    T1 = sp.coo_matrix((st1, (iT, jT)), shape=(nn, nn)).tocsr()
    T2 = sp.coo_matrix((st2, (iT, jT)), shape=(nn, nn)).tocsr()
    grid_1d = np.linspace(-1.0, 1.0, 20)
    r_grid, s_grid = np.meshgrid(grid_1d, grid_1d, indexing='xy')
    r = r_grid.ravel()
    s = s_grid.ravel()
    ns = r.size
    N1 = 0.25 * (1 - r) * (1 - s)
    N2 = 0.25 * (1 + r) * (1 - s)
    N3 = 0.25 * (1 - r) * (1 + s)
    N4 = 0.25 * (1 + r) * (1 + s)
    hphie = np.zeros((ns, noe, gp.noph), dtype=bool)
    vlfe = np.zeros((gp.noph, noe), dtype=float)
    vlfe_phi = np.zeros((gp.noph, noe, gp.noph), dtype=float)
    VC = np.zeros((gp.noph, op.NOI), dtype=float)
    compliance = np.zeros(op.NOI, dtype=float)
    volume_target_error = np.zeros((gp.noph, op.NOI), dtype=float)
    # Augmented-Lagrangian state variables.  These evolve during optimization.
    Lambda = np.zeros(gp.noph, dtype=float)
    Gamma = op.Gamma.copy()
    VC_initial = None
    material_names = ['Al1199', 'Al78Cr1Ni19Fe2', 'Al51Cr7Nb2Ni31Fe8Mo1', 'Al27Cr12Nb3Ni44Fe12Mo2', 'Inconel718']
    for opc in range(op.NOI):
        if opc in (280, 285):
            old_els = gp.els
            new_els = 0.25 if opc == 280 else 0.2
            print("=" * 72)
            print(f"Refining mesh before iteration {opc + 1}: "
            f"els {old_els:.3f} -> {new_els:.3f}")
            phi_old = phi.copy()
            node_coord_old = node_coord.copy()
            nelx_old = nelx
            nely_old = nely
            gp.els = new_els
            (ndof,noe,node_coord,edof_mat,el_nodes,node_rep,_phi_unused,ic,nelx,nely,) = mesh_generation(gp.lx,gp.ly,gp.els,gp.noph,gp.cutout_size,)
            mesh = {"nelx": nelx, "nely": nely}
            phi = transfer_phi_to_new_mesh(
                phi_old, node_coord_old, nelx_old, nely_old, node_coord, gp
            )
            phi = apply_design_constraints(phi, node_coord, mesh, gp, op, enforce_thickness=True)
            force, dis, fixed_nodes, unknown_dofs, known_dofs = boundary_conditions_implementation(ndof, node_coord, total_load_y)
            print(f'Refined-mesh total vertical load: '
                f'{np.sum(force[1::2]):.2f}')
            nn = node_coord.shape[0]
            iK = np.repeat(edof_mat, 8, axis=1).ravel()
            jK = np.tile(edof_mat, (1, 8)).ravel()
            ke, vole, bmat, emat = plane_element_stiffness_calculation(gp.ngp,gp.els,mp.v,)
            t1e, t2e = rd_t1_t2_generator(gp.ngp, gp.els)
            iT = np.repeat(el_nodes, 4, axis=1).ravel()
            jT = np.tile(el_nodes, (1, 4)).ravel()
            st1 = np.tile(t1e.ravel(), noe)
            st2 = np.tile(t2e.ravel(), noe)
            T1 = sp.coo_matrix((st1, (iT, jT)),shape=(nn, nn),).tocsr()
            T2 = sp.coo_matrix((st2, (iT, jT)),shape=(nn, nn),).tocsr()
            hphie = np.zeros((ns, noe, gp.noph), dtype=bool)
            vlfe = np.zeros((gp.noph, noe), dtype=float)
            vlfe_phi = np.zeros((gp.noph, noe, gp.noph),dtype=float,)
            print(f"Refined mesh: els={gp.els}, "
                f"nelx={nelx}, nely={nely}, "
                f"elements={noe}, nodes={nn}, dofs={ndof}")
            print(f"Physical minimum thickness: {op.MinThickness}")
            print(f"Thickness buffer factor: {op.ThicknessBufferFactor}")
            print(f"Current physical buffer: {op.ThicknessBufferFactor * gp.els:.4f}")
            print(f"Ordering offset: {op.OrderingMargin}")
            print("Hierarchical phase ordering: ON")
            print("Minimum-thickness enforcement: ON")
            print("=" * 72)
        for i in range(gp.noph):
            p1 = phi[el_nodes[:, 0], i]
            p2 = phi[el_nodes[:, 1], i]
            p3 = phi[el_nodes[:, 2], i]
            p4 = phi[el_nodes[:, 3], i]
            phi_sample = (N1[:, None] * p1[None, :]+ N2[:, None] * p2[None, :]+ N3[:, None] * p3[None, :]+ N4[:, None] * p4[None, :])
            hphie[:, :, i] = phi_sample > 0.0
        vlfe[:, :] = 0.0
        vlfe_phi[:, :, :] = 0.0
        for i in range(gp.noph):
            if i < gp.noph - 1:
                cond = np.sum(hphie[:, :, :i + 1], axis=2) + ~hphie[:, :, i + 1]
                vlfe[i, :] = np.sum(cond == i + 2, axis=0) / ns
                for j in range(i + 1):
                    if i == 0 and j == 0:
                        vlfe_phi[0, :, 0] = np.sum(~hphie[:, :, 1], axis=0) / ns
                    else:
                        ind = [q for q in range(i + 1) if q != j]
                        cond = np.sum(hphie[:, :, ind], axis=2) + ~hphie[:, :, i + 1]
                        vlfe_phi[i, :, j] = np.sum(cond == i, axis=0) / ns
                cond = np.sum(hphie[:, :, :i + 1], axis=2)
                vlfe_phi[i, :, i + 1] = -np.sum(cond == i + 1, axis=0) / ns
            else:
                cond = np.sum(hphie[:, :, :i + 1], axis=2)
                vlfe[i, :] = np.sum(cond == i + 1, axis=0) / ns
                for j in range(i + 1):
                    ind = [q for q in range(i + 1) if q != j]
                    cond = np.sum(hphie[:, :, ind], axis=2)
                    vlfe_phi[i, :, j] = np.sum(cond == i, axis=0) / ns
            VC[i, opc] = np.sum(vlfe[i, :]) / noe
        er_model = (vlfe ** mp.P).T @ mp.Emax + (1.0 - np.sum(vlfe, axis=0)) * mp.Emin
        sK = (ke.ravel()[None, :] * er_model[:, None]).ravel()
        K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsr()
        K = 0.5 * (K + K.T)
        dis[unknown_dofs] = spla.spsolve(K[unknown_dofs, :][:, unknown_dofs], force[unknown_dofs])
        Ue = dis[edof_mat]
        unit_elem_energy = 0.5 * np.sum(Ue @ ke.T * Ue, axis=1)
        elem_comp = unit_elem_energy * er_model
        compliance[opc] = np.sum(elem_comp)
        # ---------------------------------------------------------------
        # Augmented-Lagrangian phase-volume control
        # ---------------------------------------------------------------
        # The MATLAB baseline targets VC0 rather than merely imposing an upper
        # bound. During the first nRelax iterations, Lambda is ramped smoothly
        # from the initial phase volumes toward the target. Afterwards Lambda
        # and Gamma are updated iteratively.
        if VC_initial is None:
            VC_initial = VC[:, opc].copy()
        iter_number = opc + 1  # MATLAB iteration index is 1-based
        for k in range(gp.noph):
            if iter_number < op.nRelax[k]:
                Lambda[k] = op.Mu[k] * (
                    VC[k, opc] - VC_initial[k]
                    + (VC_initial[k] - op.VC0[k]) * iter_number / op.nRelax[k]
                )
            else:
                Lambda[k] = Lambda[k] + Gamma[k] * (VC[k, opc] - op.VC0[k])
                Gamma[k] = min(Gamma[k] + op.dGamma[k], op.maxGamma[k])
        volume_target_error[:, opc] = VC[:, opc] - op.VC0
        # Sum Lambda_k * dVC_k/dphi_i over all material phases k.
        # Shape: (noe, noph), one element-wise volume sensitivity for each
        # level-set field.
        VC_phi_total = np.sum(Lambda[:, None, None] * vlfe_phi, axis=0)
        er_model_phi = mp.P * np.sum(
            vlfe_phi
            * (vlfe ** (mp.P - 1.0))[:, :, None]
            * mp.Emax[:, None, None],
            axis=0,
        )
        for i in range(gp.noph):
            elem_comp_phi = -unit_elem_energy * er_model_phi[:, i]
            comp_phi = nodal_accumulate(el_nodes, elem_comp_phi, nn)
            comp_phi_n = comp_phi / max(np.mean(np.abs(comp_phi)), 1e-12)
            # Augmented-Lagrangian volume sensitivity.  As in the MATLAB
            # baseline, this term is added directly (not normalized).
            area_phi = nodal_accumulate(el_nodes, VC_phi_total[:, i], nn)
            vraw = op.wComp * comp_phi_n + area_phi
            T = T1 / op.delta_T + op.Tho[i] * T2
            rhs = T1 @ (phi[:, i] / op.delta_T - vraw)
            phi[:, i] = spla.spsolve(T, rhs)
            phi[:, i] = np.clip(phi[:, i], -1.0, 1.0)
        # Re-apply prescribed terminal values and explicit ordering every
        # iteration, matching the no-thickness baseline. Add the physical
        # Tmin projection every ProjectionEvery iterations.
        do_thickness_projection = (op.ProjectionEvery > 0
            and (opc + 1) % op.ProjectionEvery == 0)
        phi = apply_design_constraints(phi,node_coord,mesh,gp,op,enforce_thickness=do_thickness_projection,)
        if op.PlotResult == 1 and ((opc + 1) % op.PlotEvery == 0 or opc == 0 or opc == op.NOI - 1):
            plot_results(phi, dis, node_coord, el_nodes, edof_mat, er_model, bmat, mp, gp, nelx, nely, material_names, opc + 1)
            plot_convergence(compliance, VC, material_names, opc + 1)
        total_cost = VC[:, opc] @ mp.cost
        total_mass = VC[:, opc] @ mp.density
        print(f'opc: {opc + 1}')
        print(f'Volumes: {np.array2string(VC[:, opc], precision=4)}')
        print(f'Compliance: {compliance[opc]:.4f}')
        phase_reports = []
        for k in range(gp.noph):
            phase_reports.append(
                f'Alloy {k} V={VC[k, opc]:.4f}, '
                f'Vtarget={op.VC0[k]:.4f}, '
                f'error={volume_target_error[k, opc]:+.4e}, '
                f'Lambda={Lambda[k]:+.4e}, '
                f'Gamma={Gamma[k]:.4f}'
            )
        print('Augmented-Lagrangian Volume Targets: ' + ' | '.join(phase_reports))
        print(f'L2 Volume Target Error: {np.linalg.norm(volume_target_error[:, opc]):.4e}')
        print(f'Ordering margins: {op.OrderingMargin}')
        print(f'Max Ordering-Margin Violation: {max_ordering_violation(phi, op.OrderingMargin):.3e}')
        print(f'Minimum thickness targets: {op.MinThickness}')
        print(f'Thickness buffer factor: {op.ThicknessBufferFactor:.3f}')
        print(f'Current physical buffer: {op.ThicknessBufferFactor * gp.els:.4f}')
        print(f'Thickness projection every: {op.ProjectionEvery} iterations')
        print(f'Total Mass: {total_mass:.2f}')
    elapsed = time.time() - start_time
    print(f'Total execution time: {elapsed:.2f} seconds')
    if op.PlotResult == 1:
        plt.show()
if __name__ == '__main__':
    main()
