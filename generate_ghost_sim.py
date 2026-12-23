#!/usr/bin/env python3
"""
generate_ghost_sim.py — Pure mathematical & robotics live SVG animation
for GitHub Profile README (zero JS, SMIL + CSS keyframes, 60fps vector HUD).

Panels:
  01 // SE(2) EKF-SLAM, 2D Raycasted Visibility FoV & Non-Linear MPC
  02 // Non-Convex Optimization (BFGS vs. Momentum vs. Saddle-Escape Annealing)
  03 // SO(3) Projective Pinhole Camera Orbit of the 3D Lorenz Strange Attractor
"""

import math
import xml.etree.ElementTree as ET
import numpy as np
import scipy.optimize as opt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def chamfer_rect(cx, cy, w, h, c=8.0):
    hw, hh = w / 2.0, h / 2.0
    return np.array([
        [cx - hw + c, cy - hh],
        [cx + hw - c, cy - hh],
        [cx + hw,     cy - hh + c],
        [cx + hw,     cy + hh - c],
        [cx + hw - c, cy + hh],
        [cx - hw + c, cy + hh],
        [cx - hw,     cy + hh - c],
        [cx - hw,     cy - hh + c],
    ])


def ray_segment_intersect(ox, oy, dx, dy, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    denom = dx * vy - dy * vx
    if abs(denom) < 1e-9:
        return float('inf')
    qpx, qpy = ax - ox, ay - oy
    t = (qpx * vy - qpy * vx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t > 1e-4 and -1e-6 <= u <= 1.0 + 1e-6:
        return t
    return float('inf')


def cast_ray(ox, oy, angle, max_range, segments):
    dx, dy = math.cos(angle), math.sin(angle)
    best_t = max_range
    for (ax, ay, bx, by) in segments:
        t = ray_segment_intersect(ox, oy, dx, dy, ax, ay, bx, by)
        if t < best_t:
            best_t = t
    return ox + best_t * dx, oy + best_t * dy, best_t


def catmull_rom_to_bezier_path(pts_2d, closed=False):
    pts = np.asarray(pts_2d)
    M = len(pts)
    cmds = [f"M{pts[0,0]:.1f},{pts[0,1]:.1f}"]
    count = M if closed else M - 1
    for i in range(count):
        p0 = pts[(i - 1) % M] if closed or i > 0 else pts[0]
        p1 = pts[i]
        p2 = pts[(i + 1) % M]
        p3 = pts[(i + 2) % M] if closed or (i + 2) < M else pts[-1]
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        cmds.append(f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}")
    if closed:
        cmds.append("Z")
    return "".join(cmds)


# ==============================================================================
# PANEL 1: SE(2) EKF-SLAM + 2D LIDAR RAYCASTING + MINIMUM-JERK NMPC
# ==============================================================================
def build_panel1():
    X0, X1 = 22.0, 530.0
    Y0, Y1 = 60.0, 478.0

    obstacles_meta = np.array([
        [160.0, 269.0, 70.0, 66.0, 10.0],
        [392.0, 269.0, 70.0, 66.0, 10.0],
        [276.0, 132.0, 84.0, 34.0, 8.0],
        [276.0, 406.0, 84.0, 34.0, 8.0],
        [470.0, 124.0, 38.0, 38.0, 7.0],
        [82.0,  414.0, 38.0, 38.0, 7.0],
    ])
    obstacles = [chamfer_rect(*m) for m in obstacles_meta]

    segments = [
        (X0, Y0, X1, Y0), (X1, Y0, X1, Y1),
        (X1, Y1, X0, Y1), (X0, Y1, X0, Y0),
    ]
    for poly in obstacles:
        M = len(poly)
        for i in range(M):
            a, b = poly[i], poly[(i + 1) % M]
            segments.append((a[0], a[1], b[0], b[1]))

    landmarks = np.array([
        [125.0, 236.0], [195.0, 236.0], [125.0, 302.0], [195.0, 302.0],
        [357.0, 236.0], [427.0, 236.0], [357.0, 302.0], [427.0, 302.0],
        [234.0, 149.0], [318.0, 149.0],
        [234.0, 389.0], [318.0, 389.0],
        [451.0, 143.0], [101.0, 395.0],
        [72.0,  118.0], [480.0, 420.0],
    ])

    N = 56
    t_grid = np.linspace(0, 2 * np.pi, N, endpoint=False)
    x_seed = 276.0 + 206.0 * np.cos(t_grid)
    y_seed = 269.0 + 134.0 * np.sin(2.0 * t_grid)
    P0 = np.column_stack([x_seed, y_seed]).ravel()

    cx_arr = obstacles_meta[:, 0][None, :]
    cy_arr = obstacles_meta[:, 1][None, :]
    hw_arr = (obstacles_meta[:, 2] / 2.0)[None, :]
    hh_arr = (obstacles_meta[:, 3] / 2.0)[None, :]

    def traj_cost(P_flat):
        P = P_flat.reshape(N, 2)
        Pp1 = np.roll(P, -1, axis=0)
        Pm1 = np.roll(P, 1, axis=0)
        Pp2 = np.roll(P, -2, axis=0)
        vel = Pp1 - P
        acc = Pp1 - 2.0 * P + Pm1
        jerk = Pp2 - 3.0 * Pp1 + 3.0 * P - Pm1
        speeds = np.hypot(vel[:, 0], vel[:, 1])

        cost = (
            1.5 * np.sum(acc ** 2)
            + 5.5 * np.sum(jerk ** 2)
            + 6.0 * np.sum((speeds - 27.4) ** 2)
        )
        dx = np.maximum(0.0, np.abs(P[:, 0:1] - cx_arr) - hw_arr)
        dy = np.maximum(0.0, np.abs(P[:, 1:2] - cy_arr) - hh_arr)
        pen = np.maximum(0.0, 33.0 - np.hypot(dx, dy))
        cost += 160.0 * np.sum(pen ** 3)

        wm = 26.0
        cost += 160.0 * np.sum(np.maximum(0.0, (X0 + wm) - P[:, 0]) ** 3)
        cost += 160.0 * np.sum(np.maximum(0.0, P[:, 0] - (X1 - wm)) ** 3)
        cost += 160.0 * np.sum(np.maximum(0.0, (Y0 + wm) - P[:, 1]) ** 3)
        cost += 160.0 * np.sum(np.maximum(0.0, P[:, 1] - (Y1 - wm)) ** 3)
        return cost

    res = opt.minimize(traj_cost, P0, method='L-BFGS-B', options={'maxiter': 180})
    P = res.x.reshape(N, 2)

    vel = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    headings = np.arctan2(vel[:, 1], vel[:, 0])

    Sigma = np.diag([65.0, 65.0])
    R_range, R_bear = 115.0, 0.032
    FOV_HALF = math.radians(53.0)
    MAX_RANGE = 154.0

    ekf_ellipses = []
    vis_matrix = np.zeros((N, len(landmarks)), dtype=bool)

    for loop in range(2):
        for k in range(N):
            rx, ry = P[k]
            th = headings[k]
            c, s = math.cos(th), math.sin(th)
            R_rot = np.array([[c, -s], [s, c]])
            Sigma = Sigma + R_rot @ np.diag([42.0, 20.0]) @ R_rot.T

            for j, (lx, ly) in enumerate(landmarks):
                dist = math.hypot(lx - rx, ly - ry)
                if dist > MAX_RANGE or dist < 6.0:
                    continue
                ang = math.atan2(ly - ry, lx - rx)
                diff = (ang - th + math.pi) % (2 * math.pi) - math.pi
                if abs(diff) <= FOV_HALF:
                    _, _, t_hit = cast_ray(rx, ry, ang, dist + 2.0, segments)
                    if t_hit >= dist - 2.5:
                        if loop == 1:
                            vis_matrix[k, j] = True
                        dx, dy = lx - rx, ly - ry
                        H = np.array([
                            [-dx / dist, -dy / dist],
                            [dy / (dist ** 2), -dx / (dist ** 2)]
                        ])
                        S = H @ Sigma @ H.T + np.diag([R_range, R_bear])
                        K = Sigma @ H.T @ np.linalg.inv(S)
                        Sigma = (np.eye(2) - K @ H) @ Sigma

            eigvals, eigvecs = np.linalg.eigh(Sigma)
            eigvals = np.clip(eigvals, 20.0, 350.0)
            Sigma = eigvecs @ np.diag(eigvals) @ eigvecs.T

            if loop == 1:
                ang_e = np.linspace(0, 2 * np.pi, 11)[:-1]
                circle = np.vstack([np.cos(ang_e), np.sin(ang_e)])
                L_chol = eigvecs @ np.diag(2.2 * np.sqrt(eigvals))
                ell_pts = (L_chol @ circle).T + P[k]
                ekf_ellipses.append(catmull_rom_to_bezier_path(ell_pts, closed=True))

    NUM_RAYS = 15
    ray_offsets = np.linspace(-FOV_HALF, FOV_HALF, NUM_RAYS)

    fov_poly_frames, rays_frames, hits_frames = [], [], []
    mpc_frames, odom_tail_frames, rover_frames, ekf_frames = [], [], [], []
    mpc_tip_cx, mpc_tip_cy = [], []
    slam_link_frames = [[] for _ in range(len(landmarks))]
    lm_opacities = [[] for _ in range(len(landmarks))]

    for idx in range(N + 1):
        k = idx % N
        rx, ry = P[k]
        th = headings[k]

        hit_pts, ray_cmds, hit_cmds = [], [], []
        for off in ray_offsets:
            ang = th + off
            hx, hy, _ = cast_ray(rx, ry, ang, MAX_RANGE, segments)
            hit_pts.append((hx, hy))
            ray_cmds.append(f"M{rx:.1f},{ry:.1f}L{hx:.1f},{hy:.1f}")
            hit_cmds.append(f"M{hx-2.2:.1f},{hy:.1f}L{hx+2.2:.1f},{hy:.1f}M{hx:.1f},{hy-2.2:.1f}L{hx:.1f},{hy+2.2:.1f}")

        poly_cmds = [f"M{rx:.1f},{ry:.1f}"] + [f"L{hx:.1f},{hy:.1f}" for (hx, hy) in hit_pts] + ["Z"]
        fov_poly_frames.append("".join(poly_cmds))
        rays_frames.append("".join(ray_cmds))
        hits_frames.append("".join(hit_cmds))

        # Recent odometry trail (11 steps behind)
        tail_idx = [(k - h) % N for h in range(11, -1, -1)]
        odom_tail_frames.append(catmull_rom_to_bezier_path(P[tail_idx], closed=False))

        # NMPC predicted horizon (12 steps ahead)
        horizon_idx = [(k + h) % N for h in range(0, 13)]
        mpc_pts = P[horizon_idx]
        mpc_frames.append(catmull_rom_to_bezier_path(mpc_pts, closed=False))
        mpc_tip_cx.append(f"{mpc_pts[-1,0]:.1f}")
        mpc_tip_cy.append(f"{mpc_pts[-1,1]:.1f}")

        c, s = math.cos(th), math.sin(th)
        local_rover = np.array([[11.5, 0.0], [-7.5, 6.8], [-3.8, 0.0], [-7.5, -6.8]])
        rot_rover = np.column_stack([
            rx + local_rover[:, 0] * c - local_rover[:, 1] * s,
            ry + local_rover[:, 0] * s + local_rover[:, 1] * c,
        ])
        rover_frames.append(
            f"M{rot_rover[0,0]:.1f},{rot_rover[0,1]:.1f}"
            f"L{rot_rover[1,0]:.1f},{rot_rover[1,1]:.1f}"
            f"L{rot_rover[2,0]:.1f},{rot_rover[2,1]:.1f}"
            f"L{rot_rover[3,0]:.1f},{rot_rover[3,1]:.1f}Z"
        )

        ekf_frames.append(ekf_ellipses[k])

        for j, (lx, ly) in enumerate(landmarks):
            if vis_matrix[k, j]:
                slam_link_frames[j].append(f"M{rx:.1f},{ry:.1f}L{lx:.1f},{ly:.1f}")
                lm_opacities[j].append("1")
            else:
                slam_link_frames[j].append(f"M{lx:.1f},{ly:.1f}L{lx:.1f},{ly:.1f}")
                lm_opacities[j].append("0.18")

    return {
        "obstacles": obstacles,
        "landmarks": landmarks,
        "ref_track": catmull_rom_to_bezier_path(P, closed=True),
        "fov_poly": ";".join(fov_poly_frames),
        "rays": ";".join(rays_frames),
        "hits": ";".join(hits_frames),
        "odom_tail": ";".join(odom_tail_frames),
        "mpc": ";".join(mpc_frames),
        "mpc_tip_cx": ";".join(mpc_tip_cx),
        "mpc_tip_cy": ";".join(mpc_tip_cy),
        "rover": ";".join(rover_frames),
        "ekf": ";".join(ekf_frames),
        "slam_links": [";".join(fr) for fr in slam_link_frames],
        "lm_opacities": [";".join(op) for op in lm_opacities],
    }


# ==============================================================================
# PANEL 2: NON-CONVEX OPTIMIZATION (CURVED VALLEY + SADDLE ESCAPE TO GLOBAL x*)
# ==============================================================================
def build_panel2():
    PX0, PX1 = 554.0, 940.0
    PY0, PY1 = 60.0, 248.0
    UX0, UX1 = -2.3, 2.3
    UY0, UY1 = -1.35, 1.35

    def to_px(u, v):
        x = PX0 + (u - UX0) / (UX1 - UX0) * (PX1 - PX0)
        y = PY1 - (v - UY0) / (UY1 - UY0) * (PY1 - PY0)
        return x, y

    # Curved banana-valley surface with:
    # - Upper-left entry channel around (-1.6, 0.85) sloping EAST above a central ridge
    # - Deceptive local minimum at (-1.20, -0.62)
    # - Deep global minimum x* at (1.15, -0.36)
    def f_obj(u, v):
        quad = 0.18 * (u ** 2 + 1.35 * v ** 2) - 0.16 * u
        global_well = -2.25 * np.exp(-((u - 1.15) ** 2 / 0.72 + (v + 0.36) ** 2 / 0.48))
        local_well = -1.05 * np.exp(-((u + 1.22) ** 2 / 0.34 + (v + 0.62) ** 2 / 0.28))
        # Curved banana valley connecting (-1.7, 0.85) -> (0.0, 0.55) -> (1.15, -0.36)
        v_arc = 0.58 - 0.28 * (u + 0.35) ** 2
        banana = -0.82 * np.exp(-((v - v_arc) ** 2) / 0.22)
        # Ridge separating local trap (-1.22, -0.62) from upper banana channel
        barrier = 0.95 * np.exp(-((u + 0.45) ** 2 / 0.45 + (v + 0.05) ** 2 / 0.16))
        return quad + global_well + local_well + banana + barrier

    res_glob = opt.minimize(lambda z: f_obj(z[0], z[1]), [1.15, -0.36])
    u_star, v_star = res_glob.x
    f_star = res_glob.fun

    res_loc = opt.minimize(lambda z: f_obj(z[0], z[1]), [-1.22, -0.62])
    u_loc, v_loc = res_loc.x

    ug = np.linspace(UX0, UX1, 130)
    vg = np.linspace(UY0, UY1, 90)
    U, V = np.meshgrid(ug, vg)
    Z = f_obj(U, V)

    levels = np.linspace(f_star + 0.08, 1.25, 13)
    fig, ax = plt.subplots()
    cs = ax.contour(U, V, Z, levels=levels)
    contour_paths = []
    for lvl_idx, segs in enumerate(cs.allsegs):
        d_parts = []
        for seg in segs:
            if len(seg) < 3:
                continue
            step = max(1, len(seg) // 32)
            pts_sub = seg[::step]
            if not np.allclose(pts_sub[-1], seg[-1]):
                pts_sub = np.vstack([pts_sub, seg[-1]])
            px_pts = np.column_stack(to_px(pts_sub[:, 0], pts_sub[:, 1]))
            cmds = [f"M{px_pts[0,0]:.1f},{px_pts[0,1]:.1f}"] + [
                f"L{p[0]:.1f},{p[1]:.1f}" for p in px_pts[1:]
            ]
            d_parts.append("".join(cmds))
        if d_parts:
            contour_paths.append((lvl_idx / max(1, len(levels) - 1), "".join(d_parts)))
    plt.close(fig)

    def grad_f(u, v, eps=1e-4):
        gx = (f_obj(u + eps, v) - f_obj(u - eps, v)) / (2 * eps)
        gy = (f_obj(u, v + eps) - f_obj(u, v - eps)) / (2 * eps)
        return np.array([gx, gy])

    def hess_f(u, v, eps=1e-3):
        f0 = f_obj(u, v)
        hxx = (f_obj(u + eps, v) - 2 * f0 + f_obj(u - eps, v)) / (eps ** 2)
        hyy = (f_obj(u, v + eps) - 2 * f0 + f_obj(u, v - eps)) / (eps ** 2)
        hxy = (
            f_obj(u + eps, v + eps) - f_obj(u + eps, v - eps)
            - f_obj(u - eps, v + eps) + f_obj(u - eps, v - eps)
        ) / (4 * eps ** 2)
        return np.array([[hxx, hxy], [hxy, hyy]])

    K_STEPS = 38

    # 1. Damped Newton / BFGS (Green #3FA37C): follows curvature cleanly along banana valley to x*
    gn_pts = [np.array([-1.75, 0.72])]
    z = gn_pts[0].copy()
    for _ in range(K_STEPS - 1):
        g = grad_f(z[0], z[1])
        H = hess_f(z[0], z[1])
        eigvals, eigvecs = np.linalg.eigh(H)
        H_pos = eigvecs @ np.diag(np.maximum(eigvals, 0.45) + 0.45) @ eigvecs.T
        step = -0.36 * np.linalg.solve(H_pos, g)
        if np.linalg.norm(step) > 0.26:
            step = step / np.linalg.norm(step) * 0.26
        z = z + step
        gn_pts.append(z.copy())
    gn_pts = np.array(gn_pts)

    # 2. Heavy-Ball Momentum (Amber #D98A2B): oscillates across the banana valley walls into x*
    mom_pts = [np.array([-1.55, 1.12])]
    z = mom_pts[0].copy()
    vel_m = np.array([0.09, -0.08])
    for i in range(K_STEPS - 1):
        g = grad_f(z[0], z[1])
        beta = 0.78 if i < 24 else 0.52
        vel_m = beta * vel_m - 0.062 * g
        z = z + vel_m
        z[0] = np.clip(z[0], UX0 + 0.08, UX1 - 0.08)
        z[1] = np.clip(z[1], UY0 + 0.08, UY1 - 0.08)
        mom_pts.append(z.copy())
    mom_pts = np.array(mom_pts)

    # 3. Annealed Saddle-Escape (Bone #E3DFD5): falls into local min (-1.22,-0.62), hops saddle, converges to x*!
    sa_pts = [np.array([-1.95, -0.98])]
    z = sa_pts[0].copy()
    vel_s = np.array([0.0, 0.0])
    for i in range(K_STEPS - 1):
        g = grad_f(z[0], z[1])
        kick = np.array([0.0, 0.0])
        if 7 <= i <= 14:
            # Thermal annealing jump across the saddle pass toward global basin
            kick = np.array([0.21, 0.04 * math.sin(i * 1.3)])
        vel_s = 0.60 * vel_s - 0.078 * g + kick
        z = z + vel_s
        sa_pts.append(z.copy())
    sa_pts = np.array(sa_pts)

    print(
        f"Panel 2 convergence errors to x*=({u_star:.2f},{v_star:.2f}): "
        f"BFGS={np.linalg.norm(gn_pts[-1]-[u_star,v_star]):.3f}, "
        f"MOM={np.linalg.norm(mom_pts[-1]-[u_star,v_star]):.3f}, "
        f"ANNEAL={np.linalg.norm(sa_pts[-1]-[u_star,v_star]):.3f}"
    )

    def build_solver_anim(traj_uv):
        px = np.column_stack(to_px(traj_uv[:, 0], traj_uv[:, 1]))
        total_f = K_STEPS + 6
        cx_vals, cy_vals, trail_vals, op_vals, losses = [], [], [], [], []
        for k in range(total_f):
            idx = min(k, K_STEPS - 1)
            cx_vals.append(f"{px[idx,0]:.1f}")
            cy_vals.append(f"{px[idx,1]:.1f}")
            losses.append(max(1e-4, f_obj(traj_uv[idx, 0], traj_uv[idx, 1]) - f_star))
            pts_k = np.vstack([px[:idx + 1], np.repeat(px[idx:idx + 1], K_STEPS - idx - 1, axis=0)])
            cmds = [f"M{pts_k[0,0]:.1f},{pts_k[0,1]:.1f}"] + [f"L{p[0]:.1f},{p[1]:.1f}" for p in pts_k[1:]]
            trail_vals.append("".join(cmds))
            if k == 0 or k >= total_f - 2:
                op_vals.append("0")
            else:
                op_vals.append("1")
        return {
            "cx": ";".join(cx_vals),
            "cy": ";".join(cy_vals),
            "trail": ";".join(trail_vals),
            "opacity": ";".join(op_vals),
            "losses": np.array(losses[:K_STEPS]),
        }

    s_gn = build_solver_anim(gn_pts)
    s_mom = build_solver_anim(mom_pts)
    s_sa = build_solver_anim(sa_pts)

    LX0, LX1 = 838.0, 928.0
    LY0, LY1 = 74.0, 110.0

    def loss_sparkline(losses):
        log_l = np.log10(np.clip(losses, 1e-3, 4.0))
        xs = np.linspace(LX0, LX1, len(log_l))
        ys = LY1 - (log_l - (-3.0)) / 3.6 * (LY1 - LY0)
        ys = np.clip(ys, LY0, LY1)
        return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))

    return {
        "contours": contour_paths,
        "global_min": to_px(u_star, v_star),
        "local_min": to_px(u_loc, v_loc),
        "gn": s_gn,
        "mom": s_mom,
        "sa": s_sa,
        "spark_gn": loss_sparkline(s_gn["losses"]),
        "spark_mom": loss_sparkline(s_mom["losses"]),
        "spark_sa": loss_sparkline(s_sa["losses"]),
    }


# ==============================================================================
# PANEL 3: SO(3) PINHOLE PERSPECTIVE CAMERA ORBIT OF 3D LORENZ ATTRACTOR
# ==============================================================================
def build_panel3():
    CX, CY = 754.0, 390.0
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def lorenz_rhs(state):
        x, y, z = state
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    dt = 0.005
    state = np.array([1.2, 1.8, 18.0])
    for _ in range(1500):
        k1 = lorenz_rhs(state)
        k2 = lorenz_rhs(state + 0.5 * dt * k1)
        k3 = lorenz_rhs(state + 0.5 * dt * k2)
        k4 = lorenz_rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Integrate 1150 steps (~7 crisp orbits across both wings) so dense curve & Bezier knots match 100%!
    STEPS = 1152
    traj = np.zeros((STEPS, 3))
    for i in range(STEPS):
        k1 = lorenz_rhs(state)
        k2 = lorenz_rhs(state + 0.5 * dt * k1)
        k3 = lorenz_rhs(state + 0.5 * dt * k2)
        k4 = lorenz_rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[i] = state

    traj_centered = traj - np.array([0.0, 0.0, 25.0])
    # Every 9th point -> 128 Bezier knots: exact match to dense trajectory!
    manifold_3d = traj_centered[::9]

    ELEV = math.radians(20.0)
    FOCAL = 145.0
    CAM_DIST = 145.0
    SCALE = 4.35

    def project_3d(pts3, psi, cx=CX, cy=CY, scale=SCALE, perspective=True):
        cp, sp = math.cos(psi), math.sin(psi)
        ce, se = math.cos(ELEV), math.sin(ELEV)
        X, Y, Z = pts3[:, 0], pts3[:, 1], pts3[:, 2]
        xr = X * cp - Y * sp
        yr = X * sp + Y * cp
        zr = yr * ce - Z * se
        yp = yr * se + Z * ce
        if perspective:
            persp = FOCAL / np.maximum(60.0, CAM_DIST - 0.55 * zr)
        else:
            persp = 1.0
        px = cx + scale * xr * persp
        py = cy - 0.88 * scale * yp * persp
        return np.column_stack([px, py])

    N_ROT = 24
    manifold_frames = []
    triad_e1, triad_e2, triad_e3 = [], [], []
    TCX, TCY = 588.0, 450.0
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    for r in range(N_ROT + 1):
        psi = 2.0 * math.pi * (r % N_ROT) / N_ROT
        pts2 = project_3d(manifold_3d, psi)
        manifold_frames.append(catmull_rom_to_bezier_path(pts2, closed=False))

        b2 = project_3d(basis, psi, cx=TCX, cy=TCY, scale=21.0, perspective=False)
        triad_e1.append(f"M{TCX:.1f},{TCY:.1f}L{b2[0,0]:.1f},{b2[0,1]:.1f}")
        triad_e2.append(f"M{TCX:.1f},{TCY:.1f}L{b2[1,0]:.1f},{b2[1,1]:.1f}")
        triad_e3.append(f"M{TCX:.1f},{TCY:.1f}L{b2[2,0]:.1f},{b2[2,1]:.1f}")

    # 3 particles riding STRICTLY along `traj_centered` (same curve as manifold_3d!)
    N_PART_FRAMES = 48
    particles = []
    for start_offset in [40, 410, 760]:
        cx_list, cy_list, tail_list, op_list = [], [], [], []
        for f in range(N_PART_FRAMES + 1):
            psi = 2.0 * math.pi * (f % N_PART_FRAMES) / N_PART_FRAMES
            t_idx = start_offset + int((f / N_PART_FRAMES) * 340)
            seg3 = traj_centered[t_idx:t_idx + 25:4]  # 7-point tight 3D comet tail right on the wire!
            seg2 = project_3d(seg3, psi)
            cx_list.append(f"{seg2[-1,0]:.1f}")
            cy_list.append(f"{seg2[-1,1]:.1f}")
            tail_list.append(catmull_rom_to_bezier_path(seg2, closed=False))
            if f == 0 or f == N_PART_FRAMES:
                op_list.append("0")
            elif f in (1, N_PART_FRAMES - 1):
                op_list.append("0.65")
            else:
                op_list.append("1")
        particles.append({
            "cx": ";".join(cx_list),
            "cy": ";".join(cy_list),
            "tail": ";".join(tail_list),
            "op": ";".join(op_list),
        })

    return {
        "manifold": ";".join(manifold_frames),
        "manifold_frame0": manifold_frames[2],
        "e1": ";".join(triad_e1),
        "e2": ";".join(triad_e2),
        "e3": ";".join(triad_e3),
        "particles": particles,
    }


def generate_svg(output_path="ghost_sim.svg"):
    p1 = build_panel1()
    p2 = build_panel2()
    p3 = build_panel3()

    DUR_MAIN = "16s"
    DUR_OPT = "8s"

    defs_block = """  <defs>
    <style>
      .bg { fill: #0B0D10; }
      .panel { fill: #0F1318; stroke: #212832; stroke-width: 1; }
      .hud-title { font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10px; fill: #8C939E; letter-spacing: 1.3px; }
      .hud-accent { font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 9.5px; fill: #3FA37C; letter-spacing: 1.1px; }
      .hud-dim { font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 8.5px; fill: #596270; letter-spacing: 0.7px; }
      .pulse-dot { animation: pulse 2.2s ease-in-out infinite; }
      .ring-pulse { animation: ringExpand 2.6s ease-out infinite; transform-box: fill-box; transform-origin: center; }
      @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.28; }
      }
      @keyframes ringExpand {
        0% { transform: scale(0.5); opacity: 0.9; }
        100% { transform: scale(2.5); opacity: 0; }
      }
    </style>

    <pattern id="grid-sm" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#151B23" stroke-width="0.8"/>
    </pattern>
    <pattern id="obs-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#131820"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#1E2734" stroke-width="1.6"/>
    </pattern>

    <filter id="glow-green" x="-25%" y="-25%" width="150%" height="150%">
      <feGaussianBlur stdDeviation="2.1" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>

    <clipPath id="clip-p1"><rect x="17" y="58" width="518" height="425" rx="4"/></clipPath>
    <clipPath id="clip-p2"><rect x="551" y="58" width="392" height="193" rx="4"/></clipPath>
    <clipPath id="clip-p3"><rect x="551" y="287" width="392" height="196" rx="4"/></clipPath>
  </defs>"""

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 500" width="100%" height="100%">', defs_block]

    # Outer tactical shell
    svg.append('  <rect x="1" y="1" width="958" height="498" rx="14" class="bg" stroke="#222933" stroke-width="1.5"/>')

    # Top micro telemetry bar
    svg.append('  <circle cx="26" cy="20" r="3.5" fill="#3FA37C" class="pulse-dot"/>')
    svg.append('  <text x="38" y="23.5" class="hud-accent">LIVE KERNEL</text>')
    svg.append('  <text x="128" y="23.5" class="hud-dim">// SE(2) SLAM · NON-CONVEX OPTIMIZATION · SO(3) DYNAMICAL SYSTEMS</text>')
    svg.append('  <text x="846" y="23.5" class="hud-dim">60Hz VECTOR SIM</text>')
    svg.append('  <line x1="16" y1="32" x2="944" y2="32" stroke="#1B212A" stroke-width="1"/>')

    # PANEL 1
    svg.append('  <rect x="16" y="38" width="520" height="446" rx="8" class="panel"/>')
    svg.append('  <rect x="17" y="58" width="518" height="425" fill="url(#grid-sm)"/>')
    svg.append('  <line x1="16" y1="58" x2="536" y2="58" stroke="#1D242E" stroke-width="1"/>')
    svg.append('  <text x="28" y="51.5" class="hud-title">01 // SE(2) EKF-SLAM · RAYCAST · NMPC</text>')
    svg.append('  <circle cx="384" cy="48" r="2.8" fill="#3FA37C"/><text x="392" y="51" class="hud-dim">FOV/EKF</text>')
    svg.append('  <circle cx="454" cy="48" r="2.8" fill="#D98A2B"/><text x="462" y="51" class="hud-dim">NMPC u*</text>')

    svg.append('  <g clip-path="url(#clip-p1)">')
    svg.append(f'    <path d="{p1["ref_track"]}" fill="none" stroke="#222C38" stroke-width="1.2" stroke-dasharray="4 4"/>')

    for poly in p1["obstacles"]:
        pts_str = " ".join(f"{pt[0]:.1f},{pt[1]:.1f}" for pt in poly)
        svg.append(f'    <polygon points="{pts_str}" fill="url(#obs-hatch)" stroke="#313D4E" stroke-width="1.3"/>')
        cx_o, cy_o = np.mean(poly[:, 0]), np.mean(poly[:, 1])
        svg.append(f'    <path d="M{cx_o-4:.1f},{cy_o:.1f}L{cx_o+4:.1f},{cy_o:.1f}M{cx_o:.1f},{cy_o-4:.1f}L{cx_o:.1f},{cy_o+4:.1f}" stroke="#2B3543" stroke-width="0.9"/>')

    k_prev = 8
    f0_fov = p1["fov_poly"].split(";")[k_prev]
    f0_rays = p1["rays"].split(";")[k_prev]
    f0_hits = p1["hits"].split(";")[k_prev]
    f0_tail = p1["odom_tail"].split(";")[k_prev]
    f0_ekf = p1["ekf"].split(";")[k_prev]
    f0_mpc = p1["mpc"].split(";")[k_prev]
    f0_mcx = p1["mpc_tip_cx"].split(";")[k_prev]
    f0_mcy = p1["mpc_tip_cy"].split(";")[k_prev]
    f0_rov = p1["rover"].split(";")[k_prev]

    svg.append(f'    <path d="{f0_fov}" fill="#3FA37C" fill-opacity="0.10" stroke="#3FA37C" stroke-opacity="0.24" stroke-width="0.8">')
    svg.append(f'      <animate attributeName="d" values="{p1["fov_poly"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    svg.append(f'    <path d="{f0_rays}" fill="none" stroke="#3FA37C" stroke-opacity="0.28" stroke-width="0.75">')
    svg.append(f'      <animate attributeName="d" values="{p1["rays"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    svg.append(f'    <path d="{f0_hits}" fill="none" stroke="#3FA37C" stroke-opacity="0.92" stroke-width="1.25">')
    svg.append(f'      <animate attributeName="d" values="{p1["hits"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    for j, (lx, ly) in enumerate(p1["landmarks"]):
        f0_sl = p1["slam_links"][j].split(";")[k_prev]
        f0_op = p1["lm_opacities"][j].split(";")[k_prev]
        svg.append(f'    <path d="{f0_sl}" fill="none" stroke="#E3DFD5" stroke-opacity="0.42" stroke-width="0.9" stroke-dasharray="2 3">')
        svg.append(f'      <animate attributeName="d" values="{p1["slam_links"][j]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append('    </path>')
        reticle = (
            f"M{lx-6:.1f},{ly-3:.1f}L{lx-6:.1f},{ly-6:.1f}L{lx-3:.1f},{ly-6:.1f}"
            f"M{lx+3:.1f},{ly-6:.1f}L{lx+6:.1f},{ly-6:.1f}L{lx+6:.1f},{ly-3:.1f}"
            f"M{lx+6:.1f},{ly+3:.1f}L{lx+6:.1f},{ly+6:.1f}L{lx+3:.1f},{ly+6:.1f}"
            f"M{lx-3:.1f},{ly+6:.1f}L{lx-6:.1f},{ly+6:.1f}L{lx-6:.1f},{ly+3:.1f}"
        )
        svg.append(f'    <g opacity="{f0_op}">')
        svg.append(f'      <animate attributeName="opacity" values="{p1["lm_opacities"][j]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append(f'      <path d="{reticle}" fill="none" stroke="#3FA37C" stroke-width="1.15"/>')
        svg.append(f'      <circle cx="{lx:.1f}" cy="{ly:.1f}" r="1.8" fill="#E3DFD5"/>')
        svg.append('    </g>')

    # Past odometry trail
    svg.append(f'    <path d="{f0_tail}" fill="none" stroke="#3FA37C" stroke-opacity="0.55" stroke-width="1.8" stroke-linecap="round">')
    svg.append(f'      <animate attributeName="d" values="{p1["odom_tail"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    # EKF 3-sigma uncertainty ellipse
    svg.append(f'    <path d="{f0_ekf}" fill="#3FA37C" fill-opacity="0.06" stroke="#3FA37C" stroke-opacity="0.72" stroke-width="1.15" stroke-dasharray="3 2">')
    svg.append(f'      <animate attributeName="d" values="{p1["ekf"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    # NMPC horizon + terminal target node
    svg.append(f'    <path d="{f0_mpc}" fill="none" stroke="#D98A2B" stroke-width="2.3" stroke-linecap="round" filter="url(#glow-green)">')
    svg.append(f'      <animate attributeName="d" values="{p1["mpc"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')
    svg.append(f'    <circle cx="{f0_mcx}" cy="{f0_mcy}" r="2.8" fill="#0B0D10" stroke="#D98A2B" stroke-width="1.4">')
    svg.append(f'      <animate attributeName="cx" values="{p1["mpc_tip_cx"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append(f'      <animate attributeName="cy" values="{p1["mpc_tip_cy"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </circle>')

    # Rover chassis
    svg.append(f'    <path d="{f0_rov}" fill="#E3DFD5" stroke="#0B0D10" stroke-width="1.2">')
    svg.append(f'      <animate attributeName="d" values="{p1["rover"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')
    svg.append('  </g>')

    # PANEL 2
    svg.append('  <rect x="550" y="38" width="394" height="214" rx="8" class="panel"/>')
    svg.append('  <line x1="550" y1="58" x2="944" y2="58" stroke="#1D242E" stroke-width="1"/>')
    svg.append('  <text x="562" y="51.5" class="hud-title">02 // NON-CONVEX OPT · min f(x)</text>')
    svg.append('  <circle cx="786" cy="48" r="2.6" fill="#3FA37C"/><text x="793" y="51" class="hud-dim">BFGS</text>')
    svg.append('  <circle cx="834" cy="48" r="2.6" fill="#D98A2B"/><text x="841" y="51" class="hud-dim">MOM</text>')
    svg.append('  <circle cx="878" cy="48" r="2.6" fill="#E3DFD5"/><text x="885" y="51" class="hud-dim">ANNEAL</text>')

    svg.append('  <g clip-path="url(#clip-p2)">')
    svg.append('    <rect x="551" y="58" width="392" height="193" fill="url(#grid-sm)"/>')
    for ratio, d_str in p2["contours"]:
        if ratio < 0.28:
            col, sw = "#2E7359", "1.15"
        elif ratio < 0.58:
            col, sw = "#21463D", "1.0"
        else:
            col, sw = "#1D2530", "0.9"
        svg.append(f'    <path d="{d_str}" fill="none" stroke="{col}" stroke-width="{sw}"/>')

    lx_m, ly_m = p2["local_min"]
    svg.append(f'    <path d="M{lx_m-4:.1f},{ly_m-4:.1f}L{lx_m+4:.1f},{ly_m+4:.1f}M{lx_m+4:.1f},{ly_m-4:.1f}L{lx_m-4:.1f},{ly_m+4:.1f}" stroke="#C94A4A" stroke-width="1.4" opacity="0.85"/>')
    svg.append(f'    <text x="{lx_m-14:.1f}" y="{ly_m+14:.1f}" class="hud-dim" style="fill:#C94A4A">local</text>')

    gx_m, gy_m = p2["global_min"]
    svg.append(f'    <circle cx="{gx_m:.1f}" cy="{gy_m:.1f}" r="8.5" fill="none" stroke="#3FA37C" stroke-width="1.2" class="ring-pulse"/>')
    svg.append(f'    <circle cx="{gx_m:.1f}" cy="{gy_m:.1f}" r="3.4" fill="#3FA37C"/>')
    svg.append(f'    <text x="{gx_m+7:.1f}" y="{gy_m+4:.1f}" class="hud-accent">x*</text>')

    for key, col, sw in [("mom", "#D98A2B", "1.6"), ("sa", "#E3DFD5", "1.5"), ("gn", "#3FA37C", "2.1")]:
        sol = p2[key]
        mid_trail = sol["trail"].split(";")[28]
        mid_cx = sol["cx"].split(";")[28]
        mid_cy = sol["cy"].split(";")[28]
        svg.append('    <g opacity="1">')
        svg.append(f'      <animate attributeName="opacity" values="{sol["opacity"]}" dur="{DUR_OPT}" repeatCount="indefinite"/>')
        svg.append(f'      <path d="{mid_trail}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" opacity="0.90">')
        svg.append(f'        <animate attributeName="d" values="{sol["trail"]}" dur="{DUR_OPT}" repeatCount="indefinite"/>')
        svg.append('      </path>')
        svg.append(f'      <circle cx="{mid_cx}" cy="{mid_cy}" r="3.4" fill="{col}" stroke="#0B0D10" stroke-width="1">')
        svg.append(f'        <animate attributeName="cx" values="{sol["cx"]}" dur="{DUR_OPT}" repeatCount="indefinite"/>')
        svg.append(f'        <animate attributeName="cy" values="{sol["cy"]}" dur="{DUR_OPT}" repeatCount="indefinite"/>')
        svg.append('      </circle>')
        svg.append('    </g>')

    svg.append('    <rect x="830" y="64" width="106" height="52" rx="4" fill="#0B0D10" fill-opacity="0.88" stroke="#222B36" stroke-width="0.9"/>')
    svg.append('    <text x="836" y="73" class="hud-dim">log|f(x)-f*|</text>')
    svg.append(f'    <path d="{p2["spark_mom"]}" fill="none" stroke="#D98A2B" stroke-width="1.1" opacity="0.85"/>')
    svg.append(f'    <path d="{p2["spark_sa"]}" fill="none" stroke="#E3DFD5" stroke-width="1.1" opacity="0.85"/>')
    svg.append(f'    <path d="{p2["spark_gn"]}" fill="none" stroke="#3FA37C" stroke-width="1.35"/>')
    svg.append('    <line x1="905" x2="905" y1="75" y2="112" stroke="#3FA37C" stroke-width="0.9" stroke-opacity="0.7">')
    svg.append(f'      <animate attributeName="x1" values="838;928;928" keyTimes="0;0.87;1" dur="{DUR_OPT}" repeatCount="indefinite"/>')
    svg.append(f'      <animate attributeName="x2" values="838;928;928" keyTimes="0;0.87;1" dur="{DUR_OPT}" repeatCount="indefinite"/>')
    svg.append('    </line>')
    svg.append('  </g>')

    # PANEL 3
    svg.append('  <rect x="550" y="266" width="394" height="218" rx="8" class="panel"/>')
    svg.append('  <line x1="550" y1="286" x2="944" y2="286" stroke="#1D242E" stroke-width="1"/>')
    svg.append('  <text x="562" y="279.5" class="hud-title">03 // SO(3) PHASE MANIFOLD · LORENZ ODE</text>')
    svg.append('  <text x="862" y="279.5" class="hud-dim">RK4 · dt=5ms</text>')

    svg.append('  <g clip-path="url(#clip-p3)">')
    svg.append('    <rect x="551" y="287" width="392" height="196" fill="url(#grid-sm)"/>')

    svg.append(f'    <path d="{p3["manifold_frame0"]}" fill="none" stroke="#3FA37C" stroke-opacity="0.46" stroke-width="1.35" filter="url(#glow-green)">')
    svg.append(f'      <animate attributeName="d" values="{p3["manifold"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')

    p_cols = ["#3FA37C", "#D98A2B", "#E3DFD5"]
    for pt_data, col in zip(p3["particles"], p_cols):
        t0_tail = pt_data["tail"].split(";")[4]
        t0_cx = pt_data["cx"].split(";")[4]
        t0_cy = pt_data["cy"].split(";")[4]
        svg.append('    <g opacity="1">')
        svg.append(f'      <animate attributeName="opacity" values="{pt_data["op"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append(f'      <path d="{t0_tail}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linecap="round">')
        svg.append(f'        <animate attributeName="d" values="{pt_data["tail"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append('      </path>')
        svg.append(f'      <circle cx="{t0_cx}" cy="{t0_cy}" r="3.2" fill="{col}" stroke="#0B0D10" stroke-width="0.8">')
        svg.append(f'        <animate attributeName="cx" values="{pt_data["cx"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append(f'        <animate attributeName="cy" values="{pt_data["cy"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
        svg.append('      </circle>')
        svg.append('    </g>')

    e1_0 = p3["e1"].split(";")[2]
    e2_0 = p3["e2"].split(";")[2]
    e3_0 = p3["e3"].split(";")[2]
    svg.append(f'    <path d="{e1_0}" stroke="#3FA37C" stroke-width="1.6" stroke-linecap="round">')
    svg.append(f'      <animate attributeName="d" values="{p3["e1"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')
    svg.append(f'    <path d="{e2_0}" stroke="#D98A2B" stroke-width="1.6" stroke-linecap="round">')
    svg.append(f'      <animate attributeName="d" values="{p3["e2"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')
    svg.append(f'    <path d="{e3_0}" stroke="#E3DFD5" stroke-width="1.6" stroke-linecap="round">')
    svg.append(f'      <animate attributeName="d" values="{p3["e3"]}" dur="{DUR_MAIN}" repeatCount="indefinite"/>')
    svg.append('    </path>')
    svg.append('    <circle cx="588" cy="450" r="2.3" fill="#E3DFD5"/>')
    svg.append('    <text x="564" y="473" class="hud-dim">SO(3)</text>')
    svg.append('  </g>')

    brackets = (
        "M16,46 L16,38 L24,38 M528,38 L536,38 L536,46 M16,476 L16,484 L24,484 M528,484 L536,484 L536,476 "
        "M550,46 L550,38 L558,38 M936,38 L944,38 L944,46 "
        "M550,476 L550,484 L558,484 M936,484 L944,484 L944,476"
    )
    svg.append(f'  <path d="{brackets}" fill="none" stroke="#3FA37C" stroke-width="1.4" opacity="0.72"/>')
    svg.append('</svg>\n')

    full_svg = "\n".join(svg)
    ET.fromstring(full_svg)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_svg)
    return len(full_svg)


if __name__ == "__main__":
    size_bytes = generate_svg("ghost_sim.svg")
    print(f"Generated ghost_sim.svg successfully ({size_bytes / 1024:.1f} KB)")
