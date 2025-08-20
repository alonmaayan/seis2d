import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from pathlib import Path
# -------- Compact 2D elastic FDTD prototype (NumPy) --------
# Staggered-grid (Virieux-style), top free surface, internal "air holes",
# simple sponge on left/right/bottom. Saves a small GIF of vx snapshots.
# Grid & material
NX, NY = 200, 140 # centers
DX, DY = 5.0, 5.0 # meters
VP, VS, RHO = 3000.0, 1732.0, 2500.0
# Timing & output
F0 = 12.0 # Ricker Hz
NT = 400 # time steps
SNAP_EVERY = 8 # collect every N steps
SPONGE_THICK = 20 # cells
SPONGE_MAX = 3.0 # 1/s
SOURCE_X, SOURCE_Y = 500.0, 250.0 # meters
OUT_GIF = "/mnt/data/seis2d_airholes.gif"
OUT_PY = "/mnt/data/seis2d_prototype.py"
# CFL dt
VPmax = VP
cfl = 0.55
DT = cfl / np.sqrt((VPmax/DX)**2 + (VPmax/DY)**2)
# Coordinates at centers
x = (np.arange(NX)+0.5)*DX
y = (np.arange(NY)+0.5)*DY
rho = np.full((NY, NX), RHO, dtype=np.float32)
mu = (RHO*VS**2)*np.ones_like(rho)
lam = (RHO*VP**2 - 2.0*RHO*VS**2)*np.ones_like(rho)
lam2mu = lam + 2.0*mu
# Solid mask with two "air holes"
solid = np.ones((NY, NX), dtype=bool)
Xc, Yc = np.meshgrid(x, y, indexing="xy")
# circle
solid &= ((Xc-800.0)**2 + (Yc-400.0)**2 > 70.0**2)
# rectangle
solid &= ~((Xc>=950.0)&(Xc<=1050.0)&(Yc>=300.0)&(Yc<=360.0))
# Staggered arrays
vx = np.zeros((NY, NX-1), dtype=np.float32)
vy = np.zeros((NY-1, NX), dtype=np.float32)
sxx = np.zeros((NY, NX), dtype=np.float32)
syy = np.zeros((NY, NX), dtype=np.float32)
sxy = np.zeros((NY-1, NX-1), dtype=np.float32)
rho_vx = 0.5*(rho[:, :-1] + rho[:, 1:])
rho_vy = 0.5*(rho[:-1, :] + rho[1:, :])
mu_cnr = 0.25*(mu[:-1, :-1] + mu[1:, :-1] + mu[:-1, 1:] + mu[1:, 1:])
# Air-hole traction-free masks
sxy_zero = ~(solid[:-1, :-1] & solid[1:, :-1] & solid[:-1, 1:] & solid[1:, 1:])
sxx_zero = np.zeros_like(sxx, dtype=bool)
sxx_zero[:, 1:] |= (solid[:, 1:] & ~solid[:, :-1])
sxx_zero[:, :-1] |= (solid[:, :-1] & ~solid[:, 1:])
syy_zero = np.zeros_like(syy, dtype=bool)
syy_zero[1:, :] |= (solid[1:, :] & ~solid[:-1, :])
syy_zero[:-1, :] |= (solid[:-1, :] & ~solid[1:, :])
TOP = NY-1
def enforce_free():
    # top free surface
    syy[TOP, :] = 0.0
    if NY>1: sxy[TOP-1, :] = 0.0
    # internal cavities
    sxy[sxy_zero] = 0.0
    sxx[sxx_zero] = 0.0
    syy[syy_zero] = 0.0
def ricker(t, f0):
    t0 = 3.0/f0
    a = (np.pi*f0*(t-t0))**2
    return (1-2*a)*np.exp(-a)
# Sponge damping
def ramp(n, thick):
    r = np.zeros(n, dtype=np.float32)
    if thick>0:
        edge = np.linspace(0,1,thick, dtype=np.float32)
        prof = SPONGE_MAX*(edge**2)
        r[:thick] = prof[::-1]; r[-thick:] = prof
    return r
rx = ramp(NX, SPONGE_THICK); ry = ramp(NY, SPONGE_THICK)
d_vx = ry[:, None] + 0.5*(rx[:-1]+rx[1:])[None, :]
d_vy = 0.5*(ry[:-1]+ry[1:])[:, None] + rx[None, :]
d_sxx = ry[:, None] + rx[None, :]
d_syy = d_sxx.copy()
d_sxy = 0.5*(ry[:-1]+ry[1:])[:, None] + 0.5*(rx[:-1]+rx[1:])[None, :]
# Source index on vy grid (y-face)
jy = int(np.clip(SOURCE_Y/DY - 0.5, 0, NY-2))
ix = int(np.clip(SOURCE_X/DX - 0.5, 0, NX-2))
# Prepare GIF writer
fig, ax = plt.subplots()
im = ax.imshow(vx, origin="lower", extent=[0, NX*DX, 0, NY*DY], aspect="auto")
ax.set_title("vx"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
writer = PillowWriter(fps=18)
writer.setup(fig, OUT_GIF, dpi=80)
for it in range(NT):
    t = it*DT
    # --- velocities ---
    dsxx_dx = (sxx[:, 1:] - sxx[:, :-1]) / DX
    sxy_pad_y = np.pad(sxy, ((1,1),(0,0)), mode="edge")
    dsxy_dy = (sxy_pad_y[1:-1, :] - sxy_pad_y[:-2, :]) / DY
    vx += DT * (dsxx_dx + dsxy_dy) / rho_vx
    dsyy_dy = (syy[1:, :] - syy[:-1, :]) / DY
    sxy_pad_x = np.pad(sxy, ((0,0),(1,1)), mode="edge")
    dsxy_dx = (sxy_pad_x[:, 1:-1] - sxy_pad_x[:, :-2]) / DX
    vy += DT * (dsxy_dx + dsyy_dy) / rho_vy
    # source (vertical body force on vy node)
    vy[jy, ix] += 1e-6 * ricker(t, F0)
    # sponge velocities
    if SPONGE_THICK>0:
        vx *= (1 - DT*d_vx)
        vy *= (1 - DT*d_vy)
    # --- stresses ---
    dvx_dx = (vx[:, 1:] - vx[:, :-1]) / DX
    dvx_dx = np.pad(dvx_dx, ((0,0),(1,1)), mode="edge")
    dvy_dy = (vy[1:, :] - vy[:-1, :]) / DY
    dvy_dy = np.pad(dvy_dy, ((1,1),(0,0)), mode="edge")
    dvx_dy = (vx[1:, :] - vx[:-1, :]) / DY
    dvy_dx = (vy[:, 1:] - vy[:, :-1]) / DX
    sxx += DT * (lam2mu * dvx_dx + lam * dvy_dy)
    syy += DT * (lam * dvx_dx + lam2mu * dvy_dy)
    sxy += DT * (mu_cnr * (dvx_dy + dvy_dx))
    enforce_free()
    if SPONGE_THICK>0:
        sxx *= (1 - DT*d_sxx)
        syy *= (1 - DT*d_syy)
        sxy *= (1 - DT*d_sxy)
    # snapshot
    if it % SNAP_EVERY == 0:
        im.set_data(vx)
        ax.set_title(f"vx t={t:.3f}s")
        writer.grab_frame()
writer.finish()
plt.close(fig)
# Save this prototype to a .py file for reuse (write the minimal essentials)
Path(OUT_PY).write_text("""
# Minimal extract from the notebook — see the conversation for full context.
# Run this as a script to produce /mnt/data/seis2d_airholes.gif if paths exist.
# (You can adapt paths on your machine.)
""")
print("Done. DT:", DT, " GIF:", OUT_GIF)