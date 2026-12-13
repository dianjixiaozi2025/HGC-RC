import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm
from scipy.interpolate import RectBivariateSpline
# ===================== 配置 =====================
CSV_FILE = "test_cross_records_HC_RES_mhc_weight_3.csv"          # ← 替换为你的 CSV 文件路径
X_COL    = "mhc_L2_weight"       # X 轴
Y_COL    = "mhc_L3_weight"       # Y 轴
Z_COL    = "accuracy"            # Z 轴（优化目标）

# ======================== Load Data ========================
df = pd.read_csv(CSV_FILE)       # Use sep="\t" if tab-separated

x_vals = np.sort(df[X_COL].unique())
y_vals = np.sort(df[Y_COL].unique())

# Build Z matrix on the original coarse grid
Z_coarse = np.full((len(y_vals), len(x_vals)), np.nan)
for _, row in df.iterrows():
    i = np.where(y_vals == row[Y_COL])[0][0]
    j = np.where(x_vals == row[X_COL])[0][0]
    Z_coarse[i, j] = row[Z_COL]

# ======================== Interpolation ========================
# Cubic spline on regular grid → smooth surface
spline = RectBivariateSpline(y_vals, x_vals, Z_coarse, kx=3, ky=3, s=0)

N_FINE = 200                                  # resolution of fine grid
x_fine = np.linspace(x_vals.min(), x_vals.max(), N_FINE)
y_fine = np.linspace(y_vals.min(), y_vals.max(), N_FINE)
X_fine, Y_fine = np.meshgrid(x_fine, y_fine)
Z_fine = spline(y_fine, x_fine)               # shape (len(y_fine), len(x_fine))

# ======================== Plot ========================
fig = plt.figure(figsize=(14, 9), facecolor="white")
ax = fig.add_subplot(111, projection="3d")

# --- Smooth surface ---
surf = ax.plot_surface(
    X_fine, Y_fine, Z_fine,
    cmap=cm.coolwarm,
    edgecolor="none",
    alpha=0.92,
    antialiased=True,
    rstride=1,
    cstride=1,
)

# --- Optional: thin wireframe overlay for depth perception ---
ax.plot_wireframe(
    X_fine, Y_fine, Z_fine,
    rstride=20, cstride=20,
    color="gray", linewidth=0.3, alpha=0.25,
)

# --- Mark the best point ---
best = df.loc[df[Z_COL].idxmax()]
ax.scatter(
    best[X_COL], best[Y_COL], best[Z_COL] + 0.001,
    c="gold", s=150, marker="*", edgecolors="black", linewidths=0.8,
    zorder=10,
    label=f"Best: acc={best[Z_COL]:.4f}  "
          f"(L2={best[X_COL]}, L3={best[Y_COL]})",
)

# --- Mark the worst point ---
worst = df.loc[df[Z_COL].idxmin()]
ax.scatter(
    worst[X_COL], worst[Y_COL], worst[Z_COL],
    c="cyan", s=60, marker="v", edgecolors="black", linewidths=0.6,
    zorder=10,
    label=f"Worst: acc={worst[Z_COL]:.4f}  "
          f"(L2={worst[X_COL]}, L3={worst[Y_COL]})",
)

# --- Axes labels (English) ---
ax.set_xlabel(f"\n{X_COL}", fontsize=12, labelpad=12)
ax.set_ylabel(f"\n{Y_COL}", fontsize=12, labelpad=12)
ax.set_zlabel(f"\n{Z_COL}", fontsize=12, labelpad=12)
ax.set_title("Hyperparameter Optimization — 3D Response Surface",
             fontsize=15, fontweight="bold", pad=18)

# --- Ticks ---
ax.set_xticks(x_vals)
ax.set_yticks(y_vals)
ax.set_xticklabels([f"{v:.1f}" for v in x_vals], fontsize=9)
ax.set_yticklabels([f"{v:.1f}" for v in y_vals], fontsize=9)
ax.tick_params(axis="z", labelsize=9)

# --- Z-axis range for better contrast ---
z_min = max(Z_fine.min() - 0.002, df[Z_COL].min() - 0.005)
z_max = df[Z_COL].max() + 0.005
ax.set_zlim(z_min, z_max)

# --- Color bar ---
cb = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=20, pad=0.1)
cb.set_label("Accuracy", fontsize=12)
cb.ax.tick_params(labelsize=9)

# --- Legend ---
ax.legend(loc="upper left", fontsize=9, framealpha=0.85,
          bbox_to_anchor=(0.02, 0.95))

# --- View angle ---
ax.view_init(elev=28, azim=-58)

plt.tight_layout()
plt.savefig("param_optimization_surface.png", dpi=200, bbox_inches="tight")
plt.show()

# ======================== Console Summary ========================
print("=" * 60)
print(f"  Samples : {len(df)}")
print(f"  Grid    : {len(x_vals)} x {len(y_vals)}  →  "
      f"interpolated to {N_FINE} x {N_FINE}")
print("-" * 60)
print(f"  ★ Best  accuracy = {best[Z_COL]:.6f}")
print(f"       {X_COL}  = {best[X_COL]}")
print(f"       {Y_COL}  = {best[Y_COL]}")
print(f"  ▽ Worst accuracy = {worst[Z_COL]:.6f}")
print(f"       {X_COL}  = {worst[X_COL]}")
print(f"       {Y_COL}  = {worst[Y_COL]}")
print("=" * 60)