import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# 1. Lettura dei dati e calcolo della massa invariante
url = "http://opendata.cern.ch/record/5203/files/Jpsimumu.csv"
df = pd.read_csv(url)

e_tot = df["E1"] + df["E2"]
px_tot = df["px1"] + df["px2"]
py_tot = df["py1"] + df["py2"]
pz_tot = df["pz1"] + df["pz2"]

m2 = e_tot**2 - (px_tot**2 + py_tot**2 + pz_tot**2)
df["M"] = np.sqrt(np.maximum(m2, 0.0))

# 2. Istogramma nella finestra ristretta attorno al picco J/psi
m_min, m_max = 2.9, 3.3
n_bins = 100

counts, bin_edges = np.histogram(df["M"], bins=n_bins, range=(m_min, m_max))
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_width = bin_edges[1] - bin_edges[0]

sigma_y = np.where(counts > 0, np.sqrt(counts), 1.0)


# Funzione 1 (dal passo precedente): Gaussiana singola + Polinomio 1° grado
def model_single_gauss(x, A, mu, sigma, m, q):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + m * x + q


# Funzione 2: Gaussiana doppia (stesso mu, diversi A e sigma) + Polinomio 1° grado
def model_double_gauss(x, A1, A2, mu, sigma1, sigma2, m, q):
    g1 = A1 * np.exp(-0.5 * ((x - mu) / sigma1) ** 2)
    g2 = A2 * np.exp(-0.5 * ((x - mu) / sigma2) ** 2)
    poly1 = m * x + q
    return g1 + g2 + poly1


# Stime iniziali e vincoli per stabilizzare la convergenza
q0 = 0.5 * (counts[0] + counts[-1])
m0 = (counts[-1] - counts[0]) / (bin_centers[-1] - bin_centers[0])
mu0 = bin_centers[np.argmax(counts)]
peak_excess = max(np.max(counts) - (m0 * mu0 + q0), 10.0)

# Parti da una componente principale (~0.75 * picco) e una secondaria (~0.25 * picco)
p0_double = [0.75 * peak_excess, 0.25 * peak_excess, mu0, 0.025, 0.07, m0, q0]
lower_bounds = [0.0, 0.0, 2.8, 0.003, 0.005, -np.inf, -np.inf]
upper_bounds = [np.inf, np.inf, 3.4, 0.3, 0.5, np.inf, np.inf]

# Esecuzione del fit con Gaussiana doppia
popt2, pcov2 = curve_fit(
    model_double_gauss,
    bin_centers,
    counts,
    p0=p0_double,
    sigma=sigma_y,
    absolute_sigma=True,
    bounds=(lower_bounds, upper_bounds),
    maxfev=20000,
)
perr2 = np.sqrt(np.diag(pcov2))

A1_fit, A2_fit, mu_fit, sig1_fit, sig2_fit, m_fit, q_fit = popt2

# Calcolo fit, residui, pull e chi-quadro
y_fit2 = model_double_gauss(bin_centers, *popt2)
residuals2 = counts - y_fit2
pulls2 = residuals2 / sigma_y

chi2_2 = np.sum(pulls2**2)
ndf2 = len(counts) - len(popt2)
chi2_red2 = chi2_2 / ndf2

# Stampa dei parametri e del chi-quadro
param_names2 = [
    "A1 [eventi/bin]",
    "A2 [eventi/bin]",
    "mu [GeV]",
    "sigma1 [GeV]",
    "sigma2 [GeV]",
    "m [eventi/(bin*GeV)]",
    "q [eventi/bin]",
]
print("=== Risultati Fit (Gaussiana Doppia + Polinomio 1° grado) ===")
for name, val, err in zip(param_names2, popt2, perr2):
    print(f"{name:<22}: {val:10.4f} +/- {err:8.4f}")

print("-" * 60)
print(f"Chi^2                 : {chi2_2:.2f}")
print(f"Gradi di libertà (ndf): {ndf2}")
print(f"Chi^2 ridotto         : {chi2_red2:.3f}")

# Grafico a 3 pannelli: Dati + Fit, Scarti (Dati - Fit), Pull
x_smooth = np.linspace(m_min, m_max, 1000)
y_smooth2 = model_double_gauss(x_smooth, *popt2)
g1_smooth = A1_fit * np.exp(-0.5 * ((x_smooth - mu_fit) / sig1_fit) ** 2)
g2_smooth = A2_fit * np.exp(-0.5 * ((x_smooth - mu_fit) / sig2_fit) ** 2)
bkg_smooth2 = m_fit * x_smooth + q_fit

fig, (ax1, ax2, ax3) = plt.subplots(
    3,
    1,
    figsize=(9, 9),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.08},
)

# Pannello superiore
ax1.errorbar(
    bin_centers,
    counts,
    yerr=sigma_y,
    fmt="o",
    color="black",
    markersize=4,
    elinewidth=1,
    label="Dati CMS ($J/\\psi \\to \\mu^+\\mu^-$)",
)
ax1.plot(x_smooth, y_smooth2, color="crimson", linewidth=2, label="Fit totale (Doppia Gauss + Pol1)")
ax1.plot(x_smooth, g1_smooth + bkg_smooth2, color="darkorange", linestyle=":", linewidth=1.3, label="Gauss 1 + Fondo")
ax1.plot(x_smooth, g2_smooth + bkg_smooth2, color="forestgreen", linestyle="-.", linewidth=1.3, label="Gauss 2 + Fondo")
ax1.plot(x_smooth, bkg_smooth2, color="royalblue", linestyle="--", linewidth=1.5, label="Fondo lineare (Pol1)")
ax1.set_ylabel(f"Eventi / ({bin_width*1000:.1f} MeV)")
ax1.set_title(
    f"Fit Doppia Gaussiana | $\\mu = {mu_fit:.4f}$ GeV, "
    f"$\\sigma_1 = {sig1_fit:.4f}$, $\\sigma_2 = {sig2_fit:.4f}$ GeV, "
    f"$\\chi^2/\\mathrm{{ndf}} = {chi2_red2:.2f}$"
)
ax1.legend(loc="upper right", fontsize=8.5)
ax1.grid(True, alpha=0.3)

# Pannello centrale: Scarto (Dati - Fit)
ax2.axhline(0, color="crimson", linestyle="--", linewidth=1)
ax2.errorbar(bin_centers, residuals2, yerr=sigma_y, fmt="o", color="black", markersize=3.5, elinewidth=1)
ax2.set_ylabel("Dati - Fit")
ax2.grid(True, alpha=0.3)

# Pannello inferiore: Pull = (Dati - Fit) / Errore
ax3.axhline(0, color="crimson", linestyle="--", linewidth=1)
ax3.axhspan(-1, 1, color="limegreen", alpha=0.15, label="$\\pm 1\\sigma$")
ax3.axhspan(-2, 2, color="gold", alpha=0.12, label="$\\pm 2\\sigma$")
ax3.plot(bin_centers, pulls2, "o", color="black", markersize=3.5)
ax3.set_ylim(-5,5)
ax3.set_ylabel("Pull $(y - f)/\\sigma_y$")
ax3.set_xlabel(r"Massa invariante $M_{\mu\mu}$ [GeV]")
ax3.legend(loc="upper right", ncol=2, fontsize=8)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()