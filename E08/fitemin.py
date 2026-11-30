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

# 2. Costruzione dell'istogramma nella finestra ristretta attorno al picco J/psi
m_min, m_max = 2.9, 3.3
n_bins = 100

counts, bin_edges = np.histogram(df["M"], bins=n_bins, range=(m_min, m_max))
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_width = bin_edges[1] - bin_edges[0]

# Errore poissoniano su ciascun bin (evitando divisioni per zero se counts == 0)
sigma_y = np.where(counts > 0, np.sqrt(counts), 1.0)


# 3. Definizione della funzione di fit: Gaussiana + polinomiale di 1° grado
def model_func(x, A, mu, sigma, m, q):
    gauss = A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    poly1 = m * x + q
    return gauss + poly1


# Stima iniziale (initial guess) dei parametri per facilitare la convergenza
q0 = 0.5 * (counts[0] + counts[-1])
m0 = (counts[-1] - counts[0]) / (bin_centers[-1] - bin_centers[0])
mu0 = bin_centers[np.argmax(counts)]
A0 = np.max(counts) - (m0 * mu0 + q0)
sigma0 = 0.04  # ~40 MeV, tipica risoluzione del rivelatore CMS per dimuoni a ~3 GeV

p0 = [A0, mu0, sigma0, m0, q0]

# Esecuzione del fit tramite minimi quadrati pesati (minimizzazione del chi^2)
popt, pcov = curve_fit(
    model_func,
    bin_centers,
    counts,
    p0=p0,
    sigma=sigma_y,
    absolute_sigma=True,
)
perr = np.sqrt(np.diag(pcov))

A_fit, mu_fit, sigma_fit, m_fit, q_fit = popt

# Calcolo del modello ottimizzato, residui, pull e chi^2
y_fit = model_func(bin_centers, *popt)
residuals = counts - y_fit
pulls = residuals / sigma_y

chi2 = np.sum(pulls**2)
ndf = len(counts) - len(popt)
chi2_red = chi2 / ndf

# 4. Stampa dei parametri ottimizzati e del test del chi^2
param_names = ["A [eventi/bin]", "mu [GeV]", "sigma [GeV]", "m [eventi/(bin*GeV)]", "q [eventi/bin]"]
print("=== Risultati del Fit (Gaussiana + Polinomio 1° grado) ===")
for name, val, err in zip(param_names, popt, perr):
    print(f"{name:<22}: {val:10.4f} +/- {err:8.4f}")

print("-" * 58)
print(f"Chi^2                 : {chi2:.2f}")
print(f"Gradi di libertà (ndf): {ndf}")
print(f"Chi^2 ridotto         : {chi2_red:.3f}")

# 5. Grafico a 3 pannelli: Dati + Fit, Scarti (Residui), Scarti normalizzati (Pull)
x_smooth = np.linspace(m_min, m_max, 1000)
y_smooth = model_func(x_smooth, *popt)
bkg_smooth = m_fit * x_smooth + q_fit

fig, (ax1, ax2, ax3) = plt.subplots(
    3,
    1,
    figsize=(9, 9),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.08},
)

# Pannello superiore: Dati con barre d'errore e curva di fit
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
ax1.plot(x_smooth, y_smooth, color="crimson", linewidth=2, label="Fit totale (Gauss + Pol1)")
ax1.plot(x_smooth, bkg_smooth, color="royalblue", linestyle="--", linewidth=1.5, label="Fondo lineare (Pol1)")
ax1.set_ylabel(f"Eventi / ({bin_width*1000:.1f} MeV)")
ax1.set_title(
    f"Fit Massa Invariante Dimuone | $\\mu = {mu_fit:.4f} \\pm {perr[1]:.4f}$ GeV, "
    f"$\\sigma = {sigma_fit:.4f} \\pm {perr[2]:.4f}$ GeV, $\\chi^2/\\mathrm{{ndf}} = {chi2_red:.2f}$"
)
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Pannello centrale: Scarto (Dati - Fit)
ax2.axhline(0, color="crimson", linestyle="--", linewidth=1)
ax2.errorbar(bin_centers, residuals, yerr=sigma_y, fmt="o", color="black", markersize=3.5, elinewidth=1)
ax2.set_ylabel("Dati - Fit")
ax2.grid(True, alpha=0.3)

# Pannello inferiore: Pull = (Dati - Fit) / Errore
ax3.axhline(0, color="crimson", linestyle="--", linewidth=1)
ax3.axhspan(-1, 1, color="limegreen", alpha=0.15, label="$\\pm 1\\sigma$")
ax3.axhspan(-2, 2, color="gold", alpha=0.12, label="$\\pm 2\\sigma$")
ax3.plot(bin_centers, pulls, "o", color="black", markersize=3.5)
ax3.set_ylabel("Pull $(y - f)/\\sigma_y$")
ax3.set_xlabel(r"Massa invariante $M_{\mu\mu}$ [GeV]")
ax3.set_ylim(-5,5)
ax3.legend(loc="upper right", ncol=2, fontsize=8)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()