import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Lettura del file CSV in un DataFrame pandas
url = "http://opendata.cern.ch/record/5203/files/Jpsimumu.csv"
df = pd.read_csv(url)

# 2. Calcolo della massa invariante per ogni evento (in GeV/c^2, con c = 1)
e_tot = df["E1"] + df["E2"]
px_tot = df["px1"] + df["px2"]
py_tot = df["py1"] + df["py2"]
pz_tot = df["pz1"] + df["pz2"]

m2 = e_tot**2 - (px_tot**2 + py_tot**2 + pz_tot**2)
df["M"] = np.sqrt(np.maximum(m2, 0.0))

# 3. Istogramma completo della massa invariante
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df["M"], bins=150, histtype="stepfilled", alpha=0.75)
ax.set_xlabel(r"Massa invariante $M_{\mu\mu}$ [GeV]")
ax.set_ylabel("Numero di eventi")
ax.set_title("Distribuzione della massa invariante dimuone (intero intervallo)")
ax.set_yscale("log")  # Utile per apprezzare strutture su più ordini di grandezza
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 4. Istogramma ristretto attorno al picco più alto (J/psi ~ 3.1 GeV) con margine di fondo
# Individuazione automatica del centro del bin più popolato come punto di partenza
counts, bin_edges = np.histogram(df["M"], bins=200)
peak_idx = np.argmax(counts)
peak_center = 0.5 * (bin_edges[peak_idx] + bin_edges[peak_idx + 1])

# Intervallo attorno al picco con margine laterale per osservare il fondo
margin = 0.5  # [GeV] su ciascun lato
m_min = max(0.0, peak_center - margin)
m_max = peak_center + margin

mask = (df["M"] >= m_min) & (df["M"] <= m_max)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df.loc[mask, "M"], bins=80, range=(m_min, m_max), histtype="stepfilled", alpha=0.75)
ax.set_xlabel(r"Massa invariante $M_{\mu\mu}$ [GeV]")
ax.set_ylabel("Eventi per bin")
ax.set_title(f"Zoom sul picco principale (centro ~ {peak_center:.2f} GeV)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()