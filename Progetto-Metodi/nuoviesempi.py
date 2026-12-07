import numpy as np
from progetto import Stella, Sensore

# 1. Definizione delle lunghezze d'onda di interesse (da 300 nm a 1000 nm)
# Convertiamo i nanometri in metri per darli in input alle formule fisiche
lambdas_nm = np.linspace(300, 1000, 500)  # Spettro visibile e vicine adiacenze
lambdas_m = lambdas_nm * 1e-9             # Conversione in metri (m)

# 2. Creazione delle stelle (confronto tra il Sole e altre stelle)
elenco_stelle = [
    Stella("Sole", 5750.0),
    Stella("Sirio", 9940.0),
    Stella("Betelgeuse", 3500.0),
]

print("--- ANALISI SPETTRALE E DENSITÀ DI FOTONI ---")
for stella in elenco_stelle:
    # Calcolo della densità spettrale di fotoni D(lambda, T)
    densita_fotoni = stella.densita_fotoni(lambdas_m)
    
    # Troviamo la lunghezza d'onda del picco di emissione (massimo della densità)
    indice_picco = np.argmax(densita_fotoni)
    lambda_picco_nm = lambdas_nm[indice_picco]
    
    print(f"\nStella: {stella.nome} (T = {stella.temperatura} K)")
    print(f"  -> Picco della densità di fotoni a: {lambda_picco_nm:.1f} nm")

# 3. Configurazione del sensore e test a una lunghezza d'onda specifica (es. 550 nm - luce verde)
mio_sensore = Sensore(nome="Sensore Ottico", area=0.5, sensibilita=0.9, tempo_esposizione=1.0)

lambda_target_nm = 550.0
lambda_target_m = lambda_target_nm * 1e-9
delta_lambda_m = 1.0 * 1e-9  # Ampiezza della banda spettrale considerata (1 nm)

# Prendiamo il Sole come sorgente di riferimento
sole = elenco_stelle[0]
densita_sole_target = sole.densita_fotoni(np.array([lambda_target_m]))[0]

# Flusso fotonico stimato nella banda stretta delta_lambda
# (Densità di fotoni * ampiezza della banda)
flusso_fotonico_banda = densita_sole_target * delta_lambda_m

print(f"\n--- TEST DEL SENSORE SUL SOLE (a {lambda_target_nm} nm) ---")
segnale_medio = mio_sensore.calcola_conteggi(flusso_fotonico_banda)
misura_effettiva = mio_sensore.simula_misura(flusso_fotonico_banda)

print(f"Flusso fotonico stimato nella banda: {flusso_fotonico_banda:.2e} fotoni / (s * m^2)")
print(f"Segnale medio atteso dal sensore: {segnale_medio:.2f} fotoni")
print(f"Misura simulata (con rumore di Poisson): {misura_effettiva} conteggi")