import csv  # Importa il modulo csv per registrare i dati teorici e simulati su file
from pathlib import Path  # Importa Path per verificare l'esistenza del file dell'ozono e gestire percorsi
import matplotlib.pyplot as plt  # Importa Matplotlib per generare e salvare i grafici
import numpy as np  # Importa NumPy per creare array, griglie di lunghezze d'onda e angoli

# Importa le classi dal tuo file (adatta 'proveprogetto' al nome del tuo file .py)  # Nota sull'importazione del modulo
from proveprogetto import Atmosfera, Sensore, Stella  # Importa le tre classi principali del progetto


def crea_atmosfera_con_ozono(  # Definisce una funzione di supporto per inizializzare l'atmosfera con o senza file SCIA
    abilita_rayleigh: bool = True,  # Flag per attivare o disattivare lo scattering di Rayleigh
    abilita_ozono: bool = True,  # Flag per attivare o disattivare l'assorbimento dell'ozono
    colonna_ozono: float = 8.0e22,  # Colonna efficace di ozono in molecole/m^2
    percorso_ozono: float = 1.0,  # Fattore moltiplicativo del percorso dell'ozono
    mostra_log: bool = False,  # Flag per stampare o meno il percorso del file ozono caricato
) -> Atmosfera:  # Restituisce un'istanza configurata di Atmosfera
    """Crea un'istanza di Atmosfera caricando il file SCIA se presente, oppure un profilo di riserva."""  # Docstring della funzione
    cartella_script = Path(__file__).resolve().parent  # Cartella in cui si trova questo script (Progetto-Metodi)
    file_o3 = cartella_script / "SCIA_O3_Temp_cross-section_V4.1.DAT"  # Percorso del file ozono nella cartella dello script
    if file_o3.exists():  # Controlla se il file esiste su disco
        if mostra_log:  # Stampa il messaggio solo se richiesto
            print(f"[OK] Uso dati ozono da file: {file_o3}")  # Conferma l'uso del file reale
        return Atmosfera(  # Crea e restituisce l'oggetto Atmosfera caricando i dati reali dell'ozono
            abilita_rayleigh=abilita_rayleigh,  # Imposta l'attivazione dello scattering di Rayleigh
            abilita_ozono=abilita_ozono,  # Imposta l'attivazione dell'assorbimento dell'ozono
            colonna_ozono=colonna_ozono,  # Imposta la colonna efficace di O3
            percorso_ozono=percorso_ozono,  # Imposta il fattore di percorso di O3
            file_ozono=file_o3,  # Passa il file delle sezioni d'urto dell'ozono
            unita_lambda_file="nm",  # Specifica che le lunghezze d'onda nel file sono in nanometri
            unita_sigma_file="cm2",  # Specifica che le sezioni d'urto nel file sono in cm^2
        )  # Chiude la creazione di Atmosfera

    if mostra_log:  # Avvisa se il file non è presente
        print("[AVVISO] File SCIA ozono non trovato: uso il profilo sintetico di riserva.")  # Messaggio di fallback
    # Profilo di riserva (banda di Hartley/Huggins nell'UV e debole Chappuis nel visibile)  # Commento sul profilo sintetico di riserva
    atm = Atmosfera(  # Crea un'istanza base di Atmosfera senza file esterno
        abilita_rayleigh=abilita_rayleigh,  # Imposta l'attivazione dello scattering di Rayleigh
        abilita_ozono=abilita_ozono,  # Imposta l'attivazione dell'assorbimento dell'ozono
        colonna_ozono=colonna_ozono,  # Imposta la colonna efficace di O3
        percorso_ozono=percorso_ozono,  # Imposta il fattore di percorso di O3
    )  # Chiude l'inizializzazione di atm
    lam_nm = np.linspace(250.0, 900.0, 651)  # Crea una griglia di lunghezze d'onda da 250 nm a 900 nm
    sigma_uv = 1.0e-17 * np.exp(-0.5 * ((lam_nm - 255.0) / 18.0) ** 2)  # Simula la banda forte UV di Hartley attorno a 255 nm
    sigma_huggins = 4.0e-21 * np.exp(-0.5 * ((lam_nm - 325.0) / 15.0) ** 2)  # Simula la banda di Huggins attorno a 325 nm
    sigma_chappuis = 4.5e-21 * np.exp(-0.5 * ((lam_nm - 600.0) / 45.0) ** 2)  # Simula la banda visibile di Chappuis attorno a 600 nm
    sigma_cm2 = sigma_uv + sigma_huggins + sigma_chappuis  # Somma i tre contributi della sezione d'urto in cm^2

    dati_temp = Path("_ozono_fallback_temp.dat")  # Definisce il percorso di un file temporaneo per caricare il profilo sintetico
    np.savetxt(dati_temp, np.column_stack([lam_nm, sigma_cm2]))  # Salva su disco lunghezze d'onda e sezioni d'urto sintetiche
    try:  # Avvia blocco try per garantire la rimozione del file temporaneo
        atm.carica_sezione_urto_ozono(str(dati_temp), unita_lambda="nm", unita_sigma="cm2")  # Carica il profilo sintetico nell'oggetto Atmosfera
    finally:  # Blocco eseguito in ogni caso dopo il caricamento
        if dati_temp.exists():  # Verifica se il file temporaneo esiste ancora
            dati_temp.unlink()  # Elimina il file temporaneo dal disco
    return atm  # Restituisce l'istanza di Atmosfera pronta all'uso


def grafico_1_atmosfera_e_configurazioni(sole: Stella, lambdas_m: np.ndarray):  # Genera il primo grafico su lunghezze d'onda e configurazioni atmosferiche
    """Grafico 1: trasmittanza atmosferica e spettro solare osservato in varie configurazioni."""  # Docstring di grafico_1_atmosfera_e_configurazioni
    lam_nm = lambdas_m * 1e9  # Converte le lunghezze d'onda da metri a nanometri per gli assi del grafico
    n0_sole = sole.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)  # Calcola lo spettro fotonico solare incidente fuori atmosfera a 1 UA

    atm_rayleigh = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=False)  # Crea configurazione atmosferica con solo scattering di Rayleigh
    atm_ozono = crea_atmosfera_con_ozono(abilita_rayleigh=False, abilita_ozono=True)  # Crea configurazione atmosferica con solo assorbimento dell'ozono
    atm_completa = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True, mostra_log=True)  # Crea configurazione completa e logga il file O3

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)  # Crea una figura con 2 riquadri impilati e asse X condiviso
    fig.suptitle("Effetto dell'Atmosfera Terrestre per Lunghezza d'Onda e Configurazione", fontsize=13)  # Imposta il titolo generale della figura

    # Pannello superiore: trasmittanza atmosferica T(lambda)  # Commento per il primo riquadro
    ax1.plot(lam_nm, atm_completa.trasmittanza_totale(lambdas_m), label="Rayleigh + Ozono", lw=2)  # Traccia la trasmittanza totale allo zenit
    ax1.plot(lam_nm, atm_rayleigh.trasmittanza_totale(lambdas_m), label="Solo Rayleigh", lw=1.8)  # Traccia la trasmittanza dovuta al solo Rayleigh
    ax1.plot(lam_nm, atm_ozono.trasmittanza_totale(lambdas_m), label="Solo Ozono (O3)", lw=2)  # Traccia la trasmittanza dovuta al solo ozono
    ax1.set_ylabel("Trasmittanza T(λ)")  # Imposta l'etichetta dell'asse Y superiore
    ax1.set_ylim(-0.03, 1.05)  # Fissa l'intervallo verticale tra 0 e 1 con un piccolo margine
    ax1.grid(True, alpha=0.3)  # Attiva una griglia leggera sullo sfondo
    ax1.legend()  # Mostra la legenda delle curve

    # Pannello inferiore: densità fotonica alla Terra (1 UA)  # Commento per il secondo riquadro
    ax2.plot(lam_nm, n0_sole, label="Fuori atmosfera (1 UA)", color="black", lw=1.8)  # Traccia lo spettro solare prima di entrare in atmosfera
    ax2.plot(  # Traccia lo spettro solare attenuato che raggiunge il suolo
        lam_nm,  # Lunghezze d'onda in nanometri sull'asse X
        atm_completa.osserva_spettro(lambdas_m, n0_sole),  # Spettro osservato al suolo allo zenit
        label="Al suolo (Rayleigh + Ozono)",  # Etichetta nella legenda
        lw=2,  # Spessore della linea
    )  # Chiude ax2.plot
    ax2.set_xlabel("Lunghezza d'onda λ [nm]")  # Imposta l'etichetta dell'asse X condiviso
    ax2.set_ylabel("Densità fotonica [fotoni·s⁻¹·m⁻³·sr⁻¹]")  # Imposta l'etichetta dell'asse Y inferiore
    ax2.set_yscale("log")  # Usa scala logaritmica sull'asse Y per visualizzare l'abbattimento nell'UV
    ax2.grid(True, alpha=0.3)  # Attiva la griglia nel riquadro inferiore
    ax2.legend()  # Mostra la legenda nel riquadro inferiore

    plt.tight_layout()  # Ottimizza automaticamente spazi e margini tra i riquadri
    plt.savefig("01_atmosfera_configurazioni.png", dpi=150)  # Salva il primo grafico in formato PNG ad alta risoluzione
    plt.close(fig)  # Chiude la figura per liberare memoria


def grafico_2_stelle_e_sensori(
    lambdas_m: np.ndarray,
    stelle: list[Stella] | None = None,
    suffisso: str | None = None,
):  # Genera il grafico confrontando stelle e sensori senza sovrascrivere configurazioni diverse
    """Grafico 2: Terra attorno a stelle e confronto tra sensori."""
    if stelle is None:
        stelle = [
            Stella("Proxima Centauri", temperatura=3050.0, raggio_m=0.154 * Stella.R_SOLE),
            Stella("Sole", temperatura=5750.0, raggio_m=Stella.R_SOLE),
            Stella("Vega", temperatura=9600.0, raggio_m=2.5 * Stella.R_SOLE),
        ]

    if suffisso is None:
        parti_stelle = [
            f"{s.nome.replace(' ', '_')}_T{s.temperatura:g}_R{s.raggio_m / Stella.R_SOLE:.3g}Rsun"
            for s in stelle
        ]
        suffisso = "__".join(parti_stelle)

    file_png = Path(f"02_stelle_e_sensori_{suffisso}.png")
    atm = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True)

    sensore_compatto = Sensore("Sensore Compatto", area=0.05, sensibilita=0.25, tempo_esposizione=0.1)
    sensore_ampio = Sensore("Sensore ad Alta Raccolta", area=0.50, sensibilita=0.60, tempo_esposizione=1.0)

    lam_nm = lambdas_m * 1e9
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Terra a 1 UA attorno a Stelle Conosciute e Risposta dei Sensori", fontsize=13)

    for stella in stelle:
        n0 = stella.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)
        n_obs = atm.osserva_spettro(lambdas_m, n0)
        ax1.plot(lam_nm, n_obs, label=f"{stella.nome} ({stella.temperatura:.0f} K)", lw=2)

    ax1.set_title("Spettro Osservato al Suolo (1 UA)")
    ax1.set_xlabel("Lunghezza d'onda λ [nm]")
    ax1.set_ylabel("Densità fotonica osservata")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    nomi_stelle = [s.nome for s in stelle]
    x = np.arange(len(stelle))
    larghezza = 0.35

    conteggi_compatto = []
    conteggi_ampio = []
    for stella in stelle:
        n0 = stella.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)
        n_obs = atm.osserva_spettro(lambdas_m, n0)
        conteggi_compatto.append(sensore_compatto.calcola_conteggi_da_spettro(lambdas_m, n_obs))
        conteggi_ampio.append(sensore_ampio.calcola_conteggi_da_spettro(lambdas_m, n_obs))

    ax2.bar(x - larghezza / 2, conteggi_compatto, width=larghezza, label="Compatto (A=0.05 m², t=0.1 s)")
    ax2.bar(x + larghezza / 2, conteggi_ampio, width=larghezza, label="Alta Raccolta (A=0.50 m², t=1.0 s)")
    ax2.set_title("Conteggi Medi Attesi N̄ (Banda 300–900 nm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(nomi_stelle, rotation=15, ha="right")
    ax2.set_ylabel("Conteggi medi N̄ [scala log]")
    ax2.set_yscale("log")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(file_png, dpi=150)
    plt.close(fig)
    print(f"Salvato '{file_png.name}'")

def grafico_3_effetto_tramonto(sole: Stella, lambdas_m: np.ndarray):  # Genera il terzo grafico dedicato all'effetto del tramonto
    """Grafico 3: effetto del tramonto al crescere dell'angolo zenitale theta."""  # Docstring di grafico_3_effetto_tramonto
    atm = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True)  # Crea l'atmosfera terrestre completa
    n0_sole = sole.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)  # Calcola lo spettro solare incidente a 1 UA
    lam_nm = lambdas_m * 1e9  # Converte le lunghezze d'onda in nanometri

    angoli_deg = [0, 60, 80, 88]  # Lista di 4 angoli zenitali rappresentativi (0° zenit, 60°, 80°, 88° tramonto)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # Crea una figura con 2 riquadri affiancati
    fig.suptitle("Effetto del Tramonto: Aumento del Percorso Atmosferico e Arrossamento", fontsize=13)  # Imposta il titolo della figura

    for deg in angoli_deg:  # Itera sui 4 angoli zenitali selezionati
        theta_rad = np.deg2rad(deg)  # Converte l'angolo zenitale da gradi a radianti
        n_obs = atm.osserva_spettro(lambdas_m, n0_sole, theta_rad=theta_rad)  # Calcola lo spettro solare osservato all'angolo theta_rad
        n_norm = n_obs / np.max(n_obs)  # Normalizza lo spettro al proprio picco per confrontare il colore relativo
        ax1.plot(lam_nm, n_norm, label=f"θ = {deg}°", lw=2)  # Traccia lo spettro normalizzato per l'angolo corrente

    ax1.set_title("Forma Spettrale Normalizzata al Variare di θ")  # Imposta il titolo del riquadro sinistro
    ax1.set_xlabel("Lunghezza d'onda λ [nm]")  # Imposta l'etichetta dell'asse X
    ax1.set_ylabel("Intensità relativa (normalizzata al massimo)")  # Imposta l'etichetta dell'asse Y
    ax1.set_xlim(350, 900)  # Limita l'asse X al visibile/vicino IR dove si apprezza l'arrossamento
    ax1.grid(True, alpha=0.3)  # Attiva la griglia
    ax1.legend()  # Mostra la legenda degli angoli zenitali

    theta_curva_deg = np.linspace(0, 89, 180)  # Crea una griglia continua di angoli zenitali da 0° a 89°
    theta_curva_rad = np.deg2rad(theta_curva_deg)  # Converte la griglia angolare in radianti
    lam_blu = np.array([450e-9])  # Definisce la lunghezza d'onda rappresentativa del blu (450 nm)
    lam_rosso = np.array([650e-9])  # Definisce la lunghezza d'onda rappresentativa del rosso (650 nm)

    rapporto_rosso_blu = []  # Lista che raccoglierà il rapporto T(650 nm) / T(450 nm) per ogni angolo
    for th in theta_curva_rad:  # Itera su tutti gli angoli zenitali in radianti
        t_blu = atm.trasmittanza_totale(lam_blu, theta_rad=th)[0]  # Calcola la trasmittanza atmosferica nel blu a θ
        t_rosso = atm.trasmittanza_totale(lam_rosso, theta_rad=th)[0]  # Calcola la trasmittanza atmosferica nel rosso a θ
        rapporto_rosso_blu.append(t_rosso / max(t_blu, 1e-300))  # Calcola e salva il rapporto rosso/blu evitando divisioni per zero

    ax2.plot(theta_curva_deg, rapporto_rosso_blu, color="firebrick", lw=2.2)  # Traccia l'indice di arrossamento al crescere di θ
    ax2.set_title("Rapporto Trasmittanza Rosso (650 nm) / Blu (450 nm)")  # Imposta il titolo del riquadro destro
    ax2.set_xlabel("Angolo zenitale θ [gradi]")  # Imposta l'etichetta dell'asse X
    ax2.set_ylabel("Rapporto T(650 nm) / T(450 nm)")  # Imposta l'etichetta dell'asse Y
    ax2.set_yscale("log")  # Usa scala logaritmica perché al tramonto il blu crolla molto più del rosso
    ax2.grid(True, alpha=0.3)  # Attiva la griglia

    plt.tight_layout()  # Ottimizza il layout dei due riquadri
    plt.savefig("03_effetto_tramonto.png", dpi=150)  # Salva il grafico del tramonto in PNG
    plt.close(fig)  # Chiude la figura


def registra_e_confronta_teorico_sperimentale(  # Calcola, registra e plotta il confronto tra dati teorici (N_bar) e simulati/sperimentali (K)
    sole: Stella,  # Stella sorgente usata per il confronto
    lambdas_m: np.ndarray,  # Griglia delle lunghezze d'onda in metri
    sensore: Sensore | None = None,  # Sensore opzionale da usare per raccogliere luce
    seed: int = 42,  # Seme per la riproducibilità del campionamento di Poisson
    suffisso: str | None = None,  # Suffisso opzionale per personalizzare i nomi dei file di output
):  # Chiude la firma della funzione
    atm = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True)  # Crea l'atmosfera completa allo zenit
    n0_sole = sole.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)  # Spettro solare incidente a 1 UA
    n_obs = atm.osserva_spettro(lambdas_m, n0_sole, theta_rad=0.0)  # Spettro solare osservato al suolo

    if sensore is None:  # Controlla se è stato passato un sensore personalizzato
        sensore = Sensore("Sensore Alta Luce", area=2.5e-16, sensibilita=1.0, tempo_esposizione=1.0)  # Crea un sensore calibrato per raccogliere più luce

    if suffisso is None:  # Costruisce un suffisso univoco a partire dalle caratteristiche del sensore
        suffisso = (  # Concatena area, sensibilità e tempo di esposizione
            f"A{sensore.area:.2e}_"  # Area di raccolta in m^2
            f"qe{sensore.sensibilita:g}_"  # Efficienza quantica / sensibilità
            f"t{sensore.tempo_esposizione:g}"  # Tempo di esposizione in secondi
        )  # Chiude la composizione del suffisso

    qe = sensore.efficienza_spettrale(lambdas_m)  # Valuta l'efficienza quantica lungo la griglia
    n_bar_spettrale = n_obs * qe * sensore.area * sensore.tempo_esposizione  # Calcola il conteggio medio atteso per unità di lunghezza d'onda [m^-1]

    d_lam = np.gradient(lambdas_m)  # Calcola il passo spettrale locale in metri
    n_bar_bin = n_bar_spettrale * d_lam  # Calcola il valore atteso teorico N_bar in ciascun bin
    rng = np.random.default_rng(seed)  # Inizializza il generatore casuale con seme fisso
    k_sperimentale_bin = np.array([sensore._campiona_rumore(val, rng=rng) for val in n_bar_bin], dtype=float)  # Genera i conteggi rumorosi K con Poisson
    snr_bin = np.array([sensore.snr(val) for val in n_bar_bin], dtype=float)  # Calcola SNR = sqrt(N_bar) per ciascun bin

    file_csv = Path(f"dati_teorici_vs_sperimentali_{suffisso}.csv")  # Percorso del file CSV dedicato a questa configurazione del sensore
    file_png = Path(f"04_teorico_vs_sperimentale_{suffisso}.png")  # Percorso del grafico PNG dedicato a questa configurazione del sensore

    with open(file_csv, "w", newline="", encoding="utf-8") as f_csv:  # Apre il file CSV in scrittura
        writer = csv.writer(f_csv)  # Crea il writer CSV
        writer.writerow(["lambda_nm", "N_bar_teorico", "K_sperimentale_poisson", "SNR_sqrt_N_bar"])  # Scrive l'intestazione delle colonne
        for lam_val, n_th, k_exp, snr_val in zip(lambdas_m * 1e9, n_bar_bin, k_sperimentale_bin, snr_bin):  # Itera riga per riga sulle griglie
            writer.writerow([f"{lam_val:.4f}", f"{n_th:.6e}", f"{int(k_exp)}", f"{snr_val:.6e}"])  # Scrive i valori numerici nel CSV

    lam_nm = lambdas_m * 1e9  # Converte le lunghezze d'onda in nanometri per il grafico
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # Crea la figura con due riquadri affiancati
    fig.suptitle(  # Titolo generale della figura con i parametri del sensore usato
        f"Confronto Dati Teorici (N̄) vs Sperimentali (K, Poisson) — {sensore.nome} (A={sensore.area:.1e} m², t={sensore.tempo_esposizione:g} s)",
        fontsize=12,
    )  # Chiude fig.suptitle

    ax1.plot(lam_nm, k_sperimentale_bin, ".", markersize=3, alpha=0.65, label="Misura sperimentale K (Poisson)")  # Traccia i campioni rumorosi K
    ax1.plot(lam_nm, n_bar_bin, color="black", lw=2, label="Valore teorico atteso N̄")  # Traccia la curva teorica attesa N_bar
    ax1.set_title("Conteggi per Bin Spettrale: Teorico vs Sperimentale")  # Titolo del riquadro sinistro
    ax1.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X
    ax1.set_ylabel("Conteggi per bin")  # Etichetta asse Y
    ax1.grid(True, alpha=0.3)  # Attiva la griglia
    ax1.legend()  # Mostra la legenda

    sigma_poisson = np.maximum(np.sqrt(n_bar_bin), 1.0)  # Deviazione standard teorica sigma = sqrt(N_bar)
    residuo_normalizzato = (k_sperimentale_bin - n_bar_bin) / sigma_poisson  # Scarto normalizzato in unità di deviazione standard
    ax2.plot(lam_nm, residuo_normalizzato, ".", markersize=3, alpha=0.7, color="tab:purple", label="(K - N̄) / √N̄")  # Traccia i residui normalizzati
    ax2.axhline(0.0, color="black", lw=1.2)  # Linea di riferimento a residuo nullo
    ax2.axhline(1.0, color="gray", ls="--", lw=1, label="±1σ (rumore atteso)")  # Banda +1 sigma
    ax2.axhline(-1.0, color="gray", ls="--", lw=1)  # Banda -1 sigma
    ax2.set_title("Scarto Normalizzato rispetto al Rumore di Poisson")  # Titolo del riquadro destro
    ax2.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X
    ax2.set_ylabel("Residuo (K - N̄) / σ")  # Etichetta asse Y
    ax2.grid(True, alpha=0.3)  # Attiva la griglia
    ax2.legend()  # Mostra la legenda

    plt.tight_layout()  # Ottimizza gli spazi tra i riquadri
    plt.savefig(file_png, dpi=150)  # Salva il grafico in PNG con nome univoco
    plt.close(fig)  # Chiude la figura
    print(f"Registrato '{file_csv.name}' e salvato '{file_png.name}'")  # Conferma il salvataggio dei file per questa configurazione


def grafico_5_esposizione_e_snr(sole: Stella, lambdas_m: np.ndarray):  # Genera il grafico sull'effetto del tempo di esposizione su N_bar e SNR
    """Grafico 5: effetto del tempo di esposizione t su conteggi attesi N_bar e SNR = sqrt(N_bar)."""  # Docstring di grafico_5_esposizione_e_snr
    atm = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True)  # Crea l'atmosfera completa allo zenit
    n0_sole = sole.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)  # Calcola lo spettro solare a 1 UA fuori atmosfera
    n_obs = atm.osserva_spettro(lambdas_m, n0_sole, theta_rad=0.0)  # Calcola lo spettro solare osservato al suolo

    area_prova = 2.5e-16  # Area di raccolta di prova in m^2
    sensibilita_prova = 1.0  # Efficienza quantica costante di prova
    tempi_s = [0.2, 1.0, 5.0, 25.0]  # Lista di tempi di esposizione crescenti in secondi
    d_lam = np.gradient(lambdas_m)  # Larghezza in metri di ciascun bin spettrale
    lam_nm = lambdas_m * 1e9  # Lunghezze d'onda in nanometri per gli assi

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # Crea la figura con due pannelli affiancati
    fig.suptitle("Effetto del Tempo di Esposizione t su Conteggi Attesi N̄ e SNR", fontsize=13)  # Titolo principale della figura

    for t_exp in tempi_s:  # Itera sui diversi tempi di esposizione
        sens = Sensore(f"Sensore t={t_exp:g}s", area=area_prova, sensibilita=sensibilita_prova, tempo_esposizione=t_exp)  # Crea il sensore con tempo t_exp
        qe = sens.efficienza_spettrale(lambdas_m)  # Calcola l'efficienza quantica lungo la griglia
        n_bar_bin = n_obs * qe * sens.area * sens.tempo_esposizione * d_lam  # Calcola il conteggio medio atteso N_bar per bin
        snr_bin = np.array([sens.snr(val) for val in n_bar_bin], dtype=float)  # Calcola SNR = sqrt(N_bar) per ciascun bin
        ax1.plot(lam_nm, n_bar_bin, label=f"t = {t_exp:g} s", lw=2)  # Traccia N_bar per il tempo di esposizione corrente
        ax2.plot(lam_nm, snr_bin, label=f"t = {t_exp:g} s", lw=2)  # Traccia l'SNR per il tempo di esposizione corrente

    ax1.set_title("Conteggi Medi Attesi N̄ per Bin al Variare di t")  # Titolo del riquadro sinistro
    ax1.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X sinistro
    ax1.set_ylabel("Conteggi medi N̄ per bin")  # Etichetta asse Y sinistro
    ax1.grid(True, alpha=0.3)  # Attiva una griglia leggera
    ax1.legend()  # Mostra la legenda dei tempi di esposizione

    ax2.set_title("Rapporto Segnale/Rumore SNR = √N̄ al Variare di t")  # Titolo del riquadro destro
    ax2.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X destro
    ax2.set_ylabel("SNR = √N̄")  # Etichetta asse Y destro
    ax2.grid(True, alpha=0.3)  # Attiva una griglia leggera
    ax2.legend()  # Mostra la legenda dei tempi di esposizione

    plt.tight_layout()  # Ottimizza gli spazi tra i due riquadri
    plt.savefig("05_esposizione_e_snr.png", dpi=150)  # Salva il grafico in PNG
    plt.close(fig)  # Chiude la figura per liberare memoria


def grafico_6_tramonto_stella_conosciuta(lambdas_m: np.ndarray):  # Genera il grafico dell'effetto tramonto per una stella diversa dal Sole
    """Grafico 6: effetto del tramonto con la Terra a 1 UA attorno a Vega (9600 K)."""  # Docstring di grafico_6_tramonto_stella_conosciuta
    vega = Stella("Vega", temperatura=9600.0, raggio_m=2.5 * Stella.R_SOLE)  # Crea l'istanza di Vega (9600 K)
    atm = crea_atmosfera_con_ozono(abilita_rayleigh=True, abilita_ozono=True)  # Crea l'atmosfera terrestre completa
    n0_vega = vega.densita_fotoni_a_distanza(lambdas_m, distanza_orbita_m=Stella.UA)  # Calcola lo spettro di Vega a 1 UA fuori atmosfera

    angoli_deg = [0, 60, 80, 88]  # Angoli zenitali dallo zenit (0°) al tramonto quasi radente (88°)
    lam_nm = lambdas_m * 1e9  # Lunghezze d'onda in nanometri
    d_lam = np.gradient(lambdas_m)  # Ampiezza di ciascun bin in metri
    sens = Sensore("Sensore Vega", area=2.5e-16, sensibilita=1.0, tempo_esposizione=1.0)  # Sensore di riferimento per calcolare l'SNR

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # Crea la figura con due pannelli affiancati
    fig.suptitle("Effetto del Tramonto con Vega (9600 K, Terra a 1 UA)", fontsize=13)  # Titolo generale della figura

    for deg in angoli_deg:  # Itera sui quattro angoli zenitali
        theta_rad = np.deg2rad(deg)  # Converte l'angolo da gradi a radianti
        n_obs = atm.osserva_spettro(lambdas_m, n0_vega, theta_rad=theta_rad)  # Calcola lo spettro di Vega osservato a theta_rad
        n_norm = n_obs / np.max(n_obs)  # Normalizza lo spettro al massimo per confrontare la forma
        ax1.plot(lam_nm, n_norm, label=f"θ = {deg}°", lw=2)  # Traccia lo spettro normalizzato per l'angolo corrente

    ax1.set_title("Spettro Normalizzato di Vega al Variare di θ")  # Titolo del riquadro sinistro
    ax1.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X sinistro
    ax1.set_ylabel("Intensità relativa (normalizzata al massimo)")  # Etichetta asse Y sinistro
    ax1.set_xlim(350, 900)  # Restringe l'asse X alla banda visibile e vicino IR
    ax1.grid(True, alpha=0.3)  # Attiva una griglia leggera
    ax1.legend()  # Mostra la legenda degli angoli

    for deg in [0, 80, 88]:  # Seleziona tre angoli chiave per il confronto dell'SNR
        theta_rad = np.deg2rad(deg)  # Converte l'angolo in radianti
        n_obs = atm.osserva_spettro(lambdas_m, n0_vega, theta_rad=theta_rad)  # Spettro osservato a theta_rad
        n_bar_bin = n_obs * sens.efficienza_spettrale(lambdas_m) * sens.area * sens.tempo_esposizione * d_lam  # Conteggi medi attesi per bin
        snr_bin = np.array([sens.snr(val) for val in n_bar_bin], dtype=float)  # Calcola SNR = sqrt(N_bar) per bin
        ax2.plot(lam_nm, np.maximum(snr_bin, 1e-20), label=f"θ = {deg}°", lw=2)  # Traccia l'SNR su scala logaritmica

    ax2.set_title("SNR di Vega al Suolo per Diversi Angoli Zenitali")  # Titolo del riquadro destro
    ax2.set_xlabel("Lunghezza d'onda λ [nm]")  # Etichetta asse X destro
    ax2.set_ylabel("SNR = √N̄")  # Etichetta asse Y destro
    ax2.set_yscale("log")  # Scala logaritmica per apprezzare il crollo nell'UV/blu al tramonto
    ax2.grid(True, alpha=0.3)  # Attiva una griglia leggera
    ax2.legend()  # Mostra la legenda

    plt.tight_layout()  # Ottimizza gli spazi tra i due pannelli
    plt.savefig("06_tramonto_vega.png", dpi=150)  # Salva il grafico in PNG
    plt.close(fig)  # Chiude la figura


def main():  # Funzione principale che coordina l'esecuzione completa della simulazione
    sole = Stella("Sole", temperatura=5750.0, raggio_m=Stella.R_SOLE)  # Crea l'istanza del Sole (T0 = 5750 K)
    lambdas_m = np.linspace(300e-9, 900e-9, 601)  # Definisce la griglia spettrale da 300 nm a 900 nm

    grafico_1_atmosfera_e_configurazioni(sole, lambdas_m)  # Genera 01_atmosfera_configurazioni.png
    stelle_base = [
        Stella("Proxima Centauri", temperatura=3050.0, raggio_m=0.154 * Stella.R_SOLE),
        Stella("Sole", temperatura=5750.0, raggio_m=Stella.R_SOLE),
        Stella("Vega", temperatura=9600.0, raggio_m=2.5 * Stella.R_SOLE),
    ]
    grafico_2_stelle_e_sensori(lambdas_m, stelle=stelle_base)

    # Esempio: aggiungi una nuova stella (es. Sirio) o modifica una esistente e rilancia
    stelle_con_sirio = stelle_base + [
        Stella("Sirio A", temperatura=9940.0, raggio_m=1.71 * Stella.R_SOLE),
    ]
    stelle_con_polare = stelle_con_sirio + [
        Stella("Polaris", temperatura=6015.0, raggio_m=46.27 * Stella.R_SOLE)
    ]
    grafico_2_stelle_e_sensori(lambdas_m, stelle=stelle_con_sirio)
    grafico_2_stelle_e_sensori(lambdas_m, stelle=stelle_con_polare)
    grafico_2_stelle_e_sensori(lambdas_m)  # Genera 02_stelle_e_sensori.png
    grafico_3_effetto_tramonto(sole, lambdas_m)  # Genera 03_effetto_tramonto.png
    print("Grafici 1-3 salvati.")  # Conferma salvataggio primi tre grafici

    sensori_prova = [  # Elenco di sensori per confrontare teorico vs sperimentale senza sovrascrivere i file
        Sensore("Sensore Base", area=2.5e-16, sensibilita=1.0, tempo_esposizione=1.0),  # Configurazione di riferimento
        Sensore("Esposizione Lunga", area=2.5e-16, sensibilita=1.0, tempo_esposizione=5.0),  # Tempo di posa 5x
        Sensore("Area Doppia", area=5.0e-16, sensibilita=1.0, tempo_esposizione=1.0),  # Area di raccolta 2x
        Sensore("Esposizione breve", area=2.5e-16, sensibilita=1.0, tempo_esposizione=0.1 )
    ]  # Chiude la lista sensori_prova
    for sens in sensori_prova:  # Esegue la registrazione CSV e il grafico per ciascun sensore
        registra_e_confronta_teorico_sperimentale(sole, lambdas_m, sensore=sens)  # Salva CSV e PNG con suffisso dedicato

    grafico_5_esposizione_e_snr(sole, lambdas_m)  # Genera 05_esposizione_e_snr.png
    grafico_6_tramonto_stella_conosciuta(lambdas_m)  # Genera 06_tramonto_vega.png
    print("Grafici 5-6 salvati.")  # Conferma salvataggio grafici extra


if __name__ == "__main__":  # Avvia main() solo quando lo script viene eseguito direttamente
    main()  # Esegue la simulazione completa