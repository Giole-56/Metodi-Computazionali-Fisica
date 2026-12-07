from pathlib import Path  # Importa Path per gestire percorsi di file e cartelle in modo portabile
import numpy as np  # Importa NumPy per calcoli numerici e array vettoriali
from scipy import integrate, interpolate  # Importa i moduli di integrazione e interpolazione di SciPy


class Stella:  # Definisce la classe Stella per modellare l'emissione radiativa di una stella
    """Rappresenta una stella caratterizzata da un nome, temperatura e raggio opzionale."""  # Docstring della classe Stella

    # Costanti fisiche e astronomiche fondamentali  # Commento di intestazione per le costanti di classe
    h = 6.62607015e-34      # Costante di Planck (J s)
    c = 2.99792458e8        # Velocità della luce nel vuoto (m/s)
    k_B = 1.380649e-23      # Costante di Boltzmann (J/K)
    R_SOLE = 6.9634e8       # Raggio solare medio (m)
    UA = 1.495978707e11     # Unità astronomica (m)

    def __init__(self, nome: str, temperatura: float, raggio_m: float | None = None):  # Costruttore della classe Stella
        self.nome = nome  # Salva il nome della stella
        self.temperatura = float(temperatura)  # Temperatura in Kelvin (K)
        self.raggio_m = float(raggio_m) if raggio_m is not None else None  # Raggio in metri (m)

    def emissione_corpo_nero(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola la radianza spettrale di corpo nero
        """
        Calcola la radianza spettrale di Planck B(lambda, T)
        in funzione di un array di lunghezze d'onda (in metri).
        """  # Docstring di emissione_corpo_nero
        esponente = np.clip((self.h * self.c) / (lambdas * self.k_B * self.temperatura), None, 700)  # Calcola e limita l'esponente di Planck per evitare overflow
        num = 2 * self.h * self.c**2  # Calcola il numeratore della legge di Planck per la radianza
        den = (lambdas**5) * (np.exp(esponente) - 1)  # Calcola il denominatore della legge di Planck per la radianza
        return num / den  # Restituisce B(lambda, T)

    def densita_fotoni(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola la densità spettrale di fotoni emessi
        """
        Calcola la densità spettrale di fotoni D(lambda, T)
        in funzione di un array di lunghezze d'onda (in metri).
        """  # Docstring di densita_fotoni
        esponente = np.clip((self.h * self.c) / (lambdas * self.k_B * self.temperatura), None, 700)  # Calcola e limita l'esponente di Planck per evitare overflow
        num = 2 * self.c  # Calcola il numeratore per la densità spettrale di fotoni
        den = (lambdas**4) * (np.exp(esponente) - 1)  # Calcola il denominatore per la densità spettrale di fotoni
        return num / den  # Restituisce D(lambda, T)

    def densita_fotoni_a_distanza(  # Scala la densità fotonica dalla superficie stellare a una distanza orbitale
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda in metri
        distanza_orbita_m: float,  # Distanza dal centro della stella in metri
        raggio_stella_m: float | None = None,  # Raggio stellare opzionale in metri
    ) -> np.ndarray:  # Restituisce l'array della densità fotonica alla distanza richiesta
        """
        Scala la densità spettrale di fotoni dalla superficie stellare alla distanza
        orbitale tramite il fattore geometrico (R_stella / d_orbita)^2.
        """  # Docstring di densita_fotoni_a_distanza
        r_eff = raggio_stella_m if raggio_stella_m is not None else self.raggio_m  # Seleziona il raggio esplicito o quello salvato sull'oggetto
        if r_eff is None:  # Controlla che sia disponibile un raggio stellare valido
            raise ValueError(  # Solleva ValueError se manca il raggio stellare
                "Specifica 'raggio_stella_m' oppure imposta 'raggio_m' nella stella."  # Messaggio di errore
            )  # Chiude la chiamata a raise ValueError
        if r_eff <= 0 or distanza_orbita_m <= 0:  # Verifica che raggio e distanza orbitale siano positivi
            raise ValueError("Raggio stellare e distanza orbitale devono essere maggiori di 0.")  # Solleva ValueError se non positivi

        fattore_geometrico = (r_eff / distanza_orbita_m) ** 2  # Calcola la diluizione geometrica (R / d)^2
        return self.densita_fotoni(lambdas) * fattore_geometrico  # Restituisce la densità fotonica scalata alla distanza

    # =========================================================================  # Separatore grafico per sezione metodi di integrazione
    # METODI DI INTEGRAZIONE  # Titolo della sezione sui metodi di integrazione
    # =========================================================================  # Separatore grafico per sezione metodi di integrazione

    def flusso_fotonico_banda(self, lambda_min: float, lambda_max: float, trasmissivita_fn=None) -> float:  # Integra il flusso fotonico su un intervallo di lunghezze d'onda
        """
        Integra la densità spettrale di fotoni D(lambda, T) tra lambda_min e lambda_max
        usando quadratura adattiva (scipy.integrate.quad).
        """  # Docstring di flusso_fotonico_banda
        def integranda(lam):  # Definisce la funzione integranda per una singola lunghezza d'onda lam
            d_lam = self.densita_fotoni(np.array([lam]))[0]  # Valuta D(lam, T) estraendo lo scalare dall'array
            if trasmissivita_fn is not None:  # Verifica se è fornita una funzione di trasmittività
                return d_lam * trasmissivita_fn(lam)  # Moltiplica la densità fotonica per la trasmittività a lam
            return d_lam  # Restituisce la densità fotonica non filtrata

        flusso, _ = integrate.quad(integranda, lambda_min, lambda_max, limit=100)  # Calcola l'integrale adattivo tra lambda_min e lambda_max
        return float(flusso)  # Restituisce il valore integrato come float

    def flusso_fotonico_da_array(self, lambdas: np.ndarray, trasmissivita: np.ndarray = None) -> float:  # Integra lo spettro su una griglia discreta con Simpson
        """
        Integra numericamente lo spettro su una griglia discreta di lunghezze d'onda
        tramite la regola di Simpson.
        """  # Docstring di flusso_fotonico_da_array
        spettro = self.densita_fotoni(lambdas)  # Calcola D(lambda, T) su tutta la griglia lambdas
        if trasmissivita is not None:  # Controlla se è presente un array di trasmittività
            spettro = spettro * trasmissivita  # Applica punto per punto la trasmittività allo spettro
        return float(integrate.simpson(y=spettro, x=lambdas))  # Integra numericamente con il metodo di Simpson rispetto a lambdas

    def radianza_integrata(  # Integra la radianza spettrale B(lambda, T) su una banda
        self,  # Riferimento all'istanza corrente
        lambda_min: float,  # Estremo inferiore della banda in metri
        lambda_max: float,  # Estremo superiore della banda in metri
        emisferica: bool = False,  # Se True moltiplica per pi greco per ottenere l'emittanza emisferica
    ) -> float:  # Restituisce la radianza o emittanza integrata nella banda
        """
        Integra la radianza spettrale B(lambda, T) nella banda [lambda_min, lambda_max].
        """  # Docstring di radianza_integrata
        potenza, _ = integrate.quad(  # Integra numericamente B(lam, T) tra lambda_min e lambda_max
            lambda lam: self.emissione_corpo_nero(np.array([lam]))[0],  # Funzione anonima che valuta B(lam, T) in lam
            lambda_min,  # Limite inferiore di integrazione
            lambda_max,  # Limite superiore di integrazione
            limit=100,  # Numero massimo di suddivisioni per la quadratura adattiva
        )  # Chiude la chiamata a integrate.quad
        if emisferica:  # Se richiesto il passaggio da radianza ad emittanza su un emisfero
            potenza *= np.pi  # Moltiplica per pi greco (fattore geometrico lambertiano)
        return float(potenza)  # Restituisce il risultato come float

    # =========================================================================  # Separatore grafico per sezione metodi di derivazione
    # METODI DI DERIVAZIONE  # Titolo della sezione sui metodi di derivazione
    # =========================================================================  # Separatore grafico per sezione metodi di derivazione

    def derivata_spettro_fotoni(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola la derivata prima di D(lambda, T) rispetto a lambda
        """
        Calcola la derivata prima dD(lambda, T)/dlambda lungo l'array delle lunghezze d'onda.
        """  # Docstring di derivata_spettro_fotoni
        spettro = self.densita_fotoni(lambdas)  # Valuta la densità spettrale di fotoni sull'array lambdas
        return np.gradient(spettro, lambdas)  # Calcola la derivata numerica con differenze finite centrali

    def derivata_radianza(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola la derivata prima di B(lambda, T) rispetto a lambda
        """
        Calcola la derivata prima dB(lambda, T)/dlambda della curva di Planck.
        """  # Docstring di derivata_radianza
        radianza = self.emissione_corpo_nero(lambdas)  # Valuta la radianza spettrale sull'array lambdas
        return np.gradient(radianza, lambdas)  # Calcola la derivata numerica rispetto a lambdas

    def lunghezza_onda_picco_fotoni(  # Stima la lunghezza d'onda del picco della densità fotonica
        self,  # Riferimento all'istanza corrente
        lambda_min: float | None = None,  # Limite inferiore opzionale della griglia di ricerca
        lambda_max: float | None = None,  # Limite superiore opzionale della griglia di ricerca
        n_punti: int = 10000,  # Numero di punti della griglia di campionamento
    ) -> float:  # Restituisce la lunghezza d'onda del picco in metri
        """
        Trova la lunghezza d'onda di massima densità fotonica D(lambda, T) [in metri]
        cercando lo zero della derivata dD/dlambda attorno alla stima teorica.
        """  # Docstring di lunghezza_onda_picco_fotoni
        if self.temperatura <= 0:  # Verifica che la temperatura sia strettamente positiva
            raise ValueError("La temperatura della stella deve essere maggiore di 0 K.")  # Solleva ValueError se T <= 0

        lambda_stima = 3.669e-3 / self.temperatura  # Stima approssimata del picco fotonico con la legge di spostamento
        if lambda_min is None:  # Se non specificato, imposta il minimo a 0.2 volte la stima
            lambda_min = lambda_stima * 0.2  # Calcola lambda_min
        if lambda_max is None:  # Se non specificato, imposta il massimo a 5.0 volte la stima
            lambda_max = lambda_stima * 5.0  # Calcola lambda_max

        lambdas = np.linspace(lambda_min, lambda_max, n_punti)  # Crea una griglia equispaziata di lunghezze d'onda
        derivata = self.derivata_spettro_fotoni(lambdas)  # Calcola dD/dlambda lungo la griglia

        idx_zero = np.where(np.diff(np.sign(derivata)) < 0)[0]  # Cerca i cambi di segno della derivata da positivo a negativo (massimo)
        if len(idx_zero) > 0:  # Se trova almeno un attraversamento verso il basso
            return float(lambdas[idx_zero[0]])  # Restituisce la lunghezza d'onda corrispondente al primo massimo trovato
        return float(lambdas[np.argmax(self.densita_fotoni(lambdas))])  # Ripiego: restituisce l'argomento del massimo diretto di D(lambda, T)

    def __lt__(self, altro):  # Definisce l'operatore '<' confrontando le temperature delle stelle
        if not isinstance(altro, Stella):  # Verifica che l'altro oggetto sia un'istanza di Stella
            return NotImplemented  # Indica a Python di non supportare il confronto con altri tipi
        return self.temperatura < altro.temperatura  # Restituisce True se questa stella è più fredda dell'altra

    def __gt__(self, altro):  # Definisce l'operatore '>' confrontando le temperature delle stelle
        if not isinstance(altro, Stella):  # Verifica che l'altro oggetto sia un'istanza di Stella
            return NotImplemented  # Indica a Python di non supportare il confronto con altri tipi
        return self.temperatura > altro.temperatura  # Restituisce True se questa stella è più calda dell'altra

    def __repr__(self):  # Definisce la rappresentazione testuale ufficiale dell'oggetto Stella
        r_info = f", R={self.raggio_m:.3e} m" if self.raggio_m is not None else ""  # Formatta il raggio se presente, altrimenti stringa vuota
        return f"Stella(nome='{self.nome}', T={self.temperatura} K{r_info})"  # Restituisce la stringa descrittiva della stella


class Sensore:  # Definisce la classe Sensore per modellare la rivelazione dei fotoni e il rumore
    """Rappresenta un sensore con area, sensibilità e tempo di esposizione."""  # Docstring della classe Sensore

    def __init__(self, nome: str, area: float, sensibilita, tempo_esposizione: float):  # Costruttore della classe Sensore
        self.nome = nome  # Salva il nome del sensore
        self.area = float(area)  # Salva l'area di raccolta in m^2
        self.sensibilita = sensibilita  # Salva la sensibilità (costante numerica o funzione di lambda)
        self.tempo_esposizione = float(tempo_esposizione)  # Salva il tempo di esposizione in secondi

    def efficienza_spettrale(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola l'efficienza quantica lungo lambdas
        """Restituisce l'efficienza quantica epsilon(lambda) lungo l'array di lunghezze d'onda."""  # Docstring di efficienza_spettrale
        lam = np.asarray(lambdas, dtype=float)  # Converte l'ingresso in un array NumPy di float
        if callable(self.sensibilita):  # Controlla se la sensibilità è una funzione richiamabile
            return np.asarray(self.sensibilita(lam), dtype=float)  # Valuta la funzione su lam e converte in array float
        return np.full_like(lam, float(self.sensibilita), dtype=float)  # Restituisce un array costante con il valore di sensibilità

    def calcola_conteggi_da_spettro(self, lambdas: np.ndarray, flusso_spettrale: np.ndarray) -> float:  # Integra il numero medio di conteggi attesi
        """
        Calcola il conteggio medio atteso N_bar integrando sullo spettro
        flusso_spettrale(lambda) * epsilon(lambda) * A * t.
        """  # Docstring di calcola_conteggi_da_spettro
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array float
        flusso = np.asarray(flusso_spettrale, dtype=float)  # Converte flusso_spettrale in array float
        qe = self.efficienza_spettrale(lam)  # Calcola l'efficienza spettrale su lam
        segnale_spettrale = flusso * qe * self.area * self.tempo_esposizione  # Calcola il tasso spettrale di conteggi rivelati
        return float(integrate.simpson(y=segnale_spettrale, x=lam))  # Integra il segnale spettrale su lambda con Simpson

    def conteggi_cumulativi(self, lambdas: np.ndarray, flusso_spettrale: np.ndarray) -> np.ndarray:  # Calcola la curva cumulativa dei conteggi rispetto a lambda
        """Calcola l'integrale cumulativo dei conteggi al variare della lunghezza d'onda."""  # Docstring di conteggi_cumulativi
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array float
        flusso = np.asarray(flusso_spettrale, dtype=float)  # Converte flusso_spettrale in array float
        qe = self.efficienza_spettrale(lam)  # Calcola l'efficienza spettrale su lam
        segnale_spettrale = flusso * qe * self.area * self.tempo_esposizione  # Calcola il segnale spettrale rivelato
        return integrate.cumulative_trapezoid(y=segnale_spettrale, x=lam, initial=0.0)  # Calcola l'integrale cumulativo con regola del trapezio partendo da 0

    def tasso_variazione_segnale(self, lambdas: np.ndarray, flusso_spettrale: np.ndarray) -> np.ndarray:  # Calcola la derivata del segnale spettrale rispetto a lambda
        """Calcola la derivata del segnale spettrale rispetto a lambda."""  # Docstring di tasso_variazione_segnale
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array float
        flusso = np.asarray(flusso_spettrale, dtype=float)  # Converte flusso_spettrale in array float
        qe = self.efficienza_spettrale(lam)  # Calcola l'efficienza spettrale su lam
        segnale_spettrale = flusso * qe * self.area * self.tempo_esposizione  # Calcola il segnale spettrale rivelato
        return np.gradient(segnale_spettrale, lam)  # Calcola la derivata numerica rispetto a lambda

    def _campiona_rumore(self, segnale_medio: float, rng: np.random.Generator | None = None) -> int:  # Campiona una misura casuale con distribuzione di Poisson
        """Genera il conteggio misurato K attorno a N_bar tramite distribuzione di Poisson."""  # Docstring di _campiona_rumore
        if segnale_medio <= 0:  # Se il segnale medio atteso è nullo o negativo
            return 0  # Restituisce 0 conteggi
        gen = rng if rng is not None else np.random.default_rng()  # Usa il generatore casuale fornito oppure ne crea uno predefinito
        return int(gen.poisson(segnale_medio))  # Estrae un campione da distribuzione di Poisson con media N_bar

    def simula_misura_da_spettro(  # Simula una singola acquisizione rumorosa a partire da uno spettro
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda
        flusso_spettrale: np.ndarray,  # Array del flusso spettrale incidente
        rng: np.random.Generator | None = None,  # Generatore casuale NumPy opzionale
    ) -> int:  # Restituisce il numero intero di conteggi misurati K
        """Calcola N_bar dallo spettro e restituisce una singola misura rumorosa K."""  # Docstring di simula_misura_da_spettro
        segnale_medio = self.calcola_conteggi_da_spettro(lambdas, flusso_spettrale)  # Calcola il valore medio atteso N_bar
        return self._campiona_rumore(segnale_medio, rng=rng)  # Genera e restituisce il conteggio rumoroso K

    @staticmethod  # Dichiara il metodo successivo come statico (non dipende dall'istanza)
    def snr(segnale_medio: float) -> float:  # Calcola il rapporto segnale/rumore per statistica poissoniana
        """Calcola il rapporto segnale/rumore SNR = sqrt(N_bar)."""  # Docstring di snr
        return float(np.sqrt(segnale_medio)) if segnale_medio > 0 else 0.0  # Restituisce sqrt(N_bar) se positivo, altrimenti 0.0

    def __repr__(self):  # Definisce la rappresentazione testuale ufficiale dell'oggetto Sensore
        sens_str = "funzione(lambda)" if callable(self.sensibilita) else f"{self.sensibilita}"  # Formatta la sensibilità a seconda che sia funzione o numero
        return (  # Restituisce la stringa descrittiva del sensore
            f"Sensore(nome='{self.nome}', area={self.area} m^2, "  # Include nome e area del sensore
            f"sensibilita={sens_str}, tempo_esposizione={self.tempo_esposizione} s)"  # Include sensibilità e tempo di esposizione
        )  # Chiude il valore di ritorno di __repr__


class Atmosfera:  # Definisce la classe Atmosfera per modellare l'attenuazione atmosferica della luce
    """
    Modella la propagazione della luce nell'atmosfera terrestre includendo:
- spessore di massa d'aria S(theta)
- scattering di Rayleigh
- assorbimento dell'ozono (O3) da sezione d'urto tabulata
    """  # Docstring della classe Atmosfera

    R_TERRA = 6.371e6           # Raggio medio terrestre (m)
    S_ZENITH_DEFAULT = 8000.0   # Spessore efficace allo zenit (m)
    N_ARIA_DEFAULT = 1.00029    # Indice di rifrazione dell'aria
    N_MOLEC_DEFAULT = 2.504e25  # Densità molecolare dell'aria (molecole / m^3)

    def __init__(  # Costruttore della classe Atmosfera
        self,  # Riferimento all'istanza corrente
        abilita_rayleigh: bool = True,  # Abilita o disabilita lo scattering di Rayleigh
        abilita_ozono: bool = True,  # Abilita o disabilita l'assorbimento dell'ozono
        s_zenith: float = S_ZENITH_DEFAULT,  # Spessore atmosferico efficace allo zenit in metri
        r_terra: float = R_TERRA,  # Raggio terrestre in metri
        n_aria: float = N_ARIA_DEFAULT,  # Indice di rifrazione dell'aria
        densita_molecole: float = N_MOLEC_DEFAULT,  # Densità numerica di molecole d'aria in m^-3
        colonna_ozono: float = 8.0e22,        # Colonna efficace O3 (molecole / m^2)
        percorso_ozono: float = 1.0,          # Fattore moltiplicativo del percorso O3
        temperatura_ozono: float = 223.0,     # Temperatura efficace O3 (K)
        temperature_colonne_o3: list[float] | np.ndarray | None = None,  # Temperature associate alle colonne del file ozono
        file_ozono: str | Path | None = None, # Percorso a 'SCIA O3 Temp cross-section V4.1.DAT'
        unita_lambda_file: str = "nm",        # 'nm' oppure 'm'
        unita_sigma_file: str = "cm2",        # 'cm2' oppure 'm2'
    ):  # Chiude la firma di Atmosfera.__init__
        self.abilita_rayleigh = bool(abilita_rayleigh)  # Salva il flag booleano per Rayleigh
        self.abilita_ozono = bool(abilita_ozono)  # Salva il flag booleano per l'ozono
        self.s_zenith = float(s_zenith)  # Salva lo spessore allo zenit in metri
        self.r_terra = float(r_terra)  # Salva il raggio terrestre in metri
        self.n_aria = float(n_aria)  # Salva l'indice di rifrazione dell'aria
        self.densita_molecole = float(densita_molecole)  # Salva la densità molecolare
        self.colonna_ozono = float(colonna_ozono)  # Salva la colonna efficace di ozono
        self.percorso_ozono = float(percorso_ozono)  # Salva il fattore moltiplicativo del percorso O3
        self.temperatura_ozono = float(temperatura_ozono)  # Salva la temperatura efficace dell'ozono in K
        self._temp_colonne_o3 = (  # Inizializza l'array delle temperature associate alle colonne del file O3
            np.asarray(temperature_colonne_o3, dtype=float)  # Converte in array float se fornito
            if temperature_colonne_o3 is not None  # Verifica se è stato passato temperature_colonne_o3
            else None  # Altrimenti imposta a None
        )  # Chiude l'assegnazione di self._temp_colonne_o3

        self._sigma_interp_1d = None  # Inizializza l'interpolatore 1D della sezione d'urto dell'ozono
        self._sigma_interp_2d = None  # Inizializza l'interpolatore 2D (lunghezza d'onda, temperatura) dell'ozono
        self._lambda_min_ozono = None  # Inizializza la lunghezza d'onda minima coperta dai dati dell'ozono
        self._lambda_max_ozono = None  # Inizializza la lunghezza d'onda massima coperta dai dati dell'ozono

        if file_ozono is not None:  # Se è stato fornito un file di sezione d'urto dell'ozono
            self.carica_sezione_urto_ozono(  # Carica i dati dal file e costruisce gli interpolatori
                str(file_ozono),  # Converte il percorso in stringa
                unita_lambda=unita_lambda_file,  # Passa l'unità di misura delle lunghezze d'onda nel file
                unita_sigma=unita_sigma_file,  # Passa l'unità di misura della sezione d'urto nel file
                temperature_colonne=self._temp_colonne_o3,  # Passa le temperature delle colonne se disponibili
            )  # Chiude la chiamata a carica_sezione_urto_ozono

    def configura(  # Aggiorna rapidamente i parametri fisici dell'atmosfera
        self,  # Riferimento all'istanza corrente
        rayleigh: bool | None = None,  # Nuovo stato opzionale per Rayleigh
        ozono: bool | None = None,  # Nuovo stato opzionale per l'ozono
        colonna_ozono: float | None = None,  # Nuova colonna efficace O3 opzionale
        percorso_ozono: float | None = None,  # Nuovo fattore percorso O3 opzionale
        temperatura_ozono: float | None = None,  # Nuova temperatura efficace O3 opzionale
    ):  # Chiude la firma di configura
        """Aggiorna in modo rapido la configurazione fisica dell'atmosfera."""  # Docstring di configura
        if rayleigh is not None:  # Aggiorna abilita_rayleigh solo se specificato
            self.abilita_rayleigh = bool(rayleigh)  # Imposta il nuovo valore booleano
        if ozono is not None:  # Aggiorna abilita_ozono solo se specificato
            self.abilita_ozono = bool(ozono)  # Imposta il nuovo valore booleano
        if colonna_ozono is not None:  # Aggiorna colonna_ozono solo se specificato
            self.colonna_ozono = float(colonna_ozono)  # Imposta il nuovo valore float
        if percorso_ozono is not None:  # Aggiorna percorso_ozono solo se specificato
            self.percorso_ozono = float(percorso_ozono)  # Imposta il nuovo valore float
        if temperatura_ozono is not None:  # Aggiorna temperatura_ozono solo se specificato
            self.temperatura_ozono = float(temperatura_ozono)  # Imposta il nuovo valore float

    # =========================================================================  # Separatore grafico per sezione spessore di massa d'aria
    # SPESSORE DI MASSA D'ARIA  # Titolo della sezione sullo spessore di massa d'aria
    # =========================================================================  # Separatore grafico per sezione spessore di massa d'aria

    def spessore_orizzontale(self) -> float:  # Calcola il percorso atmosferico all'orizzonte (theta = pi/2)
        """Calcola S_oriz = sqrt((R_T + S_zenith)^2 - R_T^2) trascurando la rifrazione."""  # Docstring di spessore_orizzontale
        return float(np.sqrt((self.r_terra + self.s_zenith) ** 2 - self.r_terra ** 2))  # Applica il teorema di Pitagora su geometria sferica

    def spessore_massa_aria(self, theta_rad: float | np.ndarray) -> float | np.ndarray:  # Calcola il percorso ottico S(theta) per angolo zenitale theta
        """Calcola lo spessore efficace S_theta in funzione dell'angolo zenitale theta (in radianti)."""  # Docstring di spessore_massa_aria
        cos_t = np.cos(theta_rad)  # Calcola il coseno dell'angolo zenitale
        rt = self.r_terra  # Abbrevia il raggio terrestre
        sz = self.s_zenith  # Abbrevia lo spessore allo zenit
        radicando = np.maximum((rt * cos_t) ** 2 + 2.0 * rt * sz + sz ** 2, 0.0)  # Calcola il radicando evitando valori negativi per arrotondamento
        s_theta = np.sqrt(radicando) - rt * cos_t  # Calcola la lunghezza del cammino in atmosfera sferica
        if np.ndim(theta_rad) == 0:  # Verifica se theta_rad è uno scalare
            return float(s_theta)  # Restituisce uno scalare float
        return s_theta  # Restituisce l'array per ingressi vettoriali

    # =========================================================================  # Separatore grafico per sezione scattering di Rayleigh
    # SCATTERING DI RAYLEIGH  # Titolo della sezione sullo scattering di Rayleigh
    # =========================================================================  # Separatore grafico per sezione scattering di Rayleigh

    def coefficiente_rayleigh(self, lambdas: np.ndarray) -> np.ndarray:  # Calcola il coefficiente di scattering di Rayleigh beta(lambda)
        """Calcola beta(lambda, n, N) = (8 * pi^3 / (3 * lambda^4 * N)) * (n^2 - 1)^2 [m^-1]."""  # Docstring di coefficiente_rayleigh
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array NumPy di float
        fattore_rifrazione = (self.n_aria ** 2 - 1.0) ** 2  # Calcola (n^2 - 1)^2 per l'indice di rifrazione dell'aria
        return ((8.0 * (np.pi ** 3)) / (3.0 * (lam ** 4) * self.densita_molecole)) * fattore_rifrazione  # Restituisce beta(lambda) in m^-1

    def trasmittanza_rayleigh(self, lambdas: np.ndarray, theta_rad: float = 0.0) -> np.ndarray:  # Calcola la trasmittanza dovuta a Rayleigh
        """Calcola exp(-beta(lambda) * S_theta) per lo scattering di Rayleigh."""  # Docstring di trasmittanza_rayleigh
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array NumPy di float
        if not self.abilita_rayleigh:  # Se lo scattering di Rayleigh è disabilitato
            return np.ones_like(lam, dtype=float)  # Restituisce trasmittanza unitaria (nessuna attenuazione)
        s_path = self.spessore_massa_aria(theta_rad)  # Calcola il cammino ottico S_theta all'angolo theta_rad
        beta = self.coefficiente_rayleigh(lam)  # Calcola il coefficiente di Rayleigh beta(lambda)
        return np.exp(-np.clip(beta * s_path, 0.0, 700.0))  # Restituisce exp(-tau_Rayleigh) limitando l'esponente per stabilità numerica

    # =========================================================================  # Separatore grafico per sezione assorbimento dell'ozono
    # ASSORBIMENTO DELL'OZONO (O3)  # Titolo della sezione sull'assorbimento dell'ozono
    # =========================================================================  # Separatore grafico per sezione assorbimento dell'ozono

    def carica_sezione_urto_ozono(  # Legge i dati della sezione d'urto O3 da file e crea gli interpolatori
        self,  # Riferimento all'istanza corrente
        percorso_file: str,  # Percorso del file tabulato
        unita_lambda: str = "nm",  # Unità di lunghezza d'onda nel file ('nm' o 'm')
        unita_sigma: str = "cm2",  # Unità della sezione d'urto nel file ('cm2' o 'm2')
        temperature_colonne: list[float] | np.ndarray | None = None,  # Temperature delle colonne di sigma
    ):  # Chiude la firma di carica_sezione_urto_ozono
        """
        Carica la sezione d'urto dell'ozono da file (es. SCIA O3 Temp cross-section V4.1.DAT)
        e costruisce l'interpolatore in lunghezza d'onda [m] e, se disponibili più colonne
        di temperatura, in temperatura [K]. Restituisce sigma in [m^2].
        """  # Docstring di carica_sezione_urto_ozono
        righe_valide = []  # Lista che raccoglierà le righe numeriche valide lette dal file
        n_colonne_attese = None  # Numero atteso di colonne numeriche per ciascuna riga

        with open(percorso_file, "r", encoding="utf-8", errors="ignore") as f:  # Apre il file di testo in lettura ignorando caratteri non UTF-8
            for riga in f:  # Itera su ogni riga del file
                s = riga.strip()  # Rimuove spazi bianchi e a capo iniziali/finali
                if not s or s.startswith(("#", "!", ";", "/", "*")):  # Salta righe vuote o righe di commento/intestazione
                    continue  # Passa alla riga successiva
                parti = s.replace(",", ".").split()  # Sostituisce eventuali virgole decimali con punti e divide in token
                if len(parti) < 2:  # Verifica che ci siano almeno lunghezza d'onda e una colonna di sigma
                    continue  # Salta righe incomplete
                try:  # Prova a convertire tutti i token della riga in float
                    valori = [float(x) for x in parti]  # Converte i token in numeri float
                except ValueError:  # Se la conversione fallisce (es. testo descrittivo)
                    continue  # Ignora la riga non numerica

                if n_colonne_attese is None:  # Alla prima riga numerica valida
                    n_colonne_attese = len(valori)  # Imposta il numero di colonne attese
                if len(valori) == n_colonne_attese:  # Controlla che la riga abbia lo stesso numero di colonne
                    righe_valide.append(valori)  # Aggiunge la riga valida alla lista

        if not righe_valide:  # Controlla che sia stata trovata almeno una riga valida
            raise ValueError(f"Nessun dato numerico valido trovato nel file: {percorso_file}")  # Solleva ValueError se il file non contiene dati validi

        dati = np.array(righe_valide, dtype=float)  # Converte i dati validi in un array 2D di float
        lam_raw = dati[:, 0]  # Estrae la prima colonna con le lunghezze d'onda grezze
        sig_raw = dati[:, 1:]  # Estrae le colonne successive con i valori grezzi di sezione d'urto

        if unita_lambda == "nm":  # Se le lunghezze d'onda sono in nanometri
            lam_m = lam_raw * 1e-9  # Converte in metri
        elif unita_lambda == "m":  # Se le lunghezze d'onda sono già in metri
            lam_m = lam_raw  # Mantiene il valore in metri
        else:  # Se viene fornita un'unità non supportata
            raise ValueError("unita_lambda deve essere 'nm' o 'm'.")  # Solleva ValueError

        if unita_sigma == "cm2":  # Se la sezione d'urto è in cm^2
            sig_m2 = sig_raw * 1e-4  # Converte in m^2 (1 cm^2 = 10^-4 m^2)
        elif unita_sigma == "m2":  # Se la sezione d'urto è già in m^2
            sig_m2 = sig_raw  # Mantiene il valore in m^2
        else:  # Se viene fornita un'unità non supportata
            raise ValueError("unita_sigma deve essere 'cm2' o 'm2'.")  # Solleva ValueError

        ordine = np.argsort(lam_m)  # Trova l'ordinamento crescente delle lunghezze d'onda
        lam_m = lam_m[ordine]  # Ordina le lunghezze d'onda in ordine crescente
        sig_m2 = sig_m2[ordine]  # Riordina la sezione d'urto coerentemente con le lunghezze d'onda

        lam_uniche, idx_unici = np.unique(lam_m, return_index=True)  # Estrae le lunghezze d'onda uniche e i relativi indici
        sig_uniche = sig_m2[idx_unici]  # Filtra le righe della sezione d'urto corrispondenti alle lunghezze d'onda uniche

        self._lambda_min_ozono = float(lam_uniche[0])  # Salva la lunghezza d'onda minima disponibile
        self._lambda_max_ozono = float(lam_uniche[-1])  # Salva la lunghezza d'onda massima disponibile
        self._sigma_interp_2d = None  # Resetta l'interpolatore 2D prima di costruirlo se necessario

        n_temp_cols = sig_uniche.shape[1]  # Determina quante colonne di temperatura sono presenti
        if n_temp_cols > 1:  # Se ci sono più colonne di sezione d'urto (dipendenza dalla temperatura)
            if temperature_colonne is not None and len(temperature_colonne) == n_temp_cols:  # Se sono fornite le temperature esatte delle colonne
                temps = np.asarray(temperature_colonne, dtype=float)  # Converte le temperature in array float
            else:  # Altrimenti genera una griglia lineare di temperature predefinita tra 203 K e 293 K
                temps = np.linspace(203.0, 293.0, n_temp_cols)  # Crea l'array delle temperature di riferimento

            idx_t = np.argsort(temps)  # Ordina le temperature in senso crescente
            temps_ord = temps[idx_t]  # Array ordinato delle temperature in K
            sig_ord_t = sig_uniche[:, idx_t]  # Colonne della sezione d'urto ordinate secondo la temperatura
            self._temp_colonne_o3 = temps_ord  # Salva l'array ordinato delle temperature

            self._sigma_interp_2d = interpolate.RegularGridInterpolator(  # Costruisce l'interpolatore bilineare su (lambda, T)
                (lam_uniche, temps_ord),  # Assi della griglia regolare (lunghezza d'onda, temperatura)
                sig_ord_t,  # Valori della sezione d'urto sulla griglia 2D
                method="linear",  # Interpolazione lineare
                bounds_error=False,  # Non solleva errore fuori dai bordi della griglia
                fill_value=None,  # Consente gestione personalizzata dei bordi
            )  # Chiude RegularGridInterpolator
            self._sigma_interp_1d = interpolate.interp1d(  # Costruisce anche un interpolatore 1D di supporto sulla prima temperatura
                lam_uniche,  # Ascisse di lunghezza d'onda
                sig_ord_t[:, 0],  # Valori alla temperatura più bassa
                kind="linear",  # Interpolazione lineare
                bounds_error=False,  # Non solleva errore fuori banda
                fill_value=0.0,  # Restituisce 0.0 fuori banda
            )  # Chiude interp1d
        else:  # Se c'è una sola colonna di sezione d'urto
            self._sigma_interp_1d = interpolate.interp1d(  # Costruisce l'interpolatore 1D in sola lunghezza d'onda
                lam_uniche,  # Ascisse di lunghezza d'onda
                sig_uniche[:, 0],  # Valori della sezione d'urto
                kind="linear",  # Interpolazione lineare
                bounds_error=False,  # Non solleva errore fuori banda
                fill_value=0.0,  # Restituisce 0.0 fuori banda
            )  # Chiude interp1d

    def sezione_urto_ozono(self, lambdas: np.ndarray, temperatura_k: float | None = None) -> np.ndarray:  # Restituisce sigma_O3(lambda, T) in m^2
        """Restituisce sigma_O3(lambda, T) in [m^2] per le lunghezze d'onda fornite [m]."""  # Docstring di sezione_urto_ozono
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array NumPy di float
        if self._sigma_interp_1d is None and self._sigma_interp_2d is None:  # Se nessun dato di ozono è stato caricato
            return np.zeros_like(lam, dtype=float)  # Restituisce un array di zeri

        t_val = float(self.temperatura_ozono if temperatura_k is None else temperatura_k)  # Seleziona la temperatura richiesta o quella di default
        if self._sigma_interp_2d is not None:  # Se è disponibile l'interpolazione 2D in lunghezza d'onda e temperatura
            t_min = float(self._temp_colonne_o3[0])  # Temperatura minima tabulata
            t_max = float(self._temp_colonne_o3[-1])  # Temperatura massima tabulata
            t_clamped = np.clip(t_val, t_min, t_max)  # Limita la temperatura all'intervallo tabulato
            fuori_banda_lam = (lam < self._lambda_min_ozono) | (lam > self._lambda_max_ozono)  # Individua le lunghezze d'onda fuori dal range del file
            lam_clamped = np.clip(lam, self._lambda_min_ozono, self._lambda_max_ozono)  # Limita le lunghezze d'onda all'intervallo tabulato
            punti = np.column_stack([lam_clamped, np.full_like(lam_clamped, t_clamped, dtype=float)])  # Crea le coppie (lambda, T) per l'interpolatore
            sigma = self._sigma_interp_2d(punti)  # Valuta la sezione d'urto interpolata
            sigma = np.where(fuori_banda_lam, 0.0, sigma)  # Azzera sigma dove lambda è fuori dalla banda tabulata
            return np.maximum(sigma, 0.0)  # Garantisce valori non negativi

        return np.maximum(self._sigma_interp_1d(lam), 0.0)  # Valuta l'interpolatore 1D e garantisce valori non negativi

    def trasmittanza_ozono(  # Calcola la trasmittanza atmosferica dovuta all'assorbimento dell'ozono
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda in metri
        theta_rad: float = 0.0,  # Angolo zenitale in radianti
        temperatura_k: float | None = None,  # Temperatura efficace dell'ozono opzionale in K
    ) -> np.ndarray:  # Restituisce l'array di trasmittanza dell'ozono
        """Calcola la trasmittanza dovuta all'ozono: exp(-tau_O3)."""  # Docstring di trasmittanza_ozono
        lam = np.asarray(lambdas, dtype=float)  # Converte lambdas in array NumPy di float
        if not self.abilita_ozono or (self._sigma_interp_1d is None and self._sigma_interp_2d is None):  # Se l'ozono è disabilitato o non caricato
            return np.ones_like(lam, dtype=float)  # Restituisce trasmittanza unitaria

        fattore_aria = self.spessore_massa_aria(theta_rad) / max(self.s_zenith, 1e-9)  # Calcola il rapporto tra percorso all'angolo theta e percorso zenitale
        profondita_ottica_o3 = (  # Calcola la profondità ottica adimensionale tau_O3 dell'ozono
            self.sezione_urto_ozono(lam, temperatura_k=temperatura_k)  # Sezione d'urto sigma_O3(lambda, T) in m^2
            * self.colonna_ozono  # Moltiplica per la colonna efficace di ozono in molecole/m^2
            * fattore_aria  # Moltiplica per il rapporto tra percorso ottico a theta e allo zenit
            * self.percorso_ozono  # Moltiplica per il fattore moltiplicativo del percorso dell'ozono
        )  # Chiude il calcolo della profondità ottica dell'ozono
        return np.exp(-np.clip(profondita_ottica_o3, 0.0, 700.0))  # Restituisce la trasmittanza exp(-tau_O3) limitando l'esponente per stabilità numerica

    # =========================================================================  # Separatore grafico per sezione trasmittanza totale e spettro osservato
    # TRASMITTANZA TOTALE E SPETTRO OSSERVATO  # Titolo della sezione su trasmittanza totale e osservazione spettrale
    # =========================================================================  # Separatore grafico per sezione trasmittanza totale e spettro osservato

    def trasmittanza_totale(  # Combina trasmittanza di Rayleigh e dell'ozono
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda in metri
        theta_rad: float = 0.0,  # Angolo zenitale in radianti
        temperatura_ozono_k: float | None = None,  # Temperatura efficace dell'ozono opzionale in K
    ) -> np.ndarray:  # Restituisce la trasmittanza atmosferica totale
        """Combina gli effetti attivi di scattering di Rayleigh e assorbimento dell'ozono."""  # Docstring di trasmittanza_totale
        return self.trasmittanza_rayleigh(lambdas, theta_rad) * self.trasmittanza_ozono(  # Moltiplica le trasmittanze dei due processi
            lambdas,  # Passa le lunghezze d'onda a trasmittanza_ozono
            theta_rad=theta_rad,  # Passa l'angolo zenitale a trasmittanza_ozono
            temperatura_k=temperatura_ozono_k,  # Passa la temperatura dell'ozono a trasmittanza_ozono
        )  # Chiude il prodotto delle trasmittanze

    def osserva_spettro(  # Applica la trasmittanza atmosferica a uno spettro iniziale di densità fotonica
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda in metri
        densita_fotoni_iniziale: np.ndarray,  # Spettro iniziale di densità fotonica
        theta_rad: float = 0.0,  # Angolo zenitale in radianti
        temperatura_ozono_k: float | None = None,  # Temperatura efficace dell'ozono opzionale in K
    ) -> np.ndarray:  # Restituisce lo spettro osservato dopo l'attraversamento dell'atmosfera
        """Applica la legge N_obs(lambda) = N_0(lambda) * T_atm(lambda, theta)."""  # Docstring di osserva_spettro
        return np.asarray(densita_fotoni_iniziale, dtype=float) * self.trasmittanza_totale(  # Moltiplica lo spettro iniziale per la trasmittanza totale
            lambdas,  # Passa le lunghezze d'onda a trasmittanza_totale
            theta_rad=theta_rad,  # Passa l'angolo zenitale a trasmittanza_totale
            temperatura_ozono_k=temperatura_ozono_k,  # Passa la temperatura dell'ozono a trasmittanza_totale
        )  # Chiude l'espressione di osserva_spettro

    # =========================================================================  # Separatore grafico per sezione metodi di integrazione e derivazione
    # METODI DI INTEGRAZIONE E DERIVAZIONE  # Titolo della sezione sui metodi di integrazione e derivazione dell'atmosfera
    # =========================================================================  # Separatore grafico per sezione metodi di integrazione e derivazione

    def trasmittanza_media_banda(  # Calcola la trasmittanza media in una banda di lunghezze d'onda
        self,  # Riferimento all'istanza corrente
        lambda_min: float,  # Estremo inferiore della banda in metri
        lambda_max: float,  # Estremo superiore della banda in metri
        theta_rad: float = 0.0,  # Angolo zenitale in radianti
        n_punti: int = 2000,  # Numero di punti della griglia di integrazione
    ) -> float:  # Restituisce la trasmittanza media nella banda
        """Integra la trasmittanza atmosferica su [lambda_min, lambda_max] e restituisce il valore medio."""  # Docstring di trasmittanza_media_banda
        griglia = np.linspace(lambda_min, lambda_max, n_punti)  # Crea la griglia equispaziata tra lambda_min e lambda_max
        t_vals = self.trasmittanza_totale(griglia, theta_rad=theta_rad)  # Calcola la trasmittanza totale lungo la griglia
        integrale = integrate.simpson(y=t_vals, x=griglia)  # Integra numericamente la trasmittanza con la regola di Simpson
        return float(integrale / (lambda_max - lambda_min))  # Divide l'integrale per l'ampiezza della banda per ottenere la media

    def profondita_ottica_integrata(  # Integra la profondità ottica spettrale tau(lambda) lungo lambdas
        self,  # Riferimento all'istanza corrente
        lambdas: np.ndarray,  # Array delle lunghezze d'onda in metri
        theta_rad: float = 0.0,  # Angolo zenitale in radianti
    ) -> float:  # Restituisce l'integrale di tau(lambda) rispetto a lambda
        """Integra la profondità ottica spettrale tau(lambda) = -ln(T(lambda)) lungo l'array."""  # Docstring di profondita_ottica_integrata
        t_tot = np.maximum(self.trasmittanza_totale(lambdas, theta_rad=theta_rad), 1e-300)  # Calcola T_tot evitando lo zero esatto nel logaritmo
        tau = -np.log(t_tot)  # Calcola la profondità ottica spettrale tau(lambda) = -ln(T(lambda))
        return float(integrate.simpson(y=tau, x=lambdas))  # Integra numericamente tau(lambda) lungo lambdas con Simpson

    def derivata_trasmittanza_lambda(self, lambdas: np.ndarray, theta_rad: float = 0.0) -> np.ndarray:  # Calcola dT_atm/dlambda
        """Calcola dT_atm/dlambda rispetto alla lunghezza d'onda."""  # Docstring di derivata_trasmittanza_lambda
        t_tot = self.trasmittanza_totale(lambdas, theta_rad=theta_rad)  # Calcola la trasmittanza totale lungo lambdas
        return np.gradient(t_tot, lambdas)  # Calcola la derivata numerica rispetto a lambda

    def derivata_spessore_theta(self, angoli_rad: np.ndarray) -> np.ndarray:  # Calcola dS_theta/dtheta rispetto all'angolo zenitale
        """Calcola dS_theta/dtheta rispetto all'angolo zenitale (in radianti)."""  # Docstring di derivata_spessore_theta
        ang = np.asarray(angoli_rad, dtype=float)  # Converte gli angoli in array NumPy di float
        s_vals = self.spessore_massa_aria(ang)  # Calcola lo spessore di massa d'aria per ciascun angolo
        return np.gradient(s_vals, ang)  # Calcola la derivata numerica rispetto all'angolo in radianti

    def __repr__(self):  # Definisce la rappresentazione testuale ufficiale dell'oggetto Atmosfera
        return (  # Restituisce la stringa riassuntiva della configurazione atmosferica
            f"Atmosfera(rayleigh={self.abilita_rayleigh}, ozono={self.abilita_ozono}, "  # Include stato di Rayleigh e ozono
            f"T_O3={self.temperatura_ozono} K, S_zenith={self.s_zenith} m)"  # Include temperatura ozono e spessore zenitale
        )  # Chiude il valore di ritorno di __repr__