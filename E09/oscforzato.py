import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt


def ofeqn(xv, t, m, gamma, omega_0, F_func):
    """
    Derivate per l'equazione differenziale dell'oscillatore forzato e smorzato.
    xv     : vettore con variabili (x, dx/dt)
    t      : variabile tempo
    F_func : funzione della forza esterna F(t)
    """
    dxdt = xv[1]
    dvdt = -2.0 * gamma * xv[1] - (omega_0 ** 2) * xv[0] + F_func(t) / m
    return (dxdt, dvdt)


# Parametri fisici
m = 0.5      # kg
k = 3.0      # N/m
C = 0.5      # N*s/m

# Parametri derivati
gamma = C / (2.0 * m)
omega_0 = np.sqrt(k / m)

# Condizioni iniziali
x0 = 0.0
v0 = 0.0
ofinit = (x0, v0)

# --- Punto 2: F(t), x(t) e v(t) sullo stesso grafico ---
dt = 0.01
otimes = np.arange(0, 20, dt)
omega_f_scelto = 2.0
F_sin = lambda t: 2.0 * np.sin(omega_f_scelto * t)

# Risoluzione dell'equazione differenziale
sol = integrate.odeint(ofeqn, ofinit, otimes, args=(m, gamma, omega_0, F_sin))
x_sol = sol[:, 0]
v_sol = sol[:, 1]
F_val = F_sin(otimes)


plt.figure(figsize=(10, 5))
plt.plot(otimes, F_val, color="tab:red", label="F(t) [N]")
plt.plot(otimes, x_sol, color="cornflowerblue", label="x(t) [m]")
plt.plot(otimes, v_sol, color="orange", label="v(t) [m/s]")
plt.title(f"Confronto tra F(t), x(t) e v(t) per F(t) = 2 sin({omega_f_scelto} t)")
plt.xlabel("time [s]")
plt.ylabel("Valore delle grandezze")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# --- Punto 3 migliorato: Ampiezza massima in funzione di omega_f ---
omega_f_vals = np.linspace(0.2, 5.0, 300)
ampiezze_max = []

t_fine = 100.0
t_inizio_regime = 60.0
otimes_3 = np.arange(0, t_fine, dt)
maschera_regime = otimes_3 >= t_inizio_regime

for wf in omega_f_vals:
    forza = lambda t, w=wf: 2.0 * np.sin(w * t)
    sol_wf = integrate.odeint(ofeqn, ofinit, otimes_3, args=(m, gamma, omega_0, forza))
    amp_max = np.max(np.abs(sol_wf[maschera_regime, 0]))
    ampiezze_max.append(amp_max)

ampiezze_max = np.array(ampiezze_max)

# Pulsazione teorica del picco di risonanza per x(t) (se omega_0^2 > 2*gamma^2)
omega_res = np.sqrt(max(omega_0**2 - 2.0 * gamma**2, 0.0))

plt.figure(figsize=(8, 5))
plt.plot(omega_f_vals, ampiezze_max, color="tab:purple", linewidth=2, label="Ampiezza massima a regime")
plt.axvline(omega_0, color="gray", linestyle="--", label=f"$\\omega_0 \\approx {omega_0:.2f}$ rad/s")
plt.axvline(omega_res, color="tab:red", linestyle=":", label=f"$\\omega_{{\\mathrm{{res}}}} \\approx {omega_res:.2f}$ rad/s")
plt.title("Ampiezza massima di oscillazione al variare di $\\omega_f$")
plt.xlabel("Pulsazione di forzamento $\\omega_f$ [rad/s]")
plt.ylabel("Ampiezza massima $|x|_{\\max}$ [m]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()