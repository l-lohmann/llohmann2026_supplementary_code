import numpy as np
import math
import matplotlib.pyplot as plt

import numpy as np
from scipy import stats, signal, fft, interpolate
import matplotlib as mpl
import datetime
import warnings
#import seaborn as sns; sns.set_style('whitegrid') # uncomment if you have this seaborn installed (just for style)

warnings.filterwarnings('ignore')
# constants for this notebook

# general

# for contourplots
CMAP='RdBu_r'
LEVELS=30 

#-------------
# Insolation 

# load data
def loadOrbitalData(kyear, filename='orbital_param.csv', interpThis=True):
    # === Load orbital parameters (given each kyr for 0-5Mya) ===
    # Load the matrix contains data from Berger and Loutre (1991),
    m = np.genfromtxt(filename, delimiter=' ', skip_header=True)
    kyear0 = -m[:,0] # kyears before present for data (kyear0>=0);
    ecc0 = m[:,1] # eccentricity

    # add 180 degrees to omega (see lambda definition, Berger 1978 Appendix)
    omega0 = m[:,2] + 180; # longitude of perihelion (precession angle)
    omega0 = unwrap(omega0 * np.pi / 180) * 180 / np.pi # remove discontinuities (360 degree jumps)
    epsilon0 = m[:,3] # obliquity angle

    ecc, omega, epsilon = None, None, None
    # Interpolate to requested dates
    if interpThis:
        ecc = interpolate.interp1d(kyear0, ecc0)(kyear)
        omega = interpolate.interp1d(kyear0, omega0)(kyear) * np.pi / 180
        epsilon = interpolate.interp1d(kyear0, epsilon0)(kyear) * np.pi / 180
    else:
        ecc = ecc0
        omega = omega0 * np.pi / 180
        epsilon = epsilon0 * np.pi / 180
    return {
        'ecc': ecc, 'omega': omega, 'epsilon': epsilon,
    }
def daily_insolation_param(lat, day, ecc, obliquity, long_perh, day_type=1):
    return compute(ecc, obliquity, long_perh, lat, day, day_type)
# calculate daily insolation
def daily_insolation(kyear, lat, day, day_type=1, fast=True):
    '''
    Usage:
    Fsw = daily_insolation(kyear,lat,day)

    Optional inputs/outputs:
    [Fsw, ecc, obliquity, long_perh] = daily_insolation(kyear,lat,day,day_type)

    Description:
    Computes daily average insolation as a function of day and latitude at
    any point during the past 5 million years.

    Inputs:
    kyear:    Thousands of years before present (0 to 5000).
    lat:      Latitude in degrees (-90 to 90).
    day:      Indicator of time of year; calendar day by default.
    day_type: Convention for specifying time of year (+/- 1,2) [optional].
        day_type=1 (default): day input is calendar day (1-365.24), where day 1
        is January first.  The calendar is referenced to the vernal equinox
        which always occurs at day 80.
        day_type=2: day input is solar longitude (0-360 degrees). Solar
        longitude is the angle of the Earth's orbit measured from spring
        equinox (21 March). Note that calendar days and solar longitude are
        not linearly related because, by Kepler's Second Law, Earth's
        angular velocity varies according to its distance from the sun.
    Output:
        Fsw = Daily average solar radiation in W/m^2.
        Can also output orbital parameters.

    This script contains orbital parameter data for the past 50000 years
    from Berger and Loutre (1991).

    Detailed description of calculation:
        Values for eccentricity, obliquity, and longitude of perihelion for the
        past 5 Myr are taken from Berger and Loutre 1991 (data from
        ncdc.noaa.gov). If using calendar days, solar longitude is found using an
        approximate solution to the differential equation representing conservation
        of angular momentum (Kepler's Second Law).  Given the orbital parameters
        and solar longitude, daily average insolation is calculated exactly
        following Berger 1978.

    References:
    Berger A. and Loutre M.F. (1991). Insolation values for the climate of
        the last 10 million years. Quaternary Science Reviews, 10(4), 297-317.
    Berger A. (1978). Long-term variations of daily insolation and
        Quaternary climatic changes. Journal of Atmospheric Science, 35(12),
        2362-2367.

    Authors:
        Ian Eisenman and Peter Huybers, Harvard University, August 2006
        eisenman@fas.harvard.edu
        (This) R file is available online at
        http://deas.harvard.edu/~eisenman/downloads
        Translated into R by Thomas Laepple
        Translated into Python by Benjamin Thomas Schwertfeger
    Suggested citation:
        P. Huybers and I. Eisenman, 2006. Integrated summer insolation
        calculations. NOAA/NCDC Paleoclimatology Program Data
        Contribution #2006-079.
    '''
    
    if lat < 0:
        # Für Südhälfte keine Berechnung (hier z.B. None oder 0 zurückgeben)
        return None

    # === Get orbital parameters ===
    temp = orbital_parameters_fast(kyear) #if fast else  orbital_parameters(kyear)
    ecc, epsilon, omega = temp['ecc'], temp['epsilon'], temp['omega']
    # For output of orbital parameters
    obliquity = epsilon * 180 / np.pi
    long_perh = omega * 180 / np.pi

    return compute(ecc, obliquity, long_perh, lat, day, day_type)

### Insolation, converted and adapted from Huybers Code, based on Berger 1991
def compute(ecc, obliquity, long_perh, lat, day, day_type=1):
    epsilon = (obliquity * np.pi) / 180
    omega = (long_perh * np.pi) / 180
    
    # === Calculate insolation ===
    lat = lat * np.pi / 180 # latitude

    lambda_ = None
    # lambda (or solar longitude) is the angular distance along Earth's orbit measured from spring equinox (21 March)
    if day_type == 1: # calendar days
        # estimate lambda from calendar day using an approximation from Berger 1978 section 3
        delta_lambda_m = (day - 80) * 2 * np.pi / 365.2422
        beta = (1 - ecc**2)**(1/2)
        lambda_m0 = (-2) * ((1/2 * ecc + 1/8 * ecc**3) * (1 + beta) * np.sin(-omega) -1/4 * ecc**2 * (1/2 + beta) * np.sin(-2 * omega) +1/8 * ecc**3 * (1/3 + beta) * (np.sin(-3 * omega)))
        lambda_m = lambda_m0 + delta_lambda_m
        lambda_ = lambda_m + (2 * ecc - 1/4 * ecc**3) * np.sin(lambda_m - omega) + (5/4) * ecc**2 * np.sin(2*(lambda_m - omega)) + (13/12) * ecc**3 * np.sin(3 * (lambda_m - omega))
    elif day_type == 2: #solar longitude (1-360)
        lambda_ = day * 2 * np.pi / 360 # lambda=0 for spring equinox
    else:
        raise ValueError('Error: invalid day_type')

    So = 1365 #*0.7 solar constant (W/m^2)
    delta = np.arcsin(np.sin(epsilon) * np.sin(lambda_)) # declination of the sun
    Ho = np.arccos(-np.tan(lat) * np.tan(delta)) # hour angle at sunrise/sunset

    # no sunrise or no sunset: Berger 1978 eqn (8),(9)
    if np.abs(lat) >= (np.pi/2 - np.abs(delta)):
        Ho = np.pi if lat * delta > 0 else 0

    # Insolation: Berger 1978 eq (10)
    Fsw = So / np.pi * (1 + ecc * np.cos(lambda_ - omega))**2 / (1 - ecc**2)**2 * (Ho * np.sin(lat) * np.sin(delta) + np.cos(lat) * np.cos(delta) * np.sin(Ho))

    return {
        'Fsw': Fsw, 'ecc': ecc, 'obliquity': obliquity, 'long_perh': long_perh, 'lambda': lambda_ / 2 / np.pi * 360
    }   
# calculate annual insolation
def annual_insolation(kyear, lat): 
    return [np.mean(daily_insolation(kyear[i], lat, np.arange(1,366,1)['Fsw']) for i in range(len(kyear)))]
def orbital_parameters_fast(kyear):
    global orbital_data
    if not orbital_data:
        raise ValueError('Orbital data not set!')
    elif len(orbital_data['ecc']) != 50000: 
        raise ValueError('Orbital parameters are not initialized!')
    return {
        'ecc': orbital_data['ecc'][kyear*10],
        'epsilon':orbital_data['epsilon'][kyear*10],
        'omega':orbital_data['omega'][kyear*10]
    }
def unwrap(p):
    '''
        Q = unwrap(P) corrects the radian phase angles in array P by adding multiples of ±2pi when absolute jumps between consecutive array elements are greater than pi radians.
        based on http://ccrma.stanford.edu/~jos/sasp/Matlab_listing_unwrap_m.html
    '''
    N = len(p)
    up = np.empty(N)
    pm1 = p[0]
    up[0] = pm1
    po = 0
    thr = np.pi
    pi2 = 2 * np.pi
    for i in np.arange(1,N,1):
        cp = p[i] + po
        dp = cp - pm1
        pm1 = cp
        if dp >= thr:
            while dp >= thr:
                po = po - pi2
                dp = dp - pi2
        if dp <= -thr:
            while dp <= thr:
                po = po + pi2
                dp = dp + pi2
            
        cp = p[i] + po
        pm1 = cp
        up[i] = cp
    
    return up
def tlag(data, ilag):
    temp = np.tile(data, 3)
    return temp[365:729 - ilag]
### Cover functions to return the daily insolation, either using a classical calendar (aligned with March21) or using an alignment with Dec21 summer solstice
def ins_march21(kyear,LAT):
    return daily_insolation(kyear, LAT, np.arange(1,366,1))['Fsw']

def ins_dec21(kyear,LAT):
    r = daily_insolation(kyear, LAT, np.arange(1,366,1)) 
    shift = 355 - np.min([np.abs(i) for i in r['lambda'] - 270])
    return tlag(r['Fsw'], shift)

def ins_dec21_param(ecc,obliquity,long_perh,LAT):
    r = daily_insolation_param(LAT, np.arange(1,366,1), ecc, obliquity, long_perh)  
    shift = 355 - np.min([np.abs(i) for i in r['lambda'] - 270])
    return tlag(r['Fsw'], shift)

#load data
orbital_data = loadOrbitalData(kyear = np.arange(0,5000,0.1), filename = 'orbital_param.csv')

# ----------------------------


# Modellparameter und Einstellungen

D = 0.8  # Diffusivität für den Wärmetransport (W m^-2 K^-1)
#S1_initial = 338  # Sonneneinstrahlung saisonale Abhängigkeit (W m^-2)
k_co2 = 5.35
k_ch4 = 0.036
k_n2o = 0.12
co2_0 = 280
ch4_0 = 750
n2o_0 = 270
co2 = 280*2
ch4 = 750
n2o = 270

A = 200  # OLR bei T = 0 (W m^-2)

# Eigene Veränderung von A2
A2 = A - k_co2 * math.log(co2 / co2_0) - k_ch4 * math.log(ch4 / ch4_0) - k_n2o * math.log(n2o / n2o_0)

B = 2.00  # OLR Temperaturabhängigkeit (W m^-2 K^-1)
cw = 9.8  # Wärmekapazität der Ozeanmischschicht (W yr m^-2 K^-1) 9.8
#S0_initial = 420#*0.7  # Sonneneinstrahlung am Äquator (W m^-2)
#S2_initial = 240#*0.7  # Sonneneinstrahlung räumliche Abhängigkeit (W m^-2)
a0 = 0.835  # Eisfreie co Albedo am Äquator #0.847
a2 = 0.1  # Eisfreie Albedo räumliche Abhängigkeit
ai = 0.4  # co Albedo bei Meereis
Fb = 4  # Wärmestrom aus dem Ozean darunter (W m^-2)
k = 2  # Thermische Leitfähigkeit von Meereis (W m^-2 K^-1)
Lf = 9.5  # Latente Schmelzwärme von Meereis (W yr m^-3)
cg = 0.01 * cw  # Wärmekapazität der Ghost-Layer (W yr m^-2 K^-1) 0.01 * cw
tau = 1e-5  # Kopplungszeit der Ghost-Layer (Jahre)

# Zeit- und Raumdiskretisierung
n = 90  # Anzahl der Breitengrade (Äquator bis Pol)
nt = 1460  # Anzahl der Zeitschritte pro Jahr (4 pro Tag für höhere Stabilität)
dur = 500  # Dauer der Simulation in Jahren 
dt = 1 / nt  # Zeitschrittgröße

# Korrigiertes Gitter: x=0 (Äquator), x=1 (Pol)
lat = np.linspace(0, 90, n)  # 0° (Äquator) bis 90° (Pol)
x = lat / 90                 # x=0 (Äquator), x=1 (Pol)

# Räumliches Gitter
dx = 1.0 / n  # Grid-Box-Breite
xb = np.linspace(dx, 1 - dx, n - 1)  # Zwischenpunkte für Diffusion

# Diffusionsoperator (WE15, Appendix A)
lam = D / dx**2 * (1 - xb**2)
L1 = np.append(0, -lam)
L2 = np.append(-lam, 0)
L3 = -L1 - L2
diffop = -np.diag(L3) - np.diag(L2[:n - 1], 1) - np.diag(L1[1:n], -1)

# Definitions for implicit scheme on Tg
cg_tau = cg / tau
dt_tau = dt / tau
dc = dt_tau * cg_tau
kappa = (1 + dt_tau) * np.identity(n) - dt * diffop / cg


# Insolationsfeld berechnen
kyear = 0 # Paläoklimatische Zeitskala, hier 0 für die Gegenwart
# Tage im Jahr von 1 bis 365, verteilt auf nt Zeitschritte
days = np.linspace(1, 365, nt)
S = np.zeros((nt, n))
for j, la in enumerate(lat):
    for i, day in enumerate(days):
        # Verwende tatsächliche Tage von 1-365
        day_int = int(day) if day <= 365 else 365
        S[i, j] = daily_insolation(kyear, la, day_int)['Fsw']
S = np.vstack((S, S[0:1, :]))   # zyklisch

# Diese Ausgaben sind nur zur Überprüfung - können später entfernt werden
print("Zeitschritte pro Jahr (nt):", nt)
print("Anzahl der Zeitschritte im Insolationsfeld:", len(days), "(jeder Zeitschritt entspricht einem Teil eines Tages)")
print("Tatsächlicher Zeitraum im Insolationsfeld: 1 bis 365 Tage (ein volles Jahr)")

print("Mittlere jährliche Einstrahlung (Äquator):", np.mean(S[:,0]))
print("Mittlere jährliche Einstrahlung (Pol):", np.mean(S[:,-1]))

# Further definitions
M = B + cg_tau
aw = a0 - a2 * x**2  # Eisfreie Albedo
kLf = k * Lf  


# Initialbedingungen ------------------------------------------------------
# Realistische Temperaturverteilung vom Äquator zum Pol
T_equator = 27.5  # Temperatur am Äquator in °C 
T_pole = -20   # Temperatur am Pol in °C 
# Realistischere Temperaturverteilung mit langsamerer Abnahme in mittleren Breiten
T = T_equator - (T_equator - T_pole) * (x**2.0)  # 2 für moderateren Abfall
Tg = T.copy()
E = cw * T.copy()


# Set up output arrays, saving 365 timesteps/year
save_steps = 365   # Anzahl der zu speichernden Zeitschritte pro Jahr
E100 = np.zeros([n, dur * save_steps])
T100 = np.zeros([n, dur * save_steps])
m = -1


# Berechne das Speicherintervall
save_interval = nt // save_steps  # Integer-Division (1460/365 = 4)
print(f"Speicherintervall: Jeder {save_interval}. Zeitschritt wird gespeichert")

# Zähler für die Ausgabe
p = -1


# Integration (siehe WE15_NumericIntegration.pdf)----------------------------
spin_up_years = 300  # Anzahl der Spin-Up-Jahre ohne Treibhausgase
solar_shutdown_year = 10000
solar_restart_year = 10000  # Jahr, in dem die Sonne wieder eingeschaltet wird

for years in range(dur):
    # Setze S auf 0, wenn das aktuelle Jahr dem Solar Shutdown-Jahr entspricht
    if years == solar_shutdown_year:
        S[:, :] = 0  # Solare Einstrahlung wird ausgeschaltet
    # Schalte S wieder ein, wenn das aktuelle Jahr dem Solar Restart-Jahr entspricht
    elif years == solar_restart_year:
        # Berechne die ursprüngliche solare Einstrahlung neu
        for j, la in enumerate(lat):
            for i, day in enumerate(days):
                day_int = int(day) if day <= 365 else 365
                S[i, j] = daily_insolation(kyear, la, day_int)['Fsw']

    # Loop innerhalb eines Jahres
    for i in range(nt):
        m += 1
        if m % save_interval == 0:  # Speichere nur jeden save_interval-ten Zeitschritt
            p += 1
            if p < dur * save_steps:  # Sicherheitscheck
                E100[:, p] = E
                T100[:, p] = T

        # Forcing
        alpha = a0 - a2 * x**2
        alpha = alpha * (E > 0) + ai * (E < 0)  # WE15, eq.4

        # Korrektur der linearisierten Strahlung durch Stefan-Boltzmann-Gesetz
        sigma = 5.67e-8  # Stefan-Boltzmann-Konstante in W/(m²·K⁴)
        

        def effective_emissivity(T, T_ref=14.0):
    
         # Feste Grenzwerte außerhalb des Bereichs
         tau_cold = 0.64   # T <= 4 °C
         tau_hot = 0.58    # T >= 24 °C

         # Mittelpunktwert
         tau_0 = 0.612     # bei T = T_ref

         # Temperaturgrenzen
         T_min = T_ref - 10
         T_max = T_ref + 10

         # Elementweise Berechnung der Emissivität
         tau = np.where(
            T <= T_min, tau_cold,
            np.where(
                T >= T_max, tau_hot,
                tau_0 * (1 - 0.004 * (T - T_ref))
             )
         )
         return tau


        # Konvertiere T von °C zu K für Stefan-Boltzmann
        T_kelvin = T + 273.15
        
        tau = effective_emissivity(T)

        # Original Qsolar-Term
        Qsolar = alpha * S[i, :]

        # Anpassung von A2 und Stefan-Boltzmann-Abstrahlung
        if years < spin_up_years:
            # Während des Spin-Ups: Kein Einfluss der Treibhausgase
            A2 = A
            SB_radiation = effective_emissivity(T) * sigma * (T_kelvin**4)  # Ohne GHG-Effekt
        else:
            # Nach dem Spin-Up: Volle GHG-Wirkung
            A2 = A - k_co2 * math.log(co2 / co2_0) - k_ch4 * math.log(ch4 / ch4_0) - k_n2o * math.log(n2o / n2o_0)
            SB_radiation = effective_emissivity(T) * sigma * (T_kelvin**4) - k_co2 * math.log(co2 / co2_0) - k_ch4 * math.log(ch4 / ch4_0) - k_n2o * math.log(n2o / n2o_0)

        # Korrigierter Qsolar-Term: Qsolar - exakte Abstrahlung + linearisierte Abstrahlung
        Qsolar_strich = Qsolar - SB_radiation + (A2 + B * T)

        # In der Hauptschleife:
        C = Qsolar_strich + cg_tau * Tg - A2  # Verwende das angepasste A2
        
        # Oberflächentemperatur
        T0 = C / (M - kLf / E)  # WE15, eq.A3
        T = E / cw * (E >= 0) + T0 * (E < 0) * (T0 < 0)  # WE15, eq.9
        
       
        
        # Forward Euler auf E
        E = E + dt * (C - M * T + Fb)  # WE15, eq.A2
        # Implicit Euler auf Tg
        try:
            Tg = np.linalg.solve(
                kappa - np.diag(dc / (M - kLf / E) * (T0 < 0) * (E < 0)),
                Tg + (dt_tau * (E / cw * (E >= 0) + 
                                (ai * S[i + 1, :] - A2) / (M - kLf / E) * 
                                (T0 < 0) * (E < 0)))
            )  # WE15, eq.A1
        except np.linalg.LinAlgError as e:
            print(f"Linear algebra error at year {years}, timestep {i}: {e}")
            break

# -------------------------------------------------------------------------
# Ausgabe nur des konvergierten, finalen Jahres
tfin = np.linspace(0, 1, save_steps, endpoint=False)  # Korrekte Zeitachse: 0 bis 1 in 365 Schritten
Efin = E100[:, -save_steps:]  # letzte save_steps Zeitpunkte (entspricht genau einem Jahr)
Tfin = T100[:, -save_steps:]  # letzte save_steps Zeitpunkte (entspricht genau einem Jahr)

# ------------------------------------------------------------------------
# WE15, Figure 2: Default Steady State Climatology ------------------------
# ------------------------------------------------------------------------
mean_T = np.mean(Tfin, axis=0)  # Mitteltemperatur für jeden Tag im letzten Jahr
winter = np.argmin(mean_T)      # Index des kältesten Tages
summer = np.argmax(mean_T)      # Index des wärmsten Tages

# Compute seasonal ice edge nach konzentrationsbasierter Definition:
# Die Eisgrenze ist der äquatornächste Breitengrad, bei dem die Meereiskonzentration C(φ) ≥ 15%
xi = np.zeros(save_steps)

# Kritische Eisdicke (m) für 100% Konzentration
h_crit = 1.0  # 1 Meter Eis entspricht 100% Konzentration

for j in range(len(tfin)):
    E_current = Efin[:, j]

    # Berechne Eisdicke nur dort, wo Energie negativ (Gefrieren)
    h = np.clip(-E_current / Lf, 0.0, None)  # Eisdicke in m
    
    # Berechne Eiskonzentration (linear skaliert von 0% bei h=0 bis 100% bei h=h_crit)
    ice_concentration = np.clip(h / h_crit, 0.0, 1.0)

    # Optional: Ausschluss von Eis bei positiven Temperaturen
    ice_concentration[Tfin[:, j] > 0] = 0.0

    # Finde äquatornächsten Breitengrad mit Konzentration ≥ 15%
    ice_indices = np.where(ice_concentration >= 0.15)[0]
    
    if len(ice_indices) > 0:
        xi[j] = x[ice_indices[0]]  # Äquatornächster Punkt mit ≥15% Eiskonzentration
    else:
        xi[j] = x[-1]  # Pol, falls kein Punkt die 15%-Marke erreicht
# Berechne Eisdicke
hfin = -Efin / Lf * (Efin < 0)

# ----------------------------
# Plot-Funktionen
# ----------------------------

def plot_climate_results(Tfin, Efin, hfin, x, tfin, xi, winter, summer, Lf):
    """
    Erzeugt folgende Plots:
      1) Temperatur [°C]
      2) Eisdicke [m]
      3) Temperaturprofile (Sommer, Winter)
      4) Eisdickenprofile (Sommer, Winter)
      5) Saisonaler Eisdicken-Zyklus am Pol
      6) Saisonaler Zyklus der Eisgrenze

    Dabei werden:
      - 'x' erst hier in Breitengrade umgerechnet: lat = arcsin(x) in [0..pi/2], dann in Grad
      - 'tfin' erst hier in Monate [1..12] umgerechnet
      - 'xi' ebenfalls in Grad umgerechnet
    """

    # 1) Zeit in Monate umrechnen: t in [0..1] -> [1..12]
    Tmon = 1 + 11 * tfin  # Länge nTime, von Monat 1 bis Monat 12
    
    # 2) Breitengrade: x in [0..1] -> lat in Grad [0..90]
    latDeg = lat

    # 3) Eisgrenze xi ebenfalls in Grad
    #xi_clipped = np.clip(xi, 0, 1)
    xideg = xi * 90  # da x=lat/90 # Länge nTime

    # 4) 2D-Contourplots (Temperatur und Eisdicke)
    Tmon2D, latDeg2D = np.meshgrid(Tmon, latDeg, indexing='ij')  # (nTime, n)

    plt.figure(figsize=(18, 10))

    # --- (1) Temperatur (2D) ---
    plt.subplot(2, 3, 1)
    clevsT = np.arange(-30,36, 5) # -30, 36, 5
    cf1 = plt.contourf(
        Tmon2D,        # x-Achse: Monate
        latDeg2D,      # y-Achse: Breitengrad
        Tfin.T,        # Daten transponiert
        levels=clevsT,
        cmap='coolwarm',  # Farbe unverändert lassen
        extend='both'
    )
    cbar = plt.colorbar(cf1)
    cbar.set_label("°C")
    # Eisgrenze als geglättete Linie
    # Verwende Spline-Interpolation für eine glatte Kurve
    from scipy.signal import savgol_filter
    # Glätte die Eisgrenze mit Savitzky-Golay-Filter
    xideg_smooth = savgol_filter(xideg, window_length=21, polyorder=3)
    plt.plot(Tmon, xideg_smooth, 'k', linewidth=1, label='Ice edge (smoothed)')
    # T=0°C-Kontur (geglättet)
    T0_contour = plt.contour(Tmon2D, latDeg2D, Tfin.T, levels=[0], colors='r', linestyles='-', linewidths=1)
    # Hole die Konturlinien und glätte sie
    for path_collection in T0_contour.collections:
        for path in path_collection.get_paths():
            vertices = path.vertices
            # Wende Savitzky-Golay Filter auf die Konturlinie an
            if len(vertices) > 21:  # Nur anwenden, wenn genügend Punkte vorhanden sind
                vertices[:, 1] = savgol_filter(vertices[:, 1], window_length=21, polyorder=3)
            path_collection.set_paths([path])
    plt.xlabel('Month', labelpad=15)
    plt.ylabel('Latitude (°)', labelpad=5)
    plt.title('Temperature (°C)')
    plt.legend()
    plt.xticks(np.arange(2, 13, 2))  # Monate: 2, 4, 6, 8, 10, 12

    # --- (2) Eisdicke (2D) ---
    plt.subplot(2, 3, 2)
    clevsh = np.arange(0, 5.5, 0.5 )  # Levels von 10 bis 15 m mit 11 Schritten
    cf2 = plt.contourf(
        Tmon2D, 
        latDeg2D, 
        hfin.T, 
        levels=clevsh,  # Neue Levels
        cmap='Blues',  
        extend='both'
    )
    cbar = plt.colorbar(cf2)
    cbar.set_label("m")
    # Winter-/Sommer-Markierung als vertikale Linien (Monat):
    plt.plot([Tmon[winter], Tmon[winter]], [latDeg[0], latDeg[-1]], 'k', label='Winter')
    plt.plot([Tmon[summer], Tmon[summer]], [latDeg[0], latDeg[-1]], 'k--', label='Summer')
    plt.xlabel('Month', labelpad=10)
    plt.ylabel('Latitude (°)', labelpad=5)
    plt.title('Ice thickness (m)')
    plt.legend()
    plt.xticks(np.arange(2, 13, 2))  # Monate: 2, 4, 6, 8, 10, 12

    # --- (3) Temperaturprofile (Sommer, Winter) ---
    plt.subplot(2, 3, 3)
    plt.plot(latDeg, Tfin[:, summer], 'k--', label='Summer')
    plt.plot(latDeg, Tfin[:, winter], 'k', label='Winter')
    # 0°C-Linie
    plt.axhline(0, color='gray', linestyle=':', linewidth=1)
    plt.xlabel('Latitude (°)', labelpad=15)
    plt.ylabel('Temperature (°C)', labelpad=5)
    plt.title('Temperature profiles')
    plt.legend(loc='best')
    

    # --- (4) Eisdickenprofile (Sommer, Winter) ---
    plt.subplot(2, 3, 4)
    plt.plot(latDeg, hfin[:, summer], 'k--', label='Summer')
    plt.plot(latDeg, hfin[:, winter], 'k', label='Winter')
    # 0 m-Linie
    plt.axhline(0, color='gray', linestyle=':', linewidth=1)
    plt.xlabel('Latitude (°)', labelpad=15)
    plt.ylabel('Ice thickness (m)', labelpad=10)
    plt.title('Ice thickness profiles')
    plt.legend(loc='best')
    

    # --- (5) Saisonaler Eisdicken-Zyklus am Pol ---
    plt.subplot(2, 3, 5)
    plt.plot(Tmon, hfin[-1, :], 'k')
    plt.xlabel('Month', labelpad=15)
    plt.ylabel('Ice thickness at pole (m)', labelpad=-1)
    plt.title('Seasonal ice thickness cycle at pole')
    plt.xticks(np.arange(2, 13, 2))  # Monate: 2, 4, 6, 8, 10, 12
    

    # --- (6) Saisonaler Zyklus der Eisgrenze ---
    plt.subplot(2, 3, 6)
    # Verwende die bereits berechnete geglättete Eisgrenze
    plt.plot(Tmon, xideg_smooth, 'k-', linewidth=1.5)
    plt.ylim([0, 90])
    plt.xlabel('Month', labelpad=15)
    plt.ylabel('Ice edge (°)', labelpad=5)
    plt.title('Seasonal cycle of ice edge (smoothed)')
    plt.xticks(np.arange(2, 13, 2))  # Monate: 2, 4, 6, 8, 10, 12
    plt.yticks(np.arange(10, 91, 10))  # Breiten: 10, 20, ..., 90

    plt.tight_layout()
    plt.show()
    
    print('Tmon:', Tmon.shape)
    print('hfin[-1, :]:', hfin[-1, :].shape)
    print('xideg:', xideg.shape)

def plot_global_mean_temperature1(Tfull, dur):
    """
    Erstellt einen Plot für den zeitlichen Verlauf der globalen Mitteltemperatur über die gesamte Laufzeit.
    
    Parameters:
        Tfull (numpy.ndarray): Temperaturdaten für alle Zeitschritte (n, dur*save_steps).
        dur (int): Anzahl der Jahre der Simulation.
    """
    # Berechnung der globalen Mitteltemperatur für jede gespeicherte Zeiteinheit
    mean_T = np.mean(Tfull, axis=0)  # Mittelwert über alle Breitengrade

    # Zeitachse in Jahren berechnen
    time_years = np.linspace(0, dur, Tfull.shape[1])

    # Erstellen des Plots
    plt.figure(figsize=(10, 5))
    plt.plot(time_years, mean_T, 'b-', label='Global mean temperature')
    plt.xlabel('Years')
    plt.ylabel('Mean temperature (°C)')
    plt.title('Temporal evolution of global mean temperature')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_global_annual_mean_temperature2(Tfull, dur, save_steps=365):
    """
    Berechnet und plottet die jährliche mittlere Temperatur für jedes Jahr der Simulation.
    
    Parameters:
        Tfull (numpy.ndarray): Temperaturdaten für alle Zeitschritte (n, dur*save_steps).
        dur (int): Anzahl der Jahre der Simulation.
        save_steps (int): Anzahl der gespeicherten Zeitschritte pro Jahr.
    """
    n_years = dur
    n = Tfull.shape[0]
    # Prüfe, ob die Form stimmt
    if Tfull.shape[1] != n_years * save_steps:
        print(f"Warnung: Tfull hat nicht die erwartete Form! Erwartet: {n_years * save_steps}, Tatsächlich: {Tfull.shape[1]}")
        # Korrigiere n_years, falls die Form nicht passt
        n_years = Tfull.shape[1] // save_steps
        print(f"Korrigiere auf {n_years} Jahre.")
    
    # Reshape: (n, dur*save_steps) -> (n, dur, save_steps)
    Tfull_reshaped = Tfull[:, :n_years*save_steps].reshape(n, n_years, save_steps)
    # Mittelwert über Breiten und über das Jahr
    annual_mean_T = np.mean(Tfull_reshaped, axis=(0,2))
    years = np.arange(1, n_years+1)
    plt.figure(figsize=(10,5))
    plt.plot(years, annual_mean_T, 'r-', label='Global annual mean temperature')
    plt.xlabel('Year')
    plt.ylabel('Annual mean temperature (°C)')
    plt.title('Global annual mean temperature (yearly mean)')
    plt.legend()
    plt.grid(True)
    plt.show()
# ----------------------------
# Plot-Funktionen aufrufen
# ----------------------------

# Berechne Eisdicke (falls nicht bereits geschehen)
hfin = -Efin / Lf * (Efin < 0)

# Rufe die Plot-Funktion auf und übergebe die notwendigen Parameter
plot_climate_results(Tfin, Efin, hfin, x, tfin, xi, winter, summer, Lf)

# ----------------------------
# Zusätzlicher Plot: Zeitlicher Verlauf der globalen Mitteltemperatur
# ----------------------------
# Comparison Plot
# Rufe die separate Plot-Funktion für die globale Mitteltemperatur auf
T_annual_mean = np.mean(T100.reshape(n, dur, save_steps), axis=(0, 2))  # Jährliche Mitteltemperatur des 1D-Modells

# Konstanten für das 0D-Modell
k_co2 = 5.35
k_ch4 = 0.036
k_n2o = 0.12
co2_0 = 280
ch4_0 = 750
n2o_0 = 280
tabs = 273.2
S = 1365. 
tau_0 = 0.612  
Cp = 1000e4
rho = 1.2
delta_t = 60. * 60. * 24. * 365.25 / 200
sigma = 5.67e-8
alpha = 0.3


# Starttemperatur basierend auf Strahlungsgleichgewicht
T_0 = math.sqrt(math.sqrt((1 - alpha) * (S / 4) / (tau_0 * sigma))) - tabs

def calculate_albedo(T, T_center=3.8, delta=6.0,  alpha_min=0.295, alpha_max=0.70):
    """
    Albedo als Funktion der Temperatur für Schneeball-Erde-Szenarien.
    """
    from math import tanh
    transition = tanh((T_center - T) / delta)
    alpha = alpha_min + 0.5 * (alpha_max - alpha_min) * (1 + transition)
    return alpha

def effective_emissivity(T, T_ref=14.0):
    # Feste Grenzwerte außerhalb des Bereichs
    tau_cold = 0.64   # T <= 4 °C
    tau_hot = 0.58    # T >= 24 °C

    # Mittelpunktwert
    tau_0 = 0.612     # bei T = T_ref

    # Temperaturgrenzen 
    T_min = T_ref - 10
    T_max = T_ref + 10

    # Kappung
    if T <= T_min:
        return tau_cold
    elif T >= T_max:
        return tau_hot
    else:
        # Lineare Approximation 
        return tau_0 * (1 - 0.004 * (T - T_ref))
    



def calculate_energy_out(T, co2, ch4, n2o):
    tau = effective_emissivity(T)
    # Langwellige Strahlung mit Treibhausgas-Forcing
    return tau * sigma * (T + tabs)**4 - k_co2 * math.log(co2 / co2_0) \
           - k_ch4 * math.log(ch4 / ch4_0) - k_n2o * math.log(n2o / n2o_0)

def calculate_energy_in(alpha, n):
    # Abschalten der Sonne für ein Jahr nach dem Spin-Up
    blackout_start = spin_up_steps + 10000   
    blackout_end = blackout_start + 10000   
    S_dynamic = 0.0 if blackout_start <= n < blackout_end else S
    return (1 - alpha) * S_dynamic / 4

def runge_kutta_step(T_n, co2, ch4, n2o, n, spin_up=False):
    """
    Führt einen Runge-Kutta-Schritt durch.
    """
    alpha = calculate_albedo(T_n)
    energy_in = calculate_energy_in(alpha, n)
    
    if spin_up:
        energy_out = effective_emissivity(T_n) * sigma * (T_n + tabs)**4
    else:
        energy_out = calculate_energy_out(T_n, co2, ch4, n2o)
    
    k1 = (energy_in - energy_out) * (delta_t / (Cp * rho))
    
    k2_temp = T_n + 0.5 * k1
    alpha2 = calculate_albedo(k2_temp)
    energy_in2 = calculate_energy_in(alpha2, n)
    energy_out2 = effective_emissivity(k2_temp) * sigma * (k2_temp + tabs)**4 if spin_up else calculate_energy_out(k2_temp, co2, ch4, n2o)
    k2 = (energy_in2 - energy_out2) * (delta_t / (Cp * rho))
    
    k3_temp = T_n + 0.5 * k2
    alpha3 = calculate_albedo(k3_temp)
    energy_in3 = calculate_energy_in(alpha3, n)
    energy_out3 = effective_emissivity(k3_temp) * sigma * (k3_temp + tabs)**4 if spin_up else calculate_energy_out(k3_temp, co2, ch4, n2o)
    k3 = (energy_in3 - energy_out3) * (delta_t / (Cp * rho))
    
    k4_temp = T_n + k3
    alpha4 = calculate_albedo(k4_temp)
    energy_in4 = calculate_energy_in(alpha4, n)
    energy_out4 = effective_emissivity(k4_temp) * sigma * (k4_temp + tabs)**4 if spin_up else calculate_energy_out(k4_temp, co2, ch4, n2o)
    k4 = (energy_in4 - energy_out4) * (delta_t / (Cp * rho))
    
    temp_change = (k1 + 2*k2 + 2*k3 + k4) / 6
    return T_n + temp_change

# CO2-Szenarien
co2_scenarios = [1.5, 2.0, 2.5, 5.0]

# Arrays initialisieren
num_steps = 500
spin_up_steps = 300
temperatures = np.zeros((len(co2_scenarios), num_steps + spin_up_steps))
temperatures[:, 0] = T_0

# Numerische Integration mit Runge-Kutta
for n in range(0, num_steps + spin_up_steps - 1):
    for i, co2_factor in enumerate(co2_scenarios):
        co2 = co2_0 * co2_factor
        ch4 = ch4_0 * 1.0
        n2o = n2o_0 * 1.0
        
        temperatures[i, n+1] = runge_kutta_step(temperatures[i, n], co2, ch4, n2o, n, spin_up=(n < spin_up_steps))

# Optional: Vergleich mit 1D-Modell
# (T_annual_mean sollte vorher definiert sein)
length_0d = temperatures.shape[1]
if 'T_annual_mean' in globals():
    if len(T_annual_mean) > length_0d:
        T_annual_mean = T_annual_mean[:length_0d]
    elif len(T_annual_mean) < length_0d:
        T_annual_mean = np.concatenate([T_annual_mean, [T_annual_mean[-1]] * (length_0d - len(T_annual_mean))])

# Gemeinsamer Plot
plt.figure(figsize=(10, 6))

# 0D-Modell-Szenarien plotten 
for i, co2_factor in enumerate(co2_scenarios):
    plt.plot(range(spin_up_steps, num_steps + spin_up_steps), temperatures[i, spin_up_steps:], label=f"0D Modell CO2 x{co2_factor}")

# 1D-Modell plotten 
if 'T_annual_mean' in globals():
    plt.plot(range(spin_up_steps, spin_up_steps + len(T_annual_mean[spin_up_steps:])), T_annual_mean[spin_up_steps:], 'r:', linewidth=2, label="1D Modell Annual Mean Temperatur")

# Plot-Details
plt.xlabel("Years")
plt.ylabel("Temperature (°C)")
plt.title('Comparison: 0D vs. 1D Model Temperatures')
plt.legend()
plt.grid(True)
plt.show()

def plot_annual_energy_balance(Efin, x, Lf):
    """
    Plottet die jährliche mittlere Energiebilanz über alle Breitengrade.
    Positive Werte deuten auf Netto-Energiezufuhr hin, negative auf Energieverlust.

    Parameters:
        Efin (np.ndarray): Energiestatus [n, 100] über ein Jahr.
        x (np.ndarray): Position von Äquator (x=0) bis Pol (x=1)
        Lf (float): Latente Schmelzwärme (zum Umrechnen von negativer Energie in Eis)
    """
    # 1. Mittelwert über das Jahr berechnen
    E_mean = np.mean(Efin, axis=1)  # Mittel über 100 Zeitschritte (ein Jahr)

    # 2. Umwandlung von x -> Breitengrad
    latDeg = x * 90

    # 3. Plot
    plt.figure(figsize=(10, 5))
    plt.plot(latDeg, E_mean, 'b-', label='Mean annual energy')
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.xlabel('Latitude (°)')
    plt.ylabel('Mean annual energy (W·yr/m²)')
    plt.title('Latitude-Dependent Annual Mean Energy Balance')
    plt.grid(True)
    plt.legend()
    plt.show()
    
import numpy as np
import matplotlib.pyplot as plt



# Funktion zum plotten der Energie bilanz 
plot_annual_energy_balance(Efin, x, Lf)

#----------
def plot_insolation_model(S, lat, days):
    """
    Korrigierte Version mit Dimensionsanpassung
    """
    # 1. Dimensionen sicherstellen
    n = len(lat) - 1  # 100 Breiten (mit zyklischem Punkt)
    nt = len(days)    # 1000 Tage
    
    # 2. Datenvorbereitung OHNE Dimensionen zu schneiden
    plot_data = S[:nt,:].T  # (n, nt) = (100,1000)
    latitude = lat[:n]      # (100,) - behält Originalbreiten bei
    
    # 3. Meshgrid erstellen
    DAY, LAT = np.meshgrid(days, latitude)  # Beide (100,1000)
    
    # 4. Plot mit validierten Dimensionen
    plt.figure(figsize=(15,8))
    cf = plt.contourf(DAY, LAT, plot_data, 
                     levels=np.linspace(0,550,23),
                     cmap='RdYlBu_r')
    
    plt.colorbar(cf, label='Insolation (W/m²)')
    plt.title('Korrigierte Insolationsverteilung')
    plt.xlabel('Tag des Jahres')
    plt.ylabel('Breitengrad (°N)')
    plt.xticks(np.linspace(15,350,12), 
               ['Jan','Feb','Mär','Apr','Mai','Jun',
                'Jul','Aug','Sep','Okt','Nov','Dez'])
    plt.show()

    # Dimensionskontrolle
    print("Validierte Dimensionen:")
    print("DAY:", DAY.shape, "LAT:", LAT.shape, "plot_data:", plot_data.shape)
#---------
#plots orbital

def getInsolationOfYear(YEAR):
    insolData = []
    for lat in range(90, 0, -1):  # 90°N bis 1°N
        insolData.append(np.array([daily_insolation(YEAR, lat, day)['Fsw'] 
                        for day in range(1, 366)]))  # Tage 1-365
    return np.array(insolData)

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
YEAR = 0  # 0 = heutige Bedingungen

# Daten berechnen
insolData_year0 = getInsolationOfYear(YEAR)
TIME = np.arange(1, 366)  # Tage 1-365
LATS = np.arange(90, 0, -1)  # Breitengrade 90°N bis 1°N

# Plot erstellen
fig, ax = plt.subplots(figsize=(15, 8))
mappable = ax.contourf(
    TIME, 
    LATS, 
    insolData_year0, 
    cmap='RdYlBu_r', 
    levels=np.linspace(0, 550, 55)  # 55 Stufen von 0-550 W/m²
)

# Titel und Beschriftungen
ax.set_title(f'Insolation (W/m²) – {YEAR if YEAR == 0 else -YEAR}ky ago', fontsize=16)
ax.set_xlabel('Day of Year', fontsize=12)
ax.set_ylabel('Latitude (°N)', fontsize=12)

# Monatsmarkierungen
ax.set_xticks(np.linspace(15, 350, 12))  # Mitte jedes Monats
ax.set_xticklabels(MONTHS, rotation=45)

# Farbbalken
cbar = fig.colorbar(mappable, pad=0.01)
cbar.set_label('Solar Insolation (W/m²)', fontsize=12)

plt.tight_layout()
plt.show()



#-----------------------

def analyze_radiation_models():
    """
    Diese Funktion analysiert und visualisiert den Unterschied zwischen zwei Strahlungsmodellen:
    
    1. Linearisierte Strahlung (A+BT): Ein vereinfachtes Modell, das die ausgehende langwellige 
       Strahlung als lineare Funktion der Temperatur annimmt.
    
    2. Stefan-Boltzmann-Strahlung (ε·σ·T⁴): Das physikalisch genauere Modell, basierend auf dem 
       Stefan-Boltzmann-Gesetz, das besagt, dass die von einem Körper abgestrahlte Energie 
       proportional zur vierten Potenz seiner absoluten Temperatur ist.
    
    Die Analyse zeigt:
    - Wie stark die beiden Modelle voneinander abweichen
    - Welcher Korrekturfaktor optimal wäre, um die Stefan-Boltzmann-Strahlung an die lineare 
      Strahlung anzupassen
    - Warum der Faktor 0.93 eine gute empirische Korrektur für dieses spezifische Modell ist
    
    Der Plot besteht aus zwei Teilen:
    1. Oberer Teil: Vergleich der Strahlungswerte für verschiedene Temperaturen
    2. Unterer Teil: Verhältnis zwischen linearer und Stefan-Boltzmann-Strahlung
    """
    # Temperaturbereich in °C und K
    T_celsius = np.linspace(-50, 40, 1000)
    T_kelvin = T_celsius + 273.15
    
    # Parameter aus dem Modell
    epsilon = 0.612  # Emissivität
    sigma = 5.67e-8  # Stefan-Boltzmann-Konstante
    A = 195.0        # OLR bei T = 0°C
    B = 2.0          # OLR Temperaturabhängigkeit
    
    # Berechne Strahlung mit beiden Modellen
    linear_radiation = A + B * T_celsius
    sb_radiation = epsilon * sigma * T_kelvin**4
    
    # Berechne Verhältnis zwischen den Modellen
    ratio = linear_radiation / sb_radiation
    
    # Finde den optimalen Korrekturfaktor im relevanten Temperaturbereich
    # (beschränkt auf -30°C bis +30°C, was den meisten realen Klimazonen entspricht)
    relevant_range = (T_celsius >= -30) & (T_celsius <= 30)
    optimal_factor = np.mean(ratio[relevant_range])
    
    # Berechne korrigierte SB-Strahlung
    corrected_sb = optimal_factor * sb_radiation
    
    # Plotte die Ergebnisse
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Strahlungswerte
    plt.subplot(2, 1, 1)
    plt.plot(T_celsius, linear_radiation, 'r-', label='Linear (A+BT)')
    plt.plot(T_celsius, sb_radiation, 'b--', label='Stefan-Boltzmann (ε·σ·T⁴)')
    plt.plot(T_celsius, corrected_sb, 'g-', label=f'Korrigiertes SB (Faktor: {optimal_factor:.3f})')
    plt.axvline(0, color='gray', linestyle=':', alpha=0.7)
    plt.axhline(A, color='gray', linestyle=':', alpha=0.7)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Temperatur (°C)')
    plt.ylabel('Ausstrahlung (W/m²)')
    plt.title('Vergleich der Strahlungsmodelle')
    plt.legend()
    
    # Schraffiere den relevanten Bereich
    plt.axvspan(-30, 30, alpha=0.2, color='yellow', label='Relevanter Bereich')
    
    # Plot 2: Verhältnis und Abweichung
    plt.subplot(2, 1, 2)
    plt.plot(T_celsius, ratio, 'k-', label='Verhältnis Linear/SB')
    plt.plot(T_celsius, np.ones_like(T_celsius) * optimal_factor, 'r--', 
             label=f'Optimaler Faktor: {optimal_factor:.3f}')
    plt.axvspan(-30, 30, alpha=0.2, color='yellow')
    plt.axhline(1.0, color='gray', linestyle=':', alpha=0.7)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Temperatur (°C)')
    plt.ylabel('Verhältnis Linear/SB')
    plt.title('Verhältnis zwischen linearer und Stefan-Boltzmann-Strahlung')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Tabelle mit Werten an bestimmten Temperaturen
    key_temps = [-40, -30, -20, -10, 0, 10, 20, 30, 40]
    print("\nVergleich der Strahlungsmodelle an ausgewählten Temperaturen:")
    print("=" * 80)
    print(f"{'T (°C)':<8} | {'Linear (W/m²)':<15} | {'SB (W/m²)':<15} | {'SB korr. (W/m²)':<15} | {'Verhältnis':<10} | {'Abw. korr. (%)':<12}")
    print("-" * 80)
    
    for temp in key_temps:
        idx = np.abs(T_celsius - temp).argmin()
        lin = linear_radiation[idx]
        sb = sb_radiation[idx]
        sb_corr = corrected_sb[idx]
        rat = ratio[idx]
        dev_corr = 100 * (sb_corr - lin) / lin
        
        print(f"{temp:<8.1f} | {lin:<15.2f} | {sb:<15.2f} | {sb_corr:<15.2f} | {rat:<10.4f} | {dev_corr:<12.2f}")
    
    print("=" * 80)
    print(f"Optimaler Korrekturfaktor für den Bereich -30°C bis 30°C: {optimal_factor:.4f}")
    print(f"Dies entspricht einem Wert von 0.93 * {optimal_factor/0.93:.4f}")
    
    # Erkläre, warum der Faktor 0.93 benötigt wird
    mean_temp = np.mean(T_celsius[relevant_range])
    print(f"\nBei der mittleren Temperatur im relevanten Bereich ({mean_temp:.1f}°C):")
    idx_mean = np.abs(T_celsius - mean_temp).argmin()
    lin_mean = linear_radiation[idx_mean]
    sb_mean = sb_radiation[idx_mean]
    ratio_mean = lin_mean / sb_mean
    
    print(f"- Lineare Strahlung: {lin_mean:.2f} W/m²")
    print(f"- SB-Strahlung: {sb_mean:.2f} W/m²")
    print(f"- Verhältnis Linear/SB: {ratio_mean:.4f}")
    print(f"- Benötigter Korrekturfaktor für SB: {ratio_mean:.4f}")
    
    return optimal_factor

# Fügen Sie am Ende des Skripts hinzu, um die Analyse auszuführen:
analyze_radiation_models()