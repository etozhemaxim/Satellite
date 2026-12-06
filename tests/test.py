import numpy as np
import pytest
from reentry import simulate_entry, density, V_ENTRY, BETA, G0, R_NOSE, MU, R_E, K_Q

def test_density_monotonic():
   
    hs = np.linspace(0, 200e3, 500)
    rho = density(hs)
    assert np.all(np.diff(rho) <= 0)

def test_vacuum_energy_conservation():
    
    sol = simulate_entry(gamma0_deg=-5.0, rho_fn=lambda h: 0.0, t_max=1000.0)
    r, _, V, _ = sol['h'] + R_E, None, sol['V'], None
    E = 0.5*V**2 - MU/r
    assert np.ptp(E) / abs(E[0]) < 1e-6

def test_ballistic_peak_deceleration_matches_AE():
    
    gam = np.deg2rad(-5.0)
    H = 7e3
    n_AE = V_ENTRY**2 * np.sin(abs(gam)) / (2*np.e*H*G0)
    sol = simulate_entry(gamma0_deg=-5.0)
    assert abs(sol['n'].max() - n_AE) / n_AE < 0.25

def test_heat_flux_positive():
    sol = simulate_entry(gamma0_deg=-3.0)
    assert np.all(sol['q_dot'] >= 0)

def test_skip_for_shallow_angle():
    
    sol = simulate_entry(gamma0_deg=-0.5, t_max=3000.0)
    assert sol['h'][-1] > 60e3   # ушёл высоко, не долетел до земли

def test_steeper_angle_gives_higher_gload():
    n_shallow = simulate_entry(gamma0_deg=-2.0)['n'].max()
    n_steep   = simulate_entry(gamma0_deg=-6.0)['n'].max()
    assert n_steep > n_shallow