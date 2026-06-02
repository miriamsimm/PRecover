# -------------------------------------------PRecover: recalculation.py-------------------------------------------- #
# Author: Miriam Simm                                                                                               #
# Email: miriam.simm@kit.edu                                                                                        #
# Description: Recalculation baseline                                                                               #
# Directly calculates selected process rates from the ICON two-moment scheme in NumPy and compares the results with #
# the process rates in the ICON output.                                                                             #
# ----------------------------------------------------------------------------------------------------------------- #


import json
import os
from pathlib import Path
from cmcrameri import cm
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)
import xarray as xr
from utils import get_args, transform_features, preprocessing

plt.rcParams["ytick.major.pad"] = 10
plt.rcParams["xtick.major.pad"] = 10
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "sans-serif",
        "font.size": 16,
    }
)
fig_width = 1.5 * 12 / 2.54
fig_height = 1.5 * fig_width * 2 / (1 + np.sqrt(5))
cm_colors = cm.batlow(np.linspace(0, 1, 10))


process_rate_names = {
    "d_qr_ac":   "Autoconversion",
    "d_qnc_sc":  "Cloud droplet self-collection",
    "d_qr_acc":  "Accretion",
    "d_qnr_sc":  "Raindrop self-collection",
    "d_qr_rf":   "Raindrop formation",
    "d_qr_evap": "Rain evaporation",
    "d_qi_dep":  "Vapor deposition on ice",
    "d_qr_melt": "Rain melting",
}

# ---------------Physical constants (ICON two-moment scheme)--------------- #
constants = {
    "dt": 20,  # [s]
    "rho_0": 1.225,  # reference air density
    "nu": 1,
    "x_star": 2.6 * 1e-10,  # [kg]
    "k_c": 9.44 * 1e9,  # [m3 kg-2 s-1]
    "q_crit": 1e-9,
    "q_crit_c": 1e-6,
    "q_crit_r": 1e-5,
    "rho_vel": 0.4,
    "rho_vel_c": 0.2,  # for cloud droplets
    "k_r": 5.78,
    "d_br": 1.1e-3,
    "k_rr": 4.33,
    "k_br": 1.0e3,
    "r_d": 461.51,  # gas constant of water vapor (dampf)
    "l_wd": 2.5008e6,  # specific heat of vaporization (wd: wasser->dampf)
    "k_t": 2.40e-2,  # heat conductivity of air
    "rho_w": 1e3,  # density of liquid water
    "rho_ice": 916.7,
    "nu_l": 1.5e-5,  # kinematic viscosity of air
    "a_het": 0.65,
    "b_het": 200.0,
    "t_freeze": 273.15,  # [K]
    "t_f": 233.0,  # [K]
    "t_3": 273.15,
    "c_z": 5.6,
    "q_crit_fr": 1.0e-6,
    "l_ed": 2.8345e6,
    "l_ew": 2.8345e6 - 2.5008e6,
    "e_3": 610.780000,
    "c_w": (3.1733 + 1.0) * 1004.64,
    "ecoll_c": 1.0,
    "d_coll_c": 4.0e-5,
    "d_crit_c": 1.0e-5,
    "d_crit_r": 1.0e-4,
    "ecoll_min": 0.01,
    "t_mult_min": 265.0,
    "t_mult_max": 270.0,
    "t_mult_opt": 268.0,
    "alpha_spacefilling": 0.01,
}

cloud = {
    "x_min": 4.2e-15,
    "x_max": 2.6e-10,
    "a_geo": 0.124,
    "b_geo": 0.333333,
    "a_vel": 3.75e5,
    "b_vel": 0.666667,
    "a_ven": 0.78,
    "b_ven": 0.308,
}
rain = {
    "x_min": 2.6e-10,
    "x_max": 3e-6,
    "a_geo": 0.124,
    "b_geo": 0.333333,
    "a_vel": 114.0137,
    "b_vel": 0.234370,
    "a_ven": 0.78,
    "b_ven": 0.308,
}
ice = {
    "x_min": 1.0e-12,
    "x_max": 1.0e-5,
    "a_geo": 0.835,
    "b_geo": 0.39,
    "a_vel": 27.7,
    "b_vel": 0.21579,
    "a_ven": 0.78,
    "b_ven": 0.308,
    "a_f": 0.589,
    "b_f": 56.2,
    "c": 0.333,
    "D_crit_c": 150e-6,
    "q_crit_c": 1e-5,
    "ecoll_c": 0.8,
    "s_vel": 0.25,
}
snow = {
    "x_min": 1.0e-10,
    "x_max": 2.0e-5,
    "a_geo": 5.13,
    "b_geo": 0.5,
    "a_vel": 8.294,
    "b_vel": 0.125,
    "a_ven": 0.78,
    "b_ven": 0.308,
    "a_f": 0.637,
    "b_f": 63.3,
    "c": 0.333,
    "D_crit_c": 150e-6,
    "q_crit_c": 1e-5,
    "ecoll_c": 0.8,
    "s_vel": 0.25,
}
graupel = {
    "x_min": 4.19e-9,
    "x_max": 5.30e-4,
    "a_geo": 0.142,
    "b_geo": 0.314,
    "a_vel": 100.0,
    "b_vel": 0.34,
    "a_ven": 0.78,
    "b_ven": 0.308,
    "a_f": 0.676,
    "b_f": 61.3,
    "c": 0.5,
    "D_crit_c": 100e-6,
    "q_crit_c": 1e-6,
    "ecoll_c": 1.0,
    "s_vel": 0.0,
}
hail = {
    "x_min": 2.6e-9,
    "x_max": 5.0e-3,
    "a_geo": 0.1366,
    "b_geo": 0.333333,
    "a_vel": 39.3,
    "b_vel": 0.166667,
    "a_ven": 0.78,
    "b_ven": 0.308,
    "a_f": 0.637,
    "b_f": 60.7,
    "c": 0.5,
    "ecoll_c": 1.0,
    "D_crit_c": 100e-6,
    "q_crit_c": 1e-6,
    "ecoll_c": 1.0,
    "s_vel": 0.0,
}


# ---------------Helper functions--------------- #
def mean_mass(q, n, params):
    return np.minimum(np.maximum(q / (n + 1e-20), params["x_min"]), params["x_max"])


def diameter(mean_mass, params):
    return params["a_geo"] * np.exp(params["b_geo"] * np.log(mean_mass))


def velocity(mean_mass, params):
    return params["a_vel"] * np.exp(params["b_vel"] * np.log(mean_mass))


def sat_pres_water(temp):  # ipsat = 1
    return 610.78 * np.exp(17.269 * (temp - 273.15) / (temp - 35.86))


def sat_pres_ice(temp):  # ipsat = 1
    return 610.78 * np.exp(21.875 * (temp - 273.15) / (temp - 7.66))


def diffusivity(temp, pres):
    return 8.7602e-5 * np.exp(1.81 * np.log(temp)) / pres


def rho_v_pointer(rho, particle_class=None):
    if particle_class == "cloud":
        hlp = np.log(np.maximum(rho, 1e-6) / constants["rho_0"])
        return np.exp(-constants["rho_vel_c"] * hlp)
    else:
        hlp = np.log(np.maximum(rho, 1e-6) / constants["rho_0"])
        return np.exp(-constants["rho_vel"] * hlp)


# ---------------Microphysics sub-routines--------------- #
def vapor_deposition(q, n, rho, g_i, s_si, params):
    dep_i = np.zeros_like(q)

    x = mean_mass(q, n, params)
    d = diameter(x, params)
    v = velocity(x, params) * rho_v_pointer(rho)

    f_v = params["a_f"] + params["b_f"] * np.sqrt(d * v)
    f_v = np.maximum(f_v, params["a_f"] / params["a_ven"])
    dep_i = g_i * n * params["c"] * d * f_v * s_si * constants["dt"]
    return np.where(q > 0.0, dep_i, 0.0)


def snow_melting(qs, qns, t, rho):
    melt = np.zeros_like(qs)
    mask = (t > constants["t_3"]) & (qs > 0.0)
    cond = np.where(mask)
    qs = qs[cond]
    qns = qns[cond]
    t = t[cond]
    rho = rho[cond]

    e_a = sat_pres_water(t)

    x = mean_mass(qs, qns, snow)
    d = diameter(x, snow)
    v = velocity(x, snow) * rho_v_pointer(rho)

    fv_q = snow["a_f"] + snow["b_f"] * np.sqrt(d * v)
    fh_q = 1.05 * fv_q

    mlt = 2.0 * np.pi / constants["l_ew"] * d * qns * constants["dt"]
    melt_h = mlt * constants["k_t"] * (t - constants["t_3"])
    melt_v = (
        mlt
        * d
        * constants["l_wd"]
        / constants["r_d"]
        * (e_a / t - constants["e_3"] / constants["t_3"])
    )
    melt_q = melt_h * fh_q + melt_v * fv_q
    melt_q = np.minimum(qs, np.maximum(melt_q, 0.0))
    melt_q = np.where((t - constants["t_3"]) > 10.0, qs, melt_q)
    melt[cond] = melt_q
    print(melt)
    print(melt.shape)
    return melt


def ice_melting(qi, qni, t):
    melt = np.zeros_like(qi)
    mask = (t > constants["t_3"]) & (qi > 0.0)
    cond = np.where(mask)
    qi = qi[cond]
    qni = qni[cond]

    x = mean_mass(qi, qni, ice)
    melt_q = np.where(x > cloud["x_max"], qi, 0.0)
    melt[cond] = melt_q
    return melt


def graupel_melting(qg, qng, t, rho):
    melt = np.zeros_like(qg)
    mask = (t > constants["t_3"]) & (qg > 0.0)
    cond = np.where(mask)
    qg = qg[cond]
    qng = qng[cond]
    t = t[cond]
    rho = rho[cond]

    e_a = sat_pres_water(t)

    x = mean_mass(qg, qng, graupel)
    d = diameter(x, graupel)
    v = velocity(x, graupel) * rho_v_pointer(rho)

    fv_q = graupel["a_f"] + graupel["b_f"] * np.sqrt(d * v)
    fh_q = 1.05 * fv_q

    mlt = 2.0 * np.pi / constants["l_ew"] * d * qng * constants["dt"]
    melt_h = mlt * constants["k_t"] * (t - constants["t_3"])
    melt_v = (
        mlt
        * d
        * constants["l_wd"]
        / constants["r_d"]
        * (e_a / t - constants["e_3"] / constants["t_3"])
    )
    melt_q = melt_h * fh_q + melt_v * fv_q
    melt_q = np.minimum(qg, melt_q)
    melt[cond] = melt_q
    return melt


def hail_melting(qh, qnh, t, rho):
    melt = np.zeros_like(qh)
    mask = (t > constants["t_3"]) & (qh > 0.0)
    cond = np.where(mask)
    qh = qh[cond]
    qnh = qnh[cond]
    t = t[cond]
    rho = rho[cond]

    e_a = sat_pres_water(t)

    x = mean_mass(qh, qnh, hail)
    d = diameter(x, hail)
    v = velocity(x, hail) * rho_v_pointer(rho)

    fv_q = hail["a_f"] + hail["b_f"] * np.sqrt(d * v)
    fh_q = 1.05 * fv_q

    mlt = 2.0 * np.pi / constants["l_ew"] * d * qnh * constants["dt"]
    melt_h = mlt * constants["k_t"] * (t - constants["t_3"])
    melt_v = (
        mlt
        * d
        * constants["l_wd"]
        / constants["r_d"]
        * (e_a / t - constants["e_3"] / constants["t_3"])
    )
    melt_q = melt_h * fh_q + melt_v * fv_q
    melt_q = np.minimum(qh, melt_q)
    melt[cond] = melt_q
    return melt


def hail_cloud_riming(qc, qnc, qh, qnh, t, rho, process):
    melt = np.zeros_like(qc)
    rime = np.zeros_like(qc)
    const0 = 1.0 / (constants["d_coll_c"] - constants["d_crit_c"])
    const1 = const0 * hail["ecoll_c"]
    const2 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_min"])
    const3 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_max"])
    const4 = constants["c_w"] / constants["l_ew"]

    x = mean_mass(qh, qnh, hail)
    x_cloud = mean_mass(qc, qnc, cloud)
    d = diameter(x, hail)
    d_cloud = diameter(x_cloud, cloud)

    mask = (
        (qc > constants["q_crit_c"])
        & (qh > hail["q_crit_c"])
        & (d > hail["D_crit_c"])
        & (d_cloud > constants["d_crit_c"])
    )
    cond = np.where(mask)
    qc = qc[cond]
    qnc = qnc[cond]
    qh = qh[cond]
    qnh = qnh[cond]
    t = t[cond]
    rho = rho[cond]
    x = x[cond]
    d = d[cond]
    x_cloud = x_cloud[cond]
    d_cloud = d_cloud[cond]

    v = velocity(x, hail) * rho_v_pointer(rho)
    v_cloud = velocity(x_cloud, cloud) * rho_v_pointer(rho, particle_class="cloud")

    e_coll_q = np.minimum(
        hail["ecoll_c"],
        np.maximum(const1 * (d_cloud - constants["d_crit_c"]), constants["ecoll_min"]),
    )
    rime_q = (
        np.pi
        / 4
        * e_coll_q
        * qnh
        * qc
        * constants["dt"]
        * (0.869 * d**2 + 1.9 * d * d_cloud + 1.26 * d_cloud**2)
        * (np.sqrt(1.15 * v**2 - 3.07 * v * v_cloud + 2.37 * v_cloud**2))
    )
    rime_q = np.minimum(qc, rime_q)
    qh = qh + rime_q

    if process == "riming":
        rime[cond] = rime_q
        return rime
    else:
        qh = np.where(
            t < constants["t_3"],
            qh
            - np.minimum(
                rime_q,
                (
                    3.5e8
                    * np.maximum(
                        0, np.minimum((const2 * (t - constants["t_mult_min"])), 1.0)
                    )
                    * np.maximum(
                        0.0, np.minimum((const3 * (t - constants["t_mult_max"])), 1.0)
                    )
                    * rime_q
                )
                * ice["x_min"],
            ),
            qh,
        )
        melt_q = np.where(
            t > constants["t_3"],
            np.minimum(qh, const4 * (t - constants["t_3"]) * rime_q),
            0.0,
        )
        melt[cond] = melt_q
        return melt


def graupel_cloud_riming(qc, qnc, qg, qng, t, rho, process):
    melt = np.zeros_like(qc)
    rime = np.zeros_like(qc)
    const0 = 1.0 / (constants["d_coll_c"] - constants["d_crit_c"])
    const1 = const0 * graupel["ecoll_c"]
    const2 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_min"])
    const3 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_max"])
    const4 = constants["c_w"] / constants["l_ew"]

    x = mean_mass(qg, qng, graupel)
    x_cloud = mean_mass(qc, qnc, cloud)
    d = diameter(x, graupel)
    d_cloud = diameter(x_cloud, cloud)

    mask = (
        (qc > constants["q_crit_c"])
        & (qg > graupel["q_crit_c"])
        & (d > graupel["D_crit_c"])
        & (d_cloud > constants["d_crit_c"])
    )
    cond = np.where(mask)
    qc = qc[cond]
    qnc = qnc[cond]
    qg = qg[cond]
    qng = qng[cond]
    t = t[cond]
    rho = rho[cond]
    x = x[cond]
    d = d[cond]
    x_cloud = x_cloud[cond]
    d_cloud = d_cloud[cond]

    v = velocity(x, graupel) * rho_v_pointer(rho)
    v_cloud = velocity(x_cloud, cloud) * rho_v_pointer(rho, particle_class="cloud")

    e_coll_q = np.minimum(
        graupel["ecoll_c"],
        np.maximum(const1 * (d_cloud - constants["d_crit_c"]), constants["ecoll_min"]),
    )
    rime_q = (
        np.pi
        / 4
        * e_coll_q
        * qng
        * qc
        * constants["dt"]
        * (0.862 * d**2 + 1.91 * d * d_cloud + 1.26 * d_cloud**2)
        * (np.sqrt(1.47 * v**2 - 3.31 * v * v_cloud + 2.37 * v_cloud**2))
    )
    rime_q = np.minimum(qc, rime_q)
    qg = qg + rime_q

    if process == "riming":
        rime[cond] = rime_q
        return rime
    else:
        qg = np.where(
            t < constants["t_3"],
            qg
            - np.minimum(
                rime_q,
                (
                    3.5e8
                    * np.maximum(
                        0, np.minimum((const2 * (t - constants["t_mult_min"])), 1.0)
                    )
                    * np.maximum(
                        0.0, np.minimum((const3 * (t - constants["t_mult_max"])), 1.0)
                    )
                    * rime_q
                )
                * ice["x_min"],
            ),
            qg,
        )
        melt_q = np.where(
            t > constants["t_3"],
            np.minimum(qg, const4 * (t - constants["t_3"]) * rime_q),
            0.0,
        )
        melt[cond] = melt_q
        return melt


def hail_rain_riming(qr, qnr, qh, qnh, t, rho, process):
    melt = np.zeros_like(qr)
    rime = np.zeros_like(qr)
    const2 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_min"])
    const3 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_max"])
    const4 = constants["c_w"] / constants["l_ew"]

    mask = (qr > constants["q_crit"]) & (qh > constants["q_crit"])
    cond = np.where(mask)
    qr = qr[cond]
    qnr = qnr[cond]
    qh = qh[cond]
    qnh = qnh[cond]
    t = t[cond]
    rho = rho[cond]

    x = mean_mass(qh, qnh, hail)
    x_rain = mean_mass(qr, qnr, rain)
    d = diameter(x, hail)
    d_rain = diameter(x_rain, rain)
    v = velocity(x, hail) * rho_v_pointer(rho)
    v_rain = velocity(x_rain, rain) * rho_v_pointer(rho, particle_class="cloud")

    rime_q = (
        np.pi
        / 4
        * qnh
        * qr
        * constants["dt"]
        * (0.869 * d**2 + 2.65 * d * d_rain + 2.74 * d_rain**2)
        * (np.sqrt(1.15 * v**2 - 3.45 * v * v_rain + 2.83 * v_rain**2))
    )
    rime_q = np.minimum(qr, rime_q)
    qh = qh + rime_q

    if process == "riming":
        rime[cond] = rime_q
        return rime
    else:
        qh = np.where(
            t < constants["t_3"],
            qh
            - np.minimum(
                rime_q,
                (
                    3.5e8
                    * np.maximum(
                        0, np.minimum((const2 * (t - constants["t_mult_min"])), 1.0)
                    )
                    * np.maximum(
                        0.0, np.minimum((const3 * (t - constants["t_mult_max"])), 1.0)
                    )
                    * rime_q
                )
                * ice["x_min"],
            ),
            qh,
        )
        melt_q = np.where(
            t > constants["t_3"],
            np.minimum(qh, const4 * (t - constants["t_3"]) * rime_q),
            0.0,
        )
        melt[cond] = melt_q
        return melt


def graupel_rain_riming(qr, qnr, qg, qng, t, rho, process):
    melt = np.zeros_like(qr)
    rime = np.zeros_like(qr)
    const2 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_min"])
    const3 = 1.0 / (constants["t_mult_opt"] - constants["t_mult_max"])
    const4 = constants["c_w"] / constants["l_ew"]

    mask = (qr > constants["q_crit"]) & (qg > constants["q_crit"])
    cond = np.where(mask)
    qr = qr[cond]
    qnr = qnr[cond]
    qg = qg[cond]
    qng = qng[cond]
    t = t[cond]
    rho = rho[cond]

    x = mean_mass(qg, qng, graupel)
    x_rain = mean_mass(qr, qnr, rain)
    d = diameter(x, graupel)
    d_rain = diameter(x_rain, rain)
    v = velocity(x, graupel) * rho_v_pointer(rho)
    v_rain = velocity(x_rain, rain) * rho_v_pointer(rho, particle_class="cloud")

    rime_q = (
        np.pi
        / 4
        * qng
        * qr
        * constants["dt"]
        * (0.862 * d**2 + 2.66 * d * d_rain + 2.74 * d_rain**2)
        * (np.sqrt(1.47 * v**2 - 3.71 * v * v_rain + 2.83 * v_rain**2))
    )
    rime_q = np.minimum(qr, rime_q)
    qg = qg + rime_q

    if process == "riming":
        rime[cond] = rime_q
        return rime
    else:
        qg = np.where(
            t < constants["t_3"],
            qg
            - np.minimum(
                rime_q,
                (
                    3.5e8
                    * np.maximum(
                        0, np.minimum((const2 * (t - constants["t_mult_min"])), 1.0)
                    )
                    * np.maximum(
                        0.0, np.minimum((const3 * (t - constants["t_mult_max"])), 1.0)
                    )
                    * rime_q
                )
                * ice["x_min"],
            ),
            qg,
        )
        melt_q = np.where(
            t > constants["t_3"],
            np.minimum(qg, const4 * (t - constants["t_3"]) * rime_q),
            0.0,
        )
        melt[cond] = melt_q
        return melt


# ---------------Recalculation functions--------------- #
def recalculation_d_qr_melt(X, variables):
    df = pd.DataFrame(X, columns=variables)
    t = df["temp"].values  # [K]
    rho = df["rho"].values  # [kg/m3]
    qc = df["qc"].values * rho
    qr = df["qr"].values * rho
    qs = df["qs"].values * rho
    qi = df["qi"].values * rho
    qh = df["qh"].values * rho
    qg = df["qg"].values * rho
    qnc = df["qnc"].values * rho
    qnr = df["qnr"].values * rho
    qns = df["qns"].values * rho
    qni = df["qni"].values * rho
    qnh = df["qnh"].values * rho
    qng = df["qng"].values * rho

    melt_q_total = (
        snow_melting(qs, qns, t, rho)
        + ice_melting(qi, qni, t)
        + graupel_melting(qg, qng, t, rho)
        + hail_melting(qh, qnh, t, rho)
        + graupel_rain_riming(qr, qnr, qg, qng, t, rho, process="melting")
        + hail_rain_riming(qr, qnr, qh, qnh, t, rho, process="melting")
        + hail_cloud_riming(qc, qnc, qh, qnh, t, rho, process="melting")
        + graupel_cloud_riming(qc, qnc, qg, qng, t, rho, process="melting")
    )
    return melt_q_total / rho


def recalculation_d_qr_ac(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"]  # [kg/m3]
    qc = df["qc"] * rho  # convert from mass mixing ratio to mass concentration
    qr = df["qr"] * rho
    qnc = df["qnc"] * rho

    qc_cloud = np.where(qc > constants["q_crit"], qc, 0.0)
    xc = np.minimum(np.maximum(qc_cloud / qnc, cloud["x_min"]), cloud["x_max"])
    tau = np.minimum(qr / (qc_cloud + qr), 0.9)
    hlp = np.log(np.maximum(rho, 1e-6) / constants["rho_0"])
    rho_cld = np.exp(-constants["rho_vel_c"] * hlp)

    au = (
        constants["k_c"]
        / (20 * constants["x_star"])
        * (constants["nu"] + 2.0)
        * (constants["nu"] + 4.0)
        / (constants["nu"] + 1.0) ** 2
        * qc_cloud**2
        * xc**2
        * constants["dt"]
        * rho_cld
    )
    phi = 600 * tau**0.68 * (1.0 - tau**0.68) ** 3
    au = au * (1.0 + phi / (1.0 - tau) ** 2)
    qr_ac = np.maximum(np.minimum(qc_cloud, au), 0.0)
    qr_ac = qr_ac / rho
    qr_ac = np.where(au > 1e-15, au, 0.0)  # needed, otherwise error that input contains NaN
    return qr_ac


def recalculation_d_qr_acc(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"]  # [kg/m3]
    qc = df["qc"] * rho
    qr = df["qr"] * rho

    tau = np.minimum(qr / (qc + qr), 1.0)
    phi = (tau / (tau + 5.0e-4)) ** 4
    ac = constants["k_r"] * qc * qr * phi * constants["dt"]
    qr_acc = np.minimum(qc, ac)
    qr_acc = qr_acc / rho
    return qr_acc


def recalculation_d_qr_rf(X, variables):
    df = pd.DataFrame(X, columns=variables)
    t = df["temp"].values  # [K]
    rho = df["rho"].values  # [kg/m3]
    qr = df["qr"].values * rho
    qnr = df["qnr"].values * rho
    qr_rf = np.zeros_like(qr)
    j_het = np.zeros_like(qr)

    mask1 = (
        (t < constants["t_freeze"])
        & (qr <= constants["q_crit_fr"])
        & (t < constants["t_f"])
    )
    cond1 = np.where(mask1)
    qr_rf[cond1] = qr[cond1]

    xr = mean_mass(qr, qnr, rain)

    mask2 = (
        (t < constants["t_freeze"])
        & (qr > constants["q_crit_fr"])
        & (t < constants["t_f"])
    )
    cond2 = np.where(mask2)
    qr_rf[cond2] = qr[cond2]

    mask3 = (
        (t < constants["t_freeze"])
        & (qr > constants["q_crit_fr"])
        & (t >= constants["t_f"])
    )
    cond3 = np.where(mask3)
    j_het[cond3] = (
        np.maximum(
            constants["b_het"]
            * (np.exp(constants["a_het"] * (constants["t_3"] - t[cond3])) - 1.0),
            0.0,
        )
        / constants["rho_w"]
        * constants["dt"]
    )
    print(j_het)

    mask4 = mask3 & (j_het >= 1e-20)
    cond4 = np.where(mask4)
    print(
        f"Shapes: {cond4}, {j_het[cond4].shape}, {qr[cond4].shape}, {xr[cond4].shape}"
    )
    fr_q = j_het[cond4] * qr[cond4] * xr[cond4] * constants["c_z"]
    qr_rf[cond4] = fr_q * qr[cond4] / np.maximum(fr_q, qr[cond4])
    qr_rf = qr_rf / rho
    return qr_rf


def recalculation_d_qr_evap(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"].values  # [kg/m3]
    qr = df["qr"].values * rho
    qc = df["qc"].values * rho
    qnr = df["qnr"].values * rho
    p = df["pres"].values
    t = df["temp"].values
    qv = df["qv"].values * rho

    e_d = qv * constants["r_d"] * t
    e_sw = sat_pres_water(t)
    s_sw = e_d / e_sw - 1.0

    mask = (s_sw < 0.0) & (qr > 0.0) & (qc < 1e-9)
    idx = np.where(mask)
    qr = qr[idx]
    qnr = qnr[idx]
    t = t[idx]
    p = p[idx]
    e_sw = e_sw[idx]
    rho = rho[idx]
    s_sw = s_sw[idx]

    d_vtp = diffusivity(t, p)
    g_d = (
        2.0
        * np.pi
        / (
            constants["l_wd"] ** 2 / (constants["k_t"] * constants["r_d"] * t**2)
            + constants["r_d"] * t / (d_vtp * e_sw)
        )
    )
    xr = mean_mass(qr, qnr, rain)
    dm = diameter(xr, rain)
    mu = np.where(
        dm <= 1.1e-3,
        6 * np.tanh((4.0 * 1e3 * (dm - 1.1e-3)) ** 2) + 1.0,
        30 * np.tanh((1.0 * 1e3 * (dm - 1.1e-3)) ** 2) + 1.0,
    )
    lam = (
        np.pi / 6 * constants["rho_w"] * (mu + 3.0) * (mu + 2.0) * (mu + 1.0) / xr
    ) ** (1 / 3)
    gfak = 1.357940435 + mu * (
        0.3033273220
        + mu * (-0.01299313363 + mu * (0.4002257774e-03 - mu * 0.4856703981e-05))
    )
    mm = mu + 5.0 / 2.0
    f_v = (
        0.78
        + 0.308
        + 0.71
        * 0.333
        * gfak
        * np.sqrt(9.292 / constants["nu_l"] * rho_v_pointer(rho) / lam)
        * (
            1
            - ((9.623 / 9.292) * np.exp(mm * np.log(lam / (622.2 + lam)))) / 2
            - ((9.623 / 9.292) ** 2 * np.exp(mm * np.log(lam / (2 * 622.2 + lam)))) / 8
            - ((9.623 / 9.292) ** 3 * np.exp(mm * np.log(lam / (3 * 622.2 + lam)))) / 16
            - 5
            * ((9.623 / 9.292) ** 4 * np.exp(mm * np.log(lam / (4 * 622.2 + lam))))
            / 127
        )
    )
    eva_q = g_d * qnr * (mu + 1.0) / lam * f_v * s_sw * constants["dt"]
    eva_q_fak = np.minimum(
        np.maximum(
            0.3
            + (1.0 - 0.3)
            / (0.9 * constants["d_br"] - 0.75 * constants["d_br"])
            * (dm - 0.75 * constants["d_br"]),
            0.3,
        ),
        1.0,
    )
    eva_q = eva_q_fak * eva_q
    eva_q = np.maximum(-eva_q, 0.0)
    eva_q = np.minimum(eva_q, qr)

    qr_evap = np.zeros_like(df["qr"])
    qr_evap[idx] = eva_q / rho
    return qr_evap


def recalculation_deposition(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"].values  # [kg/m3]
    qi = df["qi"].values * rho
    qs = df["qs"].values * rho
    qg = df["qg"].values * rho
    qh = df["qh"].values * rho
    qni = df["qni"].values * rho
    qns = df["qns"].values * rho
    qng = df["qng"].values * rho
    qnh = df["qnh"].values * rho
    p = df["pres"].values
    t = df["temp"].values
    qv = df["qv"].values * rho

    g_i = np.zeros_like(qi)
    s_si = np.zeros_like(qi)
    qvsi_diff = np.zeros_like(qi)

    mask1 = t < 273.15
    cond1 = np.where(mask1)
    e_d = qv[cond1] * constants["r_d"] * t[cond1]
    e_si = sat_pres_ice(t[cond1])
    s_si[cond1] = e_d / e_si - 1.0
    d_vtp = diffusivity(t[cond1], p[cond1])
    g_i[cond1] = (
        4
        * np.pi
        / (
            constants["l_ed"] ** 2
            / (constants["k_t"] * constants["r_d"] * t[cond1] ** 2)
            + constants["r_d"] * t[cond1] / (d_vtp * e_si)
        )
    )

    dep_ice = vapor_deposition(qi, qni, rho, g_i, s_si, ice)
    dep_snow = vapor_deposition(qs, qns, rho, g_i, s_si, snow)
    dep_graupel = vapor_deposition(qg, qng, rho, g_i, s_si, graupel)
    dep_hail = vapor_deposition(qh, qnh, rho, g_i, s_si, hail)

    qvsi_diff[cond1] = qv[cond1] - sat_pres_ice(t[cond1]) / (
        constants["r_d"] * t[cond1]
    )

    mask2 = mask1 & (np.abs(qvsi_diff) > 1e-20)
    cond2 = np.where(mask2)

    tau_i_i = 1 / constants["dt"] / qvsi_diff[cond2] * dep_ice[cond2]
    tau_s_i = 1 / constants["dt"] / qvsi_diff[cond2] * dep_snow[cond2]
    tau_g_i = 1 / constants["dt"] / qvsi_diff[cond2] * dep_graupel[cond2]
    tau_h_i = 1 / constants["dt"] / qvsi_diff[cond2] * dep_hail[cond2]
    x_i_i = tau_i_i + tau_s_i + tau_g_i + tau_h_i

    x_fac = qvsi_diff[cond2] / x_i_i * (1.0 - np.exp(-constants["dt"] * x_i_i))
    dep_ice[cond2] = np.where(x_i_i >= 1e-20, x_fac * tau_i_i, 0.0)

    np.where(
        qvsi_diff[cond2] < 0.0, np.maximum(dep_ice[cond2], -qi[cond2]), dep_ice[cond2]
    )
    dep_ice = dep_ice / rho
    return dep_ice


def recalculation_d_qnc_sc(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"]
    qc = df["qc"] * rho
    qnc = df["qnc"] * rho

    qc_cloud = np.where(qc > constants["q_crit"], qc, 0.0)
    scc = (
        constants["k_c"]
        * (constants["nu"] + 2.0)
        / (constants["nu"] + 1.0)
        * qc_cloud**2
        * constants["dt"]
        * rho_v_pointer(rho, particle_class="cloud")
    )
    scc = -np.minimum(qnc, scc)
    scc = scc / rho
    return scc


def recalculation_d_qnr_sc(X, variables):
    df = pd.DataFrame(X, columns=variables)
    rho = df["rho"]
    qr = df["qr"] * rho
    qnr = df["qnr"] * rho

    x = mean_mass(qr, qnr, rain)
    d = diameter(x, rain)

    scr = constants["k_rr"] * qnr * qr * rho_v_pointer(rho) * constants["dt"]
    br = np.where(
        d > 0.3e-3, (constants["k_br"] * (d - constants["d_br"]) + 1.0) * scr, 0
    )
    scr = -np.minimum(qnr, scr - br)
    scr = scr / rho
    return scr


# ---------------Evaluation and plotting functions--------------- #
def compute_metrics(args, y_true, y_pred):
    eps = 1 if args.process_rate in ["d_qnc_sc", "d_qc_sc"] else 1e-13
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    var = np.var(y_true - y_pred)
    r2_log = r2_score(np.log(np.abs(y_true) + eps), np.log(np.abs(y_pred) + eps))
    print(
        f"MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n Variance: {var:.4e} \n "
        f"R² (log): {r2_log:.4e} \n R²: {r2:.4e}"
    )


def scatter_plot(args, y_true, y_pred):
    _, ax = plt.subplots(figsize=(fig_height, fig_height), layout="constrained")
    ax.set_aspect("equal")
    ax.scatter(y_true, y_pred, s=0.5, color=cm_colors[2])
    ax.set_xlabel("True Values")
    ax.set_ylabel("Predicted Values")

    axis_limits = (
        [1e-15, 1e-3] if args.process_rate in ["d_qr_ac", "d_qr_acc"] else [0, 1e12]
    )
    ax.plot(axis_limits, axis_limits, "--", color="k")
    try:
        ax.set_xscale("log")
        ax.set_yscale("log")
        x_major = matplotlib.ticker.LogLocator(base=10.0, numticks=4)
        y_major = matplotlib.ticker.LogLocator(base=10.0, numticks=4)
        ax.xaxis.set_major_locator(x_major)
        ax.yaxis.set_major_locator(y_major)
        ax.set_xlim(axis_limits)
        ax.set_ylim(axis_limits)
    except Exception:
        pass
    ax.set_title(f"{process_rate_names[args.process_rate]}")
    plt.savefig(
        f"{args.plot_dir}/{args.process_rate}_scatter_plot.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.clf()
    plt.close()


def main():
    args = get_args()

    with open("config.json", "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    variables = params["input_variables"]

    filename = f"{args.input_dir}/preprocessed_datasets/evaluation/{args.process_rate}_combined_evaluation.npz"
    # TODO is the filename correct? (probably not)
    if args.process_rate not in ["d_qr_rf", "d_qi_dep"]:
        data = np.load(filename)
        X = data["features"]
        y = data["labels"]
        data.close()
        X = transform_features(
            args, X, variables, model_task="classification", direction="apply_inverse"
        )
    else:
        config_path = Path(args.config).resolve()
        with open(config_path, "r") as f:
            params = json.load(f)
        params = params[args.process_rate]
        if args.process_rate == "d_qr_rf":
            variables = params["input_variables"] + ["rho"]
        else:
            variables = params["input_variables"] + ["qns", "qs", "qng", "qg", "qnh", "qh"]
        variables += [args.process_rate]
        args.threshold = params["threshold"]
        _, _, _, _, _, _, _ = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=args.sample_size,
            process_rate=f"{args.process_rate}_recalculation",
            model_task="recalculation",
        )
        date_list = ["20230121", "20230223", "20230325", "20230423", "20230522", "20230623", "20230723"]
        if not os.path.exists(filename) and all(
            os.path.exists(
                f"{args.data_path}/{args.model_task}/{args.process_rate}_recalculation_"
                f"{date}_{args.integration_mode}_{args.timestep}.nc"
            )
            for date in date_list
        ):
            data = pd.concat(
                [
                    xr.open_dataset(
                        f"{args.data_path}/{args.model_task}/{args.process_rate}_recalculation_"
                        f"{date}_{args.integration_mode}_{args.timestep}.nc"
                    )
                    .to_dataframe()
                    .reset_index(drop=True)[variables]
                    for date in date_list
                ],
            ).to_numpy()
            sampling_indices = np.random.choice(
                len(data[:, -1]), size=int(1e7), replace=False
            )
            data = data[sampling_indices]

            data[:, :-1] = transform_features(
                args, data[:, :-1], variables, direction="apply", process_rate=f"{args.process_rate}_recalculation",
            )
            np.savez(filename, features=data[:, :-1], labels=data[:, -1])
            X = data[:, :-1]
            y = data[:, -1]
        elif os.path.exists(filename) and all(
            os.path.exists(
                f"{args.data_path}/{args.model_task}/{args.process_rate}_recalculation_"
                f"{date}_{args.integration_mode}_{args.timestep}.nc"
            )
            for date in date_list
        ):
            data = np.load(filename)
            X = data["features"]
            y = data["labels"]
            data.close()

    print(
        f"True values: mean = {y.mean()}, min = {y.min()}, max = {y.max()}, number of non-zero values = {(y > 0).sum()}"
    )

    if args.process_rate == "d_qr_ac":
        y_pred = recalculation_d_qr_ac(X, variables)
    elif args.process_rate == "d_qnc_sc":
        y_pred = recalculation_d_qnc_sc(X, variables)
        y_pred = np.abs(y_pred)
    elif args.process_rate == "d_qr_acc":
        y_pred = recalculation_d_qr_acc(X, variables)
    elif args.process_rate == "d_qnr_sc":
        y_pred = recalculation_d_qnr_sc(X, variables)
    elif args.process_rate == "d_qr_rf":
        y_pred = recalculation_d_qr_rf(X, variables)
    elif args.process_rate == "d_qr_evap":
        y_pred = recalculation_d_qr_evap(X, variables)
    elif args.process_rate == "d_qi_dep":
        y_pred = recalculation_deposition(X, variables)
    elif args.process_rate == "d_qr_melt":
        y_pred = recalculation_d_qr_melt(X, variables)
    else:
        raise ValueError(f"Unknown process rate: {args.process_rate}")
    compute_metrics(
        args, y, y_pred,
        dataset="Evaluation",
        filename_prefix="recalculation",
    )
    print(
        f"{args.process_rate} calculated: mean = {y_pred.mean()}, min = {y_pred.min()}, max = {y_pred.max()}, "
        f"number of non-zero values = {(y_pred > 0).sum()}"
    )
    scatter_plot(args, y, y_pred)


if __name__ == "__main__":
    main()
