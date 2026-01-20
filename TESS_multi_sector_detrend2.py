#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 09:49:52 2025

@author: j931d717
"""

import pandas as pd
import lightkurve as lk
import exoplanet as xo
import pymc as pm
import pymc_ext as pmx
import arviz as az
import corner
import numpy as np
import matplotlib.pyplot as plt

from lightkurve import search_lightcurve as slc
from lightkurve import search_targetpixelfile as stpf
from lightkurve import search_tesscut as stc
from lightkurve import DesignMatrix
from lightkurve import RegressionCorrector
from astropy import units as un
from ldtk import LDPSetCreator
from ldtk.filters import tess
from scipy import stats

import Prior_Values

target_number = 9

target = Prior_Values.target_list[target_number-1]
expected_per = Prior_Values.per_list[target_number-1]
expected_t0 = Prior_Values.t0_list[target_number-1]
expected_dur = Prior_Values.dur_list[target_number-1]
expected_rp = Prior_Values.rp_list[target_number-1]
expected_rs = Prior_Values.rs_list[target_number-1]
teff = Prior_Values.teff_list[target_number-1]
teff_err = Prior_Values.teff_err_list[target_number-1]
logg = Prior_Values.logg_list[target_number-1]
logg_err = Prior_Values.logg_err_list[target_number-1]
feh = Prior_Values.feh_list[target_number-1]
feh_err = Prior_Values.feh_err_list[target_number-1]

per_interval = 0.5

expected_t0 = expected_t0 - 2457000
expected_r = (expected_rp * 6.371) / (expected_rs * 696)
dur_sec = expected_dur / 24
#expected_per = 7.08945
#expected_t0 = 1873.588

sc = LDPSetCreator(teff=(teff, teff_err), logg=(logg, logg_err), z=(feh, feh_err),filters=[tess],dataset='vis-lowres')
ps = sc.create_profiles()
cq, eq = ps.coeffs_qd(do_mc=False)
print(f"TESS Filter (Quadratic Limb Darkening):")
print(f"  u1 = {cq[0][0]:.4f} ± {eq[0][0]:.4f}")
print(f"  u2 = {cq[0][1]:.4f} ± {eq[0][1]:.4f}")

search_result = slc(target, author="TESS-SPOC")
lc_list = []
for i in range(len(search_result)):
    lc_list.append(search_result[i].download())
for i in range(len(lc_list)):
    lc = lc_list[i]
    t_object = lc.time
    t = t_object.to_value(format="btjd", subfmt="float")
    cadence = np.nanmedian(np.diff(t))*24
    transit_ratio = expected_dur / cadence
    window = transit_ratio * 20
    window = int(window)
    if window % 2 == 0:
        window = window + 1   
    mask = lc.create_transit_mask(expected_per, expected_t0, dur_sec)
    cr_lc = lc.flatten(window_length=window).remove_nans() #detrend ONLY NO MASK
#    cr_lc = lc.flatten(window_length=window, mask=mask).remove_nans() #detrend ONLY
#    cr_lc = lc.remove_nans().normalize().remove_nans() #NO detrend
    lc_list[i] = cr_lc
for i in range(len(lc_list)-1):
    lc_list[i+1] = lc_list[i].append(lc_list[i+1])
lc1 = lc_list[len(lc_list)-1].remove_outliers(sigma=6)

t_object = lc1.time
t = t_object.to_value(format="btjd", subfmt="float")
y_flux = lc1.flux
y = []
for flux in y_flux:
    y.append(flux)
yerr = lc1.flux_err
yerr = yerr.value

phase = ((t-expected_t0)/expected_per)%1
trim=[]
for x in range(len(phase)):
    if phase[x]>0.2 and phase[x]<0.8:
#    if phase[x]>=0.5 and phase[x]<0.5:
        trim.append(x)
t_trimmed = np.delete(t, trim)
y_trimmed = np.delete(y_flux, trim)
y_trimmed2 = []
for flux in y_trimmed:
    y_trimmed2.append(flux)
yerr_trimmed = np.delete(yerr, trim)


model = pm.Model()
with model:
    mean = pm.Normal("mean", mu=1.0, sigma=0.1, initval=1.0)
    t0 = pm.Uniform("t0", lower=expected_t0-1, upper=expected_t0+1, initval=expected_t0)
    period = pm.Uniform("period", lower=expected_per-per_interval, upper=expected_per+per_interval, initval=expected_per)
    u1 = pm.Normal("u1", mu=cq[0][0], sigma=eq[0][0]
                   #, initval=cq[0][0]
                   )
    u2 = pm.Normal("u2", mu=cq[0][1], sigma=eq[0][1]
                   #, initval=cq[0][1]
                   )
#    r = pm.Normal("rprs", sigma=0.05, initval=expected_r)
    log_r = pm.Normal("log_r", mu=np.log(expected_r), sigma=1.0)
    r = pm.Deterministic("rprs", np.exp(log_r))
    b = xo.distributions.impact_parameter("b", r)
    orbit = xo.orbits.KeplerianOrbit(period=period, t0=t0, b=b)
    light_curve = (
        xo.LimbDarkLightCurve(u1, u2).get_light_curve(
            orbit=orbit, r=r, t=t_trimmed
        )[:, 0]
        + mean
    )
    pm.Deterministic("__light_curve", light_curve)
    
    pm.Normal("obs", mu=light_curve, sigma=yerr_trimmed, observed=y_trimmed2)
    
    trace = pm.sample(
        tune=5000, draws=5000, cores=4, chains=4, init='adapt_diag', return_inferencedata=True,
        target_accept=0.9, ProgressBarType=True
    )
    
    q16, q50, q84 = np.percentile(
        trace.posterior["__light_curve"].values, [16, 50, 84], axis=(0, 1)
        )

mean_period = np.mean(trace.posterior.period).values
mean_t0 = np.mean(trace.posterior.t0).values
mean_period_day = mean_period*un.d
mean_t0_day = mean_t0*un.d

print("Rendering Model Plots...")
for i in range(len(search_result)):
    lc = search_result[i].download()
    lc = lc.remove_nans().remove_outliers(sigma=7)
    true_sector = lc.sector
    plt.plot(t_trimmed, y_trimmed2, ".k", ms=2, label=f"{target} Sector {true_sector}")
    plt.plot(t_trimmed, q50)
    plt.fill_between(t_trimmed, q16, q84, alpha=0.3, label="posterior")
    plt.legend(fontsize=12, loc=3)
    plt.xlabel("time [days]", fontsize=16)
    plt.ylabel("Relative Flux", fontsize=16)
    tt = lc.time
    tt = tt.to_value(format="btjd", subfmt="float")
    plt.xlim(tt[0], tt[len(tt)-1])
    plt.savefig(f"/home/j931d717/transit_plots/{target}/{target}_sector{true_sector}_model.png")
    plt.show()
    
post_per = mean_period
#post_per = 
    
phase2 = ((t-expected_t0)/post_per)%1
phase_trimmed = np.delete(phase2, trim)
post_t0 = np.mean(trace.posterior.t0).values

phase_trimmed2 = []
y_trimmed3 = []
for i in range(len(phase_trimmed)):
    if phase_trimmed[i] <= 0.1 or phase_trimmed[i] >= 0.9:
        phase_trimmed2.append(phase_trimmed[i])
        y_trimmed3.append(y_trimmed2[i])
df = pd.DataFrame({'x': phase_trimmed2, 'y': y_trimmed3})
num_bins = 2000
df['x_bin'] = pd.cut(df['x'], bins=num_bins)
binned = df.groupby('x_bin', observed=True).agg(
    x_bin_center=('x', 'mean'),
    y_avg=('y', 'mean'),
    y_std=('y', 'std')
).reset_index(drop=True)
x_bins = []
x_minus_bins = []
y_avgs = []
for x in binned['x_bin_center']:
    x_bins.append(x)
for x in x_bins:
    x_minus_bins.append(x-1)
for y in binned['y_avg']:
    y_avgs.append(y)
zscores = stats.zscore(y_avgs)
keep_index = []
for i in range(len(zscores)):
    if zscores[i] < 4 and zscores[i] > -4:
        keep_index.append(i)
x_bins = np.array(x_bins)
x_bins = x_bins[keep_index]
x_minus_bins = np.array(x_minus_bins)
x_minus_bins = x_minus_bins[keep_index]
y_avgs = np.array(y_avgs)
y_avgs = y_avgs[keep_index]    
plt.scatter(x_bins, y_avgs,  
             color="black", s=5, zorder=1)
plt.scatter(x_minus_bins, y_avgs, 
             color="black", s=5, zorder=1)
plt.plot(phase_trimmed, q50, ".r", phase_trimmed-1, q50, ".r", markersize=2, zorder=2)
plt.xlim(-0.05,0.05)
plt.ylim()
plt.xlabel("Phase", fontsize=16)
plt.ylabel("Relative Flux", fontsize=16)
plt.title(target)
plt.savefig(f"/home/j931d717/transit_plots/{target}/{target}_multisector_transit.png")
plt.show()

post_table = az.summary(trace, var_names=["^(?!__).*"], filter_vars="regex", round_to=20)
print(post_table)
post_table.to_csv(f"/home/j931d717/transit_plots/{target}/{target}_multisector_csv")

truth = dict(
    zip(
        ["period", "rprs", "t0", "u1", "u2", "b"],
        pmx.eval_in_model([period, r, t0, u1, u2, b], model=model),
    )
)
_ = corner.corner(
    trace,
    title_fmt=".4g",
    var_names=["period", "rprs", "t0", "u1", "u2", "b"], 
    show_titles=True,
)

plt.savefig(f"/home/j931d717/transit_plots/{target}/{target}_multisector_corner.png")

az.plot_trace(trace, var_names=["period", "rprs", "t0", "u1", "u2", "b"])
plt.savefig(f"/home/j931d717/transit_plots/{target}/{target}_multisector_trace.png")

print("Rp/R* error:", ((np.mean(trace.posterior.rprs)-expected_r) / expected_r)*100)