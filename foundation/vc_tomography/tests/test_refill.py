"""Exposure-integrated refill shots, including the two row-time signs."""
import numpy as np
import pytest
from vc_tomography import _core
from vc_tomography.geometry import fit_refill_shots


def refill(sign=1, missing=False, noise=2e-5, shots=18, from_middle=False, readout=.6):
    rows, frames, T, E, pre = 200, 420, .033, .027, 100
    tau, theta, raster = sign*readout*T/rows, .003, 11.37*T
    vc = np.repeat((np.arange(rows//20)+.5)*20-.5, 20)
    timing_row = np.abs(vc - (rows - 1) / 2) if from_middle else vc
    u = (vc-(rows-1)/2)/(rows/2)
    x = np.zeros((frames,rows))
    primitive = lambda s: -np.expm1(-np.maximum(s,0)/theta)
    for j in range(shots):
        if missing and j in (3,8,12): continue
        start = pre*T + .009 + j*raster
        s = np.arange(frames)[:,None]*T + tau*timing_row[None,:] - start
        x -= .012*(1+.05*u-.03*u*u)*(primitive(s+E)-primitive(s))
    x += np.random.default_rng(79).normal(0,noise,x.shape)
    return x, rows, T, E, pre, tau


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("missing", [False, True])
def test_refill_recovery_and_covariance(sign, missing):
    x,n,T,E,pre,tau = refill(sign, missing)
    result = fit_refill_shots(x,n,T,E,pre)
    assert result is not None and result["usable"]
    assert result["x"][0] == pytest.approx(tau, rel=.005)
    assert result["x"][1] == pytest.approx(.003, rel=.02)
    assert result["x"][3] == pytest.approx(11.37*T, rel=1e-4)
    assert result["uncertainty_available"] and 0 < result["row_time_se"] < abs(tau)*.01
    assert _core.calibration_fit_refill_shots(x,T,E,pre)["row_time_identified"]
    assert result["cost"] == pytest.approx(.5*np.sum(result["residual"]**2), rel=1e-10)
    assert len(result["shots"]) >= 12


@pytest.mark.parametrize("sign", [-1, 1])
def test_refill_from_middle(sign):
    x, n, T, E, pre, tau = refill(sign, from_middle=True)
    fit = fit_refill_shots(x, n, T, E, pre, rows_from_middle=True)
    assert fit["x"][0] == pytest.approx(tau, rel=.01)


@pytest.mark.parametrize("readout", [.3, .9])
def test_refill_readout_fraction(readout):
    x, n, T, E, pre, tau = refill(-1, readout=readout)
    assert fit_refill_shots(x, n, T, E, pre)["x"][0] == pytest.approx(tau, rel=.01)


def test_insufficient_shots_invalid_noise_and_invalid_inputs():
    x,n,T,E,pre,_ = refill(shots=5)
    assert fit_refill_shots(x,n,T,E,pre) is None
    assert _core.calibration_fit_refill_shots(x,T,E,pre)["termination"] == "INSUFFICIENT_SUPPORT"
    x,n,T,E,pre,_ = refill(noise=0)
    r = _core.calibration_fit_refill_shots(x,T,E,pre)
    assert not r["usable"] and r["termination"] == "INVALID_NOISE"
    assert not r["uncertainty_available"] and np.isnan(r["row_time_se"])
    for period, exposure, leading in [(0,E,pre),(T,-E,pre),(T,E,len(x)+1)]:
        with pytest.raises(Exception): _core.calibration_fit_refill_shots(x,period,exposure,leading)
    x[10,2] = np.nan
    with pytest.raises(Exception): _core.calibration_fit_refill_shots(x,T,E,pre)


def test_usable_fit_can_have_unavailable_uncertainty():
    # Identical row profiles and shots at one exposure phase do not identify
    # every timing direction, despite a finite minimum of the dip residuals.
    x = np.random.default_rng(6).normal(0, 2e-5, (420, 1))
    for j in range(18):
        x[100+15*j] -= .012
    r = _core.calibration_fit_refill_shots(np.repeat(x, 200, axis=1), .033, .027, 100)
    assert r["usable"] and not r["uncertainty_available"] and np.isnan(r["row_time_se"])
    assert not r["row_time_identified"]       # (what the geometry step passes over)


def test_rows_timed_beyond_a_frame_period_are_not_taken():
    # A camera reads a frame's rows before the next frame: a fit whose rows would take longer is not a row time to
    # take, however well it fits (ESRF's test2 mosaic: -1331 us per row of 592 against a period of 19 ms).
    x, n, T, E, pre, tau = refill(readout=.6)
    assert _core.calibration_fit_refill_shots(x, T, E, pre)["row_time_identified"]
    x, n, T, E, pre, tau = refill(readout=1.3)
    r = _core.calibration_fit_refill_shots(x, T, E, pre)
    assert r["usable"] and r["uncertainty_available"] and abs(r["x"][0]) * n > T and not r["row_time_identified"]
