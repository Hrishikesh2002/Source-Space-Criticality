#!/usr/bin/env python
"""
Estimate the acquisition low-pass of the recordings from their spectrum,
for when the file header does not record it (raw.info['lowpass'] equals
the Nyquist frequency).

Method: average-referenced Welch PSD, median across channels and files.
A power law fitted between 20 and 45 Hz (below line noise) is
extrapolated upward; the corner is the lowest frequency above 60 Hz where
the measured PSD falls 3 dB below that extrapolation (line-noise harmonics
excluded), and the 20 dB point marks where the roll-off is complete.
Also reports the 60 Hz (and 50 Hz) line-noise peak height.

Usage:  python estimate_acquisition_filter.py ["/data/eeg_data/resting files"] [n_files]
"""
import glob
import os.path as op
import sys
import numpy as np
from scipy import signal


def median_psd(data, fs, nperseg_s=4.0):
    f, p = signal.welch(data, fs=fs, nperseg=int(nperseg_s * fs), axis=-1)
    return f, np.median(p, axis=0)


def estimate_corner(f, psd, fit_band=(20.0, 45.0), search_from=60.0,
                    line_freqs=(50.0, 60.0), line_halfwidth=3.0):
    ok = (f >= fit_band[0]) & (f <= fit_band[1])
    slope, icpt = np.polyfit(np.log10(f[ok]), np.log10(psd[ok]), 1)
    with np.errstate(divide="ignore"):
        extrap_db = 10 * (icpt + slope * np.log10(np.maximum(f, 1e-9)))
    meas_db = 10 * np.log10(psd + 1e-300)
    deficit = extrap_db - meas_db
    mask = f >= search_from
    for lf in line_freqs:
        for k in range(1, int(f[-1] // lf) + 1):
            mask &= np.abs(f - k * lf) > line_halfwidth
    fm, dm = f[mask], deficit[mask]
    # require the deficit to persist (5 consecutive bins) to ignore noise
    def first_persistent(th, run=5):
        above = dm >= th
        for i in range(len(above) - run):
            if above[i:i + run].all():
                return float(fm[i])
        return None
    return {"fit_slope": float(slope), "corner_3db_hz": first_persistent(3.0),
            "rolloff_20db_hz": first_persistent(20.0)}


def line_noise_db(f, psd, lf, halfwidth=3.0, side=(5.0, 10.0)):
    pk = psd[np.abs(f - lf) <= halfwidth].max()
    nb = psd[(np.abs(f - lf) >= side[0]) & (np.abs(f - lf) <= side[1])]
    return float(10 * np.log10(pk / np.median(nb)))


def butter_mag2(f, fc, order=4):
    """|H(f)|^2 of an analog Butterworth low-pass (single-pass, causal)."""
    return 1.0 / (1.0 + (f / fc) ** (2 * order))


def fit_acquisition_model(f, psd, band=(15.0, 200.0), exclude=((7.0, 14.0), (55.0, 65.0), (115.0, 125.0))):
    """
    Fit psd(f) ~ A * f^-beta * |H_fc(f)|^2 + floor over `band`, excluding the
    alpha band and line-noise bins, by grid search over (beta, fc) with A and
    floor solved by non-negative least squares on relative error. Returns
    the best fit and the spread of fc among near-best fits, since the brain's
    own steepness (beta) and the filter corner are partly interchangeable.
    """
    from scipy.optimize import nnls
    m = (f >= band[0]) & (f <= band[1])
    for lo, hi in exclude:
        m &= ~((f >= lo) & (f <= hi))
    fm, pm = f[m], psd[m]
    w = 1.0 / pm
    fits = []
    for beta in np.arange(0.5, 4.01, 0.25):
        for fc in np.arange(15.0, 150.1, 2.5):
            X = np.c_[fm ** -beta * butter_mag2(fm, fc), np.ones_like(fm)] * w[:, None]
            coef, _ = nnls(X, pm * w)
            resid = np.log(np.maximum(X @ coef / w, 1e-300)) - np.log(pm)
            fits.append((float(np.mean(resid ** 2)), beta, fc, coef[0], coef[1]))
    fits.sort()
    best = fits[0]
    near = [x for x in fits if x[0] <= best[0] * 1.25]
    return {"rms_log_err": best[0] ** 0.5, "beta": best[1], "fc_hz": best[2],
            "floor": best[4], "fc_range_near_best": (min(x[2] for x in near), max(x[2] for x in near))}


def floor_db_rel(f, psd, floor, ref_band=(3.0, 6.0)):
    """White-floor level in dB relative to mean PSD in ref_band (avoids alpha)."""
    ref = psd[(f >= ref_band[0]) & (f <= ref_band[1])].mean()
    return float(10 * np.log10(max(floor, 1e-300) / ref))


def report(f, psd):
    fit = fit_acquisition_model(f, psd)
    fl_db = floor_db_rel(f, psd, fit["floor"])
    ln_db = line_noise_db(f, psd, 60.0)
    print(f"model fit (brain 1/f^beta x Butterworth low-pass + white floor), 15-200 Hz:")
    print(f"  low-pass corner fc = {fit['fc_hz']:.1f} Hz "
          f"(near-equivalent fits span {fit['fc_range_near_best'][0]:.1f}-{fit['fc_range_near_best'][1]:.1f} Hz)")
    print(f"  brain exponent beta = {fit['beta']:.2f}, fit rms log error = {fit['rms_log_err']:.3f}")
    print(f"  white floor: {fl_db:.1f} dB relative to the 3-6 Hz band")
    for lf in (50.0, 60.0):
        print(f"line noise at {lf:.0f} Hz: {line_noise_db(f, psd, lf):+.1f} dB above neighbours")
    print("\nmedian PSD (dB, relative to 10 Hz):")
    ref = psd[np.argmin(np.abs(f - 10))]
    for q in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200, 300, 480):
        print(f"  {q:4d} Hz: {10 * np.log10(psd[np.argmin(np.abs(f - q))] / ref):7.1f}")
    lo, hi = fit["fc_range_near_best"]
    cands = sorted({round(lo, 1), round(fit["fc_hz"], 1), round(hi, 1)})
    print("\nSUGGESTED calibration flags: --sensor-lowpass", " ".join(str(c) for c in cands),
          f"--sensor-floor-db {fl_db:.1f} --line-noise-db {ln_db:.1f}")
    return fit, fl_db, ln_db


def main():
    import mne
    mne.set_log_level("ERROR")
    folder = sys.argv[1] if len(sys.argv) > 1 else "/data/eeg_data/resting files"
    n_files = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    files = sorted(glob.glob(op.join(folder, "*.cnt")))[:n_files]
    psds, f = [], None
    for fn in files:
        raw = mne.io.read_raw_cnt(fn, preload=True, verbose=False)
        raw.pick("eeg").crop(tmax=min(120.0, raw.times[-1]))
        # restrict to the 64 scalp channels the pipeline analyses, if named so
        keep = [c for c in raw.ch_names if c.strip().isdigit() and 1 <= int(c) <= 64]
        if len(keep) == 64:
            raw.pick(keep)
        raw.set_eeg_reference("average", projection=True, verbose=False).apply_proj()
        f, p = median_psd(raw.get_data(), raw.info["sfreq"])
        psds.append(p)
        print(f"{op.basename(fn)}: {len(raw.ch_names)} channels, header lowpass {raw.info['lowpass']}")
    print()
    report(f, np.median(np.array(psds), axis=0))


if __name__ == "__main__":
    main()
