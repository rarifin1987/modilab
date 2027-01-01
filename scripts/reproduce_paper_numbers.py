"""Reproduce every number reported in section 4 of the MoDiLab paper.

Run from the repository root:

    python scripts/reproduce_paper_numbers.py            # all parts, 10 seeds
    python scripts/reproduce_paper_numbers.py --seeds 2  # quick look
    python scripts/reproduce_paper_numbers.py --only A E # selected parts

Every statistical result is the mean and sample standard deviation over
independent runs. The runs of one series differ only in the random seed, which
sets the small initial displacements and the initial velocities. The values of
each single run are written to results_paper.json.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modilab import analysis as A  # noqa: E402
from modilab.core import Parameters, build_lattice, dimer, run  # noqa: E402
from modilab.ui.states import STATES  # noqa: E402
from modilab.units_io import element, to_real  # noqa: E402

DTS = (0.001, 0.002, 0.005, 0.01)


def ms(x, digits=3):
    x = np.asarray(x, float)
    return f"{x.mean():.{digits}g} +/- {x.std(ddof=1) if len(x) > 1 else 0:.1g}"


# ---------------------------------------------------------------- A. energy conservation (Table 2)
def energy_run(job):
    dim, dt, seed = job
    geo = dict(dim=2, lattice="square", cells=10, density=0.70) if dim == 2 else \
        dict(dim=3, lattice="fcc", cells=3, density=0.80)
    n = int(round(10.0 / dt))
    r = run(Parameters(temperature=1.0, dt=dt, n_steps=n, thermostat="nve",
                       save_every=max(1, n // 200), seed=seed, **geo))
    e = r.total_energy
    half = len(e) // 2
    return {"dim": dim, "dt": dt, "seed": seed, "rel": float(np.std(e) / abs(np.mean(e))),
            "drift": float(np.polyfit(r.time, e, 1)[0]),
            "T": float(r.temperature[half:].mean()), "stable": bool(r.stable)}


# ---------------------------------------------------------------- B. two-atom model (deterministic)
def part_b():
    out = {}
    dts = (0.02, 0.01, 0.005, 0.0025)
    for m in ("verlet", "euler"):
        err = []
        for dt in dts:
            e = dimer(1.5, 0.0, dt, int(round(20 / dt)), m)["energy"]
            err.append(float(np.nanmax(np.abs(e - e[0]))))
        out[m] = {"dt": dts, "max_error": err,
                  "slope": float(np.polyfit(np.log(dts), np.log(err), 1)[0])}
    return out


# ---------------------------------------------------------------- C. thermostat (section 4.2)
def thermostat_run(job):
    tau, seed = job
    r = run(Parameters(cells=8, density=0.6, temperature=0.8, initial_temperature=2.0,
                       tau_t=tau, n_steps=3000, save_every=50, seed=seed))
    T = r.temperature
    half = len(T) // 2
    k = int(np.argmax(np.abs(T - 0.8) < 0.1 * (2.0 - 0.8)))
    return {"tau": tau, "seed": seed, "t90": float(r.time[k]), "T": float(T[half:].mean()),
            "fluct": float(100 * np.std(T[half:]) / T[half:].mean())}


# ---------------------------------------------------------------- D. structure (Table 3)
def structure_run(job):
    dim, state, seed = job
    rho, T = STATES[dim][state]
    lat, cells = ("hex", 12) if dim == 2 else ("fcc", 4)
    box = build_lattice(lat, cells, rho)[1]
    r = run(Parameters(dim=dim, lattice=lat, cells=cells, density=rho, temperature=T,
                       r_cut=float(min(2.5, 0.49 * box.min())),
                       n_steps=2000 if dim == 2 else 1500, save_every=20, seed=seed))
    x, g = A.rdf(r, 0.4, 120)
    n = A.coordination_number(x, g, rho, dim)
    rm = A.first_minimum_after_peak(x, g)
    return {"dim": dim, "state": state, "seed": seed, "peak": float(x[np.argmax(g)]),
            "gmax": float(g.max()), "rmin": float(rm), "n1": float(np.interp(rm, x, n))}


# ---------------------------------------------------------------- E. Maxwell-Boltzmann (section 4.4)
def relaxation_run(job):
    dim, seed = job
    geo = dict(lattice="square", cells=12) if dim == 2 else dict(lattice="fcc", cells=3)
    r = run(Parameters(dim=dim, density=0.5, temperature=1.0, thermostat="nve",
                       velocity_init="equal_speed", n_steps=1500, save_every=10,
                       dt=0.005, seed=seed, **geo))
    sp = np.linalg.norm(r.velocities, axis=-1)
    bins = np.linspace(0, np.percentile(sp, 99.5) * 1.15, 26)
    dev = []
    for v in r.velocities:
        Tk = np.sum(v ** 2) / (dim * len(v) - dim)
        x, h = A.speed_histogram(v, bins)
        dev.append(np.mean(np.abs(h - A.maxwell_boltzmann_speed(x, Tk, dim))))
    dev = np.array(dev)
    late = dev[len(dev) // 2:].mean()
    end = slice(-300, None)
    return {"dim": dim, "seed": seed, "t_half": float(r.frame_time[np.argmax(dev < 0.5 * dev[0])]),
            "t_plateau": float(r.frame_time[np.argmax(dev < 1.5 * late)]),
            "T0": float(r.temperature[0]), "T1": float(r.temperature[end].mean()),
            "ke0": float(r.kinetic_energy[0]), "ke1": float(r.kinetic_energy[end].mean()),
            "pe0": float(r.potential_energy[0]), "pe1": float(r.potential_energy[end].mean())}


# ---------------------------------------------------------------- F. melting at constant energy
def melting_run(seed):
    """Superheated fcc crystal (N = 108, rho* = 0.90) that melts during an NVE run."""
    r = run(Parameters(dim=3, lattice="fcc", cells=3, density=0.90, temperature=1.9,
                       initial_noise=0.01, thermostat="nve", n_steps=10000,
                       save_every=20, seed=seed))
    g_vec = 2 * np.pi / r.lattice_constant * np.array(
        [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])
    x = r.unwrapped_positions - r.unwrapped_positions.mean(axis=1, keepdims=True)
    order = np.array([np.mean([abs(np.exp(1j * f @ g).mean()) for g in g_vec]) for f in x])
    smooth = np.convolve(order, np.ones(10) / 10, mode="same")
    k = int(np.argmax(smooth[5:-5] < 0.4)) + 5
    molten = bool(smooth[5:-5].min() < 0.4)
    s = r.params.save_every
    out = {"seed": seed, "molten": molten}
    if molten and k * s > 800:                       # crystal observed for at least 2 time units
        before = slice(200, k * s - 400)
        after = slice(min(k * s + 1000, 9000), None)
        out.update(t_melt=float(r.frame_time[k]),
                   T_before=float(r.temperature[before].mean()), T_after=float(r.temperature[after].mean()),
                   pe_before=float(r.potential_energy[before].mean()),
                   pe_after=float(r.potential_energy[after].mean()))
    return out


# ---------------------------------------------------------------- G. liquid argon near 85 K
def argon_run(seed):
    """Liquid at the density and temperature of the neutron experiment (85 K).

    The run starts very hot so that the fcc crystal melts; the thermostat then
    cools the liquid to 85 K. `order` (1 for a perfect crystal, about
    1/sqrt(N) for a liquid) confirms that no crystal is left.
    """
    sigma, eps = element("Ar")["sigma_nm"] * 10, element("Ar")["epsilon_K"]   # angstrom, K
    rho, T = 0.02125 * sigma ** 3, 85.0 / eps
    r = run(Parameters(dim=3, lattice="fcc", cells=4, density=rho, temperature=T,
                       initial_temperature=6.0, tau_t=1.0, n_steps=16000, save_every=20, seed=seed))
    g_vec = 2 * np.pi / r.lattice_constant * np.array(
        [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])
    late = r.positions[len(r.positions) * 2 // 5:]
    order = float(np.mean([abs(np.exp(1j * f @ q).mean()) for f in late for q in g_vec]))
    x, g = A.rdf(r, 0.4, 170)
    rm = A.first_minimum_after_peak(x, g)
    lag, m = A.msd(r, 0.4)
    keep = lag <= 6.0
    D = A.diffusion_coefficient(lag[keep], m[keep], 3)[0]
    half = len(r.temperature) * 2 // 5
    i = int(np.argmin(np.abs(x - rm)))
    return {"seed": seed, "rho": rho, "order": order, "T_K": float(r.temperature[half:].mean() * eps),
            "peak_A": float(x[np.argmax(g)] * sigma), "gmax": float(g.max()),
            "rmin_A": float(rm * sigma), "gmin": float(g[i]),
            "n1": float(np.interp(rm, x, A.coordination_number(x, g, rho, 3))),
            "D_cm2_s": float(to_real("diffusion", D, "Ar")[0]),
            "r_A": (x * sigma).tolist(), "g": g.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=list("ABCDEFGH"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results_paper.json")
    a = ap.parse_args()
    seeds = range(1, a.seeds + 1)
    res = json.load(open(a.out)) if Path(a.out).exists() else {}
    with ProcessPoolExecutor(a.workers) as pool:
        if "A" in a.only:
            res["A"] = list(pool.map(energy_run, [(d, dt, s) for d in (2, 3) for dt in DTS for s in seeds]))
            print("== A. NVE energy conservation, t* = 10 (Table 2) ==")
            for d in (2, 3):
                prev = None
                for dt in DTS:
                    q = [x for x in res["A"] if x["dim"] == d and x["dt"] == dt]
                    rel = np.array([x["rel"] for x in q])
                    ratio = "" if prev is None else f"  ratio to previous dt {ms(rel / prev)}"
                    print(f"{d}D dt={dt}: rel. std {rel.mean():.2e} +/- {rel.std(ddof=1):.1e}, "
                          f"T* {ms([x['T'] for x in q])}, drift {ms([x['drift'] for x in q])}{ratio}")
                    prev = rel
        if "B" in a.only:
            res["B"] = part_b()
            print("== B. two-atom model, t* = 20 ==")
            for m, v in res["B"].items():
                print(m, ["%.2e" % e for e in v["max_error"]], f"slope {v['slope']:.2f}")
        if "C" in a.only:
            res["C"] = list(pool.map(thermostat_run, [(t, s) for t in (0.05, 0.1, 1.0) for s in seeds]))
            print("== C. Berendsen thermostat ==")
            for tau in (0.05, 0.1, 1.0):
                q = [x for x in res["C"] if x["tau"] == tau]
                print(f"tau={tau}: t90 {ms([x['t90'] for x in q])} (tau ln10 = {tau * np.log(10):.3f}), "
                      f"<T> {ms([x['T'] for x in q], 4)}, fluctuation {ms([x['fluct'] for x in q])} %")
        if "D" in a.only:
            res["D"] = list(pool.map(structure_run, [(d, p, s) for d in (2, 3) for p in STATES[d] for s in seeds]))
            print("== D. structure (Table 3) ==")
            for d in (2, 3):
                for p in STATES[d]:
                    q = [x for x in res["D"] if x["dim"] == d and x["state"] == p]
                    print(f"{d}D {p}: " + ", ".join(f"{k} {np.mean([x[k] for x in q]):.3f} +/- {np.std([x[k] for x in q], ddof=1):.3f}"
                                                    for k in ("peak", "gmax", "rmin", "n1")))
        if "E" in a.only:
            res["E"] = list(pool.map(relaxation_run, [(d, s) for d in (2, 3) for s in seeds]))
            print("== E. relaxation from equal speeds, NVE ==")
            for d in (2, 3):
                q = [x for x in res["E"] if x["dim"] == d]
                print(f"{d}D: " + ", ".join(f"{k} {np.mean([x[k] for x in q]):.3f} +/- {np.std([x[k] for x in q], ddof=1):.3f}"
                                            for k in ("t_half", "t_plateau", "T0", "T1", "ke0", "ke1", "pe0", "pe1")))
        if "F" in a.only:
            res["F"] = list(pool.map(melting_run, seeds))
            print("== F. melting of a superheated crystal, NVE ==")
            q = [x for x in res["F"] if "T_after" in x]
            print(f"{len(q)} of {len(res['F'])} runs melted after an observed crystal stage")
            for k in ("t_melt", "T_before", "T_after", "pe_before", "pe_after"):
                print(f"  {k} {np.mean([x[k] for x in q]):.3f} +/- {np.std([x[k] for x in q], ddof=1):.3f}")
        if "G" in a.only:
            res["G"] = list(pool.map(argon_run, seeds))
            print("== G. liquid argon, 85 K, 0.02125 atoms per cubic angstrom ==")
            for k in ("T_K", "order", "peak_A", "gmax", "rmin_A", "gmin", "n1", "D_cm2_s"):
                print(f"  {k} {ms([x[k] for x in res['G']], 4)}")
    if "H" in a.only:
        print("== H. cost per step on this machine ==")
        for dim, lat, cells in ((2, "square", 10), (3, "fcc", 4), (3, "fcc", 5)):
            p = Parameters(dim=dim, lattice=lat, cells=cells, density=0.8, n_steps=200, save_every=50)
            t0 = time.time()
            run(p)
            print(f"{dim}D N={p.n_particles}: {(time.time() - t0) / 200 * 1e3:.1f} ms/step")
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
