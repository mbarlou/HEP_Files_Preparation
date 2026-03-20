#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
ALICE Pb–Pb (√sNN = 5.02 TeV) → HEPData tables (FINAL)
Layout & names:
  Figure 3a–3d : pT spectra (K0S, Λ+Λ̄, Ξ-+Ξ̄+, Ω-+Ω̄+)
  Figure 4a    : <pT> vs <dNch/dη>
  Figure 4b    : Λ/K0S vs pT
  Table 3a     : dN/dy vs centrality (+ 0–90%)
  Table 3b     : <pT>   vs centrality (+ 0–90%)
  Figure 5     : Yield ratios to (π−+π+) vs <dNch/dη>

• Stat & syst in the same dependent variable.
• TH1 or TGraph input → paired stat/syst automatically; TH1 syst aligned to stat grid.
• Spectra/Λ/K0S rebinned to a canonical pT grid per particle; out-of-range bins zero padded.
• Multiplicity x-axis statistical uncertainty added (where available) as x errors.
• Dataset abstract (LaTeX) embedded; tarball rebuilt.
"""

import re
import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import uproot
from hepdata_lib import Submission, Table, Variable, Uncertainty, helpers

# Optional: PyROOT to write a graphs-only ROOT (not required for HEPData)
try:
    import ROOT  # type: ignore
    HAS_PYROOT = True
except Exception:
    HAS_PYROOT = False


# ===================== User‑tunable bits =====================

DEFAULT_ROOT = {
    "spectra":     "spectra_pbpb5_allpart.root",
    "lovk0s":      "lovk0s_pbpb5.root",
    "ratio_pions": "ratiotopions_pbpb5_allpart.root",
    "yield_mpt":   "yieldmeanpt_pbpb5_allpart.root",
}

DEFAULT_IMGS = {
    "fig3_spectra": "spectra_epos_full.pdf",
    "fig4a":        "meanpt.pdf",
    "fig4b":        "LamOverK0S.pdf",
    "fig5":         "img_MC_ToPionRatios.pdf",
}

# ---- official 0–90% rows from your table image ----
# Mean-pT (GeV/c)
OVERRIDE_MEANPT_0TO90: Dict[str, Dict[str, float]] = {
    r"$K^{0}_{\mathrm{S}}$":           {"value": 0.93962, "stat": 0.00078, "syst": 0.02446},
    r"$\Lambda+\bar{\Lambda}$":       {"value": 1.55,    "stat": 0.00,    "syst": 0.20   },
    r"$\Xi^{-}+\bar{\Xi}^{+}$":       {"value": 1.77,    "stat": 0.00,    "syst": 0.12   },
    r"$\Omega^{-}+\bar{\Omega}^{+}$": {"value": 1.98,    "stat": 0.02,    "syst": 0.13   },
}

# Yields (dN/dy)
OVERRIDE_YIELD_0TO90: Dict[str, Dict[str, float]] = {
    r"$K^{0}_{\mathrm{S}}$":           {"value": 36.81,  "stat": 0.05,   "syst": 2.95  },
    r"$\Lambda+\bar{\Lambda}$":       {"value": 17.93,  "stat": 0.03,   "syst": 1.77  },
    r"$\Xi^{-}+\bar{\Xi}^{+}$":       {"value": 3.23,   "stat": 0.00,   "syst": 0.31  },
    r"$\Omega^{-}+\bar{\Omega}^{+}$": {"value": 0.412,  "stat": 0.004,  "syst": 0.082 },
}

# Dataset abstract (LaTeX)
ABSTRACT = (
    r"The centrality dependence of strange ($K^{0}_{\mathrm S}$, $\Lambda+\bar{\Lambda}$) and multi-strange "
    r"($\Xi^{-}+\bar{\Xi}^{+}$, $\Omega^{-}+\bar{\Omega}^{+}$) hadron production is measured by ALICE in "
    r"lead--lead (Pb--Pb) collisions at a centre-of-mass energy per nucleon pair of "
    r"$\sqrt{s_{\mathrm{NN}}}=5.02~\mathrm{TeV}$, using the full data set collected during LHC Run~2 (2015 and 2018). "
    r"This is the largest heavy-ion data set analysed to date at the LHC and it allows for the extraction of "
    r"transverse-momentum ($p_{\mathrm T}$) spectra and $p_{\mathrm T}$-integrated yields with unprecedented precision "
    r"over a broad range of charged-particle multiplicity densities ($\langle dN_{\mathrm{ch}}/d\eta\rangle_{|\eta|<0.5}$), "
    r"probing regions where results from smaller collision systems (pp and p--Pb) are also available. "
    r"The $p_{\mathrm T}$ spectra evolve with centrality, featuring larger $\langle p_{\mathrm T}\rangle$ in central events for all particles. "
    r"The $\Lambda/K^{0}_{\mathrm S}$ ratio exhibits the distinctive baryon-to-meson enhancement in the intermediate-$p_{\mathrm T}$ region, "
    r"with a maximum that shifts to larger $p_{\mathrm T}$ for more central collisions. "
    r"The hadron-to-pion yield ratios are presented as a function of $\langle dN_{\mathrm{ch}}/d\eta\rangle_{|\eta|<0.5}$ and compared to "
    r"results from different collision systems and energies. A smooth connection from pp to Pb--Pb is observed, "
    r"demonstrating that collision system or energy do not play a role in the multiplicity evolution of this observable. "
    r"The previously reported enhancement of strangeness production in the multiplicity range probed in pp and p--Pb collisions "
    r"saturates in the multiplicity range of the Pb--Pb data. These results constitute a key test bench for theoretical models, "
    r"and a first comparison to the EPOS~4 generator is presented."
)

# Descriptions (LaTeX)
DESC_FIG3_SPECTRA = {
    r"$K^{0}_{\mathrm{S}}$":
        r"$K^{0}_{\mathrm{S}}$ transverse-momentum spectra in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ for different event centrality intervals.",
    r"$\Lambda+\bar{\Lambda}$":
        r"$\Lambda+\bar{\Lambda}$ transverse-momentum spectra in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ for different event centrality intervals.",
    r"$\Xi^{-}+\bar{\Xi}^{+}$":
        r"$\Xi^{-}+\bar{\Xi}^{+}$ transverse-momentum spectra in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ for different event centrality intervals.",
    r"$\Omega^{-}+\bar{\Omega}^{+}$":
        r"$\Omega^{-}+\bar{\Omega}^{+}$ transverse-momentum spectra in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ for different event centrality intervals.",
}
DESC_FIG4A = (
    r"$\langle p_{\mathrm{T}}\rangle$ as a function of "
    r"$\langle \mathrm{d}N_{\mathrm{ch}}/\mathrm{d}\eta \rangle$ for "
    r"$K^{0}_{\mathrm{S}},\,\Lambda,\,\Xi,$ and $\Omega$ production in Pb–Pb collisions at "
    r"$\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ at midrapidity."
)
DESC_FIG4B = (
    r"$\Lambda/K^{0}_{\mathrm{S}}$ ratio as a function of $p_{\mathrm{T}}$ for the 0–10% (central), "
    r"40–50% (intermediate) and 80–90% (peripheral) centrality classes."
)
DESC_T3A_YLD = (
    r"Integrated particle yields ($\mathrm{d}N/\mathrm{d}y$) as a function of centrality for "
    r"$K^{0}_{\mathrm{S}},\,\Lambda+\bar{\Lambda},\,\Xi^{-}+\bar{\Xi}^{+},\,\Omega^{-}+\bar{\Omega}^{+}$ "
    r"in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$. "
    r"The value $0.00$ indicates negligible statistical uncertainty."
)
DESC_T3B_MPT = (
    r"$\langle p_{\mathrm{T}}\rangle$ as a function of centrality for "
    r"$K^{0}_{\mathrm{S}},\,\Lambda+\bar{\Lambda},\,\Xi^{-}+\bar{\Xi}^{+},\,\Omega^{-}+\bar{\Omega}^{+}$ "
    r"in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$. "
    r"The value $0.00$ indicates negligible statistical uncertainty."
)

# ===================== utilities =====================

def imagemagick_available() -> bool:
    return bool(shutil.which("convert") or shutil.which("magick"))

# Keep YAML UTF‑8 (LaTeX & Unicode)
try:
    import yaml
    def _write_yaml_utf8(data, out_file):
        with open(out_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    helpers.write_yaml = _write_yaml_utf8
except Exception:
    pass

def classname(o) -> str:
    try: return o.classname
    except Exception:
        try: return o.classname()
        except Exception: return "unknown"

def is_dirlike(obj) -> bool:
    return hasattr(obj, "keys") and hasattr(obj, "classnames")

def iter_objects(rootdir, prefix=""):
    for k, cls in rootdir.classnames().items():
        name = k.split(";")[0]
        path = f"{prefix}{name}"
        obj = rootdir[name]
        if is_dirlike(obj):
            yield from iter_objects(obj, prefix=path + "/")
        else:
            c = classname(obj)
            if any(tag in c for tag in ("TH1", "TGraph")):
                yield (path, obj, c)

# ---- TH1 helpers ----
def th1_edges_vals_errs(h):
    try:
        hh = h.to_hist()
        edges = np.asarray(hh.axes[0].edges)
        vals  = np.asarray(hh.values())
        var   = hh.variances()
        errs  = np.sqrt(np.asarray(var)) if var is not None else np.sqrt(np.maximum(vals, 0.0))
        return edges, vals, errs
    except Exception:
        pass
    ax = h.member("fXaxis")
    nb = int(ax.member("fNbins")); xmin = float(ax.member("fXmin")); xmax = float(ax.member("fXmax"))
    edges = np.linspace(xmin, xmax, nb + 1)
    arr = h.member("fArray"); vals = np.array(arr[1:nb+1], dtype=float)
    sw2 = h.member("fSumw2") if hasattr(h, "member") else None
    if sw2 is not None and hasattr(sw2, "__len__") and len(sw2) >= nb + 2:
        errs = np.sqrt(np.array(sw2[1:nb+1], dtype=float))
    else:
        errs = np.sqrt(np.maximum(vals, 0.0))
    return edges, vals, errs

def th1_to_graph_arrays(h):
    edges, vals, errs = th1_edges_vals_errs(h)
    centers = 0.5*(edges[:-1] + edges[1:])
    halfw   = 0.5*(edges[1:] - edges[:-1])
    return np.asarray(centers), np.asarray(vals), np.asarray(halfw), np.asarray(errs), np.asarray(edges)

# ---- TGraph helpers ----
def tgraph_arrays(g):
    x = np.array(g.member("fX"), dtype=float)
    y = np.array(g.member("fY"), dtype=float)
    cls = classname(g)
    if "TGraphAsymmErrors" in cls:
        exl = np.array(g.member("fEXlow"), dtype=float)
        exh = np.array(g.member("fEXhigh"), dtype=float)
        eyl = np.array(g.member("fEYlow"), dtype=float)
        eyh = np.array(g.member("fEYhigh"), dtype=float)
    elif "TGraphErrors" in cls:
        ex  = np.array(g.member("fEX"), dtype=float)
        ey  = np.array(g.member("fEY"), dtype=float)
        exl = exh = ex; eyl = eyh = ey
    else:
        z = np.zeros_like(x); exl = exh = eyl = eyh = z
    xerr_sym = 0.5*(np.abs(exl) + np.abs(exh))
    return x, y, exl, exh, eyl, eyh, xerr_sym

def try_edges_from_graph(x, exl, exh, tol=1e-6) -> Optional[np.ndarray]:
    x   = np.asarray(x,   dtype=float)
    exl = np.asarray(exl, dtype=float)
    exh = np.asarray(exh, dtype=float)
    if x.size == 0: return None
    if np.any(exl <= 0) or np.any(exh <= 0): return None
    l = x - exl; r = x + exh
    if np.any(np.abs(r[:-1] - l[1:]) > tol): return None
    edges = np.empty(x.size + 1, dtype=float)
    edges[0] = l[0]
    edges[1:-1] = 0.5*(r[:-1] + l[1:])
    edges[-1] = r[-1]
    for i in range(1, len(edges)):
        if edges[i] < edges[i-1]: edges[i] = edges[i-1]
    return edges

# ---- series extraction/pairing ----
RE_STAT = re.compile(r'(?<![A-Za-z0-9])(stat|statistical)(?![A-Za-z0-9])', re.I)
RE_SYST = re.compile(r'(?<![A-Za-z0-9])(syst|sys|systematic|total|tot|box(?:es)?)(?![A-Za-z0-9])', re.I)

def is_stat(nm: str) -> bool: return bool(RE_STAT.search(nm.lower()))
def is_syst(nm: str) -> bool: return bool(RE_SYST.search(nm.lower()))

def base_key(nm: str) -> str:
    s = nm.lower(); s = RE_STAT.sub("", s); s = RE_SYST.sub("", s)
    s = re.sub(r'[^a-z0-9]+', '_', s); return re.sub(r'_+', '_', s).strip('_')

PARTICLE_MAP = {
    "k0s":  r"$K^{0}_{\mathrm{S}}$",
    "lam":  r"$\Lambda+\bar{\Lambda}$", "lambda": r"$\Lambda+\bar{\Lambda}$",
    "xi":   r"$\Xi^{-}+\bar{\Xi}^{+}$",
    "om":   r"$\Omega^{-}+\bar{\Omega}^{+}$",
    "omeg": r"$\Omega^{-}+\bar{\Omega}^{+}$", "omega": r"$\Omega^{-}+\bar{\Omega}^{+}$",
}
PARTICLE_SHORT = {"$K^{0}_{\\mathrm{S}}$":"K0S","$\\Lambda+\\bar{\\Lambda}$":"Lambda","$\\Xi^{-}+\\bar{\\Xi}^{+}$":"Xi","$\\Omega^{-}+\\bar{\\Omega}^{+}$":"Omega"}

def detect_particle(name: str, title: Optional[str] = None) -> Optional[str]:
    s = ((title or "") + " " + (name or "")).lower()
    for k, lab in PARTICLE_MAP.items():
        if k in s: return lab
    return None

def infer_centrality(name: str, title: Optional[str] = None) -> Optional[str]:
    for src in (title or "", name):
        m = re.search(r'(\d{1,2})\s*[-–]\s*(\d{1,2})\s*%?', src)
        if m: return f"{int(m.group(1))}-{int(m.group(2))}%"
    m = re.search(r'_(\d{1,2})(\d{2})$', re.sub(r'[^0-9_]', '', name))
    if m: return f"{int(m.group(1))}-{int(m.group(2))}%"
    return None

def extract_series(name: str, obj, cls, syst_obj=None, syst_cls=None):
    try:
        title = obj.member("fTitle")
    except Exception:
        title = None

    particle = detect_particle(name, title)
    cent = infer_centrality(name, title)

    if "TH1" in cls:
        xcen, y, ex, ey, edges_stat = th1_to_graph_arrays(obj)
        stat = {"sym": ey}
        syst = None
        if syst_obj is not None:
            if "TH1" in syst_cls:
                edges_sys, _, esys = th1_edges_vals_errs(syst_obj)
                if len(edges_sys) == len(edges_stat) and np.allclose(edges_sys, edges_stat, rtol=1e-9, atol=1e-9):
                    es_aligned = esys
                else:
                    es_aligned = _rebin_error_to_edges(edges_sys, esys, edges_stat)
                syst = {"sym": es_aligned}
            elif "TGraph" in syst_cls:
                xs, _, exl2, exh2, syl, syh, _ = tgraph_arrays(syst_obj)
                edges_sys = try_edges_from_graph(xs, exl2, exh2)
                if edges_sys is not None:
                    sapprox = 0.5*(np.abs(syl)+np.abs(syh))
                    es_aligned = _rebin_error_to_edges(edges_sys, sapprox, edges_stat)
                    syst = {"sym": es_aligned}
                else:
                    if len(xs)==len(xcen) and np.allclose(xs, xcen, rtol=1e-6, atol=1e-9):
                        sapprox = 0.5*(np.abs(syl)+np.abs(syh))
                        syst = {"sym": sapprox}
        xdef = ("edges", edges_stat)
        return {"name": name, "xdef": xdef, "y": y, "stat": stat, "syst": syst,
                "particle": particle, "centrality": cent, "kind": "graph_from_hist", "xerr_sym": ex}

    if "TGraph" in cls:
        x, y, exl, exh, eyl, eyh, xerr_sym = tgraph_arrays(obj)
        edges = try_edges_from_graph(x, exl, exh)
        xdef = ("edges", edges) if edges is not None else ("unbinned", x)
        if (np.any(eyl) or np.any(eyh)) and (not np.allclose(eyl,0) or not np.allclose(eyh,0)):
            stat = {"eyl": eyl, "eyh": eyh}
        else:
            stat = {"sym": np.zeros_like(y)}
        syst = None
        if syst_obj is not None and "TGraph" in syst_cls:
            xs, _, exl2, exh2, syl, syh, _ = tgraph_arrays(syst_obj)
            if len(xs)==len(x) and np.allclose(xs, x, rtol=1e-6, atol=1e-9) and (np.any(syl) or np.any(syh)):
                syst = {"eyl": np.abs(syl), "eyh": np.abs(syh)}
        elif syst_obj is not None and "TH1" in syst_cls:
            edges_sys, _, esys = th1_edges_vals_errs(syst_obj)
            if edges is not None:
                es_aligned = _rebin_error_to_edges(edges_sys, esys, edges)
                syst = {"sym": es_aligned}
            else:
                bc = 0.5*(edges_sys[:-1] + edges_sys[1:])
                if len(bc)==len(x) and np.allclose(bc, x, rtol=1e-6, atol=1e-9):
                    syst = {"sym": esys}
        return {"name": name, "xdef": xdef, "y": y, "stat": stat, "syst": syst,
                "particle": particle, "centrality": cent, "kind": "tgraph", "xerr_sym": xerr_sym}
    return None

def pair_stat_syst(objs: List[Tuple[str,object,str]]) -> List[dict]:
    groups: Dict[str, Dict[str, Tuple[str,object,str]]] = {}
    for nm, obj, cls in objs:
        key = base_key(nm); ent = groups.setdefault(key, {})
        if is_syst(nm): ent["syst"] = (nm, obj, cls)
        elif is_stat(nm): ent["stat"] = (nm, obj, cls)
        else: ent.setdefault("main", (nm, obj, cls))
    out=[]
    for g in groups.values():
        car = g.get("stat") or g.get("main")
        if not car: continue
        nm_car, obj_car, cls_car = car
        sy = g.get("syst")
        obj_s = sy[1] if sy else None
        cls_s = sy[2] if sy else None
        s = extract_series(nm_car, obj_car, cls_car, obj_s, cls_s)
        if s is not None: out.append(s)
    return out

# ---- rebinning ----
def _rebin_density_to_new_edges(old_edges, y, err_sym, new_edges):
    Eo = np.asarray(old_edges, float); En = np.asarray(new_edges, float)
    Yo = np.asarray(y, float);  So = np.asarray(err_sym, float)
    nb_o = len(Eo)-1; nb_n = len(En)-1
    y_new = np.zeros(nb_n); e2_new = np.zeros(nb_n)
    def overlap(a,b,c,d): lo = max(a,c); hi = min(b,d); return max(0.0, hi-lo)
    for j in range(nb_n):
        a, b = En[j], En[j+1]; wtot = b - a
        if wtot <= 0: continue
        i = np.searchsorted(Eo, a, side="right") - 1
        i = max(0, min(i, nb_o-1))
        while i < nb_o and Eo[i] < b:
            ol = overlap(a,b,Eo[i],Eo[i+1])
            if ol > 0:
                y_new[j]  += Yo[i] * ol
                e2_new[j] += (So[i]**2) * (ol**2)
            i += 1
        y_new[j]  /= wtot
        e2_new[j] /= (wtot*wtot)
    return y_new, np.sqrt(e2_new)

def _rebin_error_to_edges(old_edges, esym, target_edges):
    _, e_r = _rebin_density_to_new_edges(old_edges, np.ones(len(old_edges)-1), esym, target_edges)
    return e_r

def rebin_series_to_edges(series: List[dict], canonical_edges: np.ndarray):
    merged = []
    for s in series:
        kind, xdef = s["xdef"]
        if kind != "edges":  # skip unbinned
            continue
        Eo = np.asarray(xdef, float)
        y  = np.asarray(s["y"], float)
        if "sym" in s["stat"]:
            estat = np.asarray(s["stat"]["sym"], float)
        else:
            eyl = np.asarray(s["stat"].get("eyl", np.zeros_like(y)), float)
            eyh = np.asarray(s["stat"].get("eyh", np.zeros_like(y)), float)
            estat = 0.5*(np.abs(eyl) + np.abs(eyh))
        y_r, stat_r = _rebin_density_to_new_edges(Eo, y, estat, canonical_edges)
        snew = dict(s)
        snew["xdef"] = ("edges", canonical_edges)
        snew["y"] = y_r
        snew["stat"] = {"sym": stat_r}
        if s.get("syst") is not None:
            if "sym" in s["syst"]:
                _, sy_r = _rebin_density_to_new_edges(Eo, np.ones_like(y), s["syst"]["sym"], canonical_edges)
                snew["syst"] = {"sym": sy_r}
            elif "eyl" in s["syst"] and "eyh" in s["syst"]:
                sapprox = 0.5*(np.asarray(s["syst"]["eyl"], float) + np.asarray(s["syst"]["eyh"], float))
                _, sy_r = _rebin_density_to_new_edges(Eo, np.ones_like(y), sapprox, canonical_edges)
                snew["syst"] = {"sym": sy_r}
        merged.append(snew)
    return merged

# ---- HEPData helpers ----
def make_x_binned_from_edges(edges, name, units) -> Variable:
    x = Variable(name, is_independent=True, is_binned=True, units=units)
    x.values = [[float(lo), float(hi)] for lo, hi in zip(edges[:-1], edges[1:])]
    return x

def make_x_with_optional_symerr(vals, name, units="", xerr_sym=None) -> Variable:
    V = np.asarray(vals, float)
    if xerr_sym is None or len(xerr_sym) != len(V) or not np.any(np.asarray(xerr_sym) > 0):
        x = Variable(name, is_independent=True, is_binned=False, units=units)
        x.values = [float(v) for v in V]
        return x
    E = np.asarray(xerr_sym, float)
    x = Variable(name, is_independent=True, is_binned=True, units=units)
    x.values = [[float(V[i]-E[i]), float(V[i]+E[i])] for i in range(len(V))]
    return x

def add_unc(dep: Variable, label: str, sym=None, eyl=None, eyh=None):
    if eyl is not None and eyh is not None:
        eyl = np.asarray(eyl, float); eyh = np.asarray(eyh, float)
        if np.allclose(eyl, eyh, rtol=1e-8, atol=1e-12):
            u = Uncertainty(label, is_symmetric=True); u.values = [float(e) for e in eyh]
        else:
            u = Uncertainty(label, is_symmetric=False); u.values = [[float(eyl[i]), float(eyh[i])] for i in range(len(eyl))]
    else:
        vals = [float(e) for e in (np.zeros(len(dep.values)) if sym is None else sym)]
        u = Uncertainty(label, is_symmetric=True); u.values = vals
    dep.add_uncertainty(u)
def add_stat(dep, **kw): add_unc(dep, "stat.", **kw)
def add_syst(dep, **kw): add_unc(dep, "syst.", **kw)

# ===================== Builders =====================

def build_fig3_spectra(sub: Submission, spec_series: List[dict], img: Optional[Path]):
    order = [r"$K^{0}_{\mathrm{S}}$", r"$\Lambda+\bar{\Lambda}$", r"$\Xi^{-}+\bar{\Xi}^{+}$", r"$\Omega^{-}+\bar{\Omega}^{+}$"]
    letters = ["a", "b", "c", "d"]
    for P, letter in zip(order, letters):
        items = [s for s in spec_series if s["particle"] == P and s["xdef"][0] == "edges"]
        if not items: continue

        # canonical pT grid = most common among centralities
        buckets: Dict[Tuple, List[dict]] = {}
        for s in items:
            _, e = s["xdef"]; buckets.setdefault((len(e), tuple(np.round(e,6))), []).append(s)
        can_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
        canonical_edges = np.asarray(list(can_key[1]), float)
        rebinned = rebin_series_to_edges(items, canonical_edges)

        xvar = make_x_binned_from_edges(canonical_edges, r"$p_{\mathrm{T}}$", "GeV/c")

        t = Table(f"Figure 3{letter}")
        t.location = f"Figure 3{letter}"; t.description = DESC_FIG3_SPECTRA[P]
        t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
        if img and img.exists(): t.add_image(str(img.resolve()))
        t.add_variable(xvar)

        for s in rebinned:
            dep = Variable(r"$\frac{1}{N_{\mathrm{ev}}}\,\frac{\mathrm{d}^{2}N}{\mathrm{d}p_{\mathrm{T}}\,\mathrm{d}y}$",
                           is_independent=False, is_binned=False, units="(GeV/c)$^{-1}$")
            dep.values = [float(v) for v in s["y"]]
            add_stat(dep, **s["stat"])
            if s.get("syst") is not None: add_syst(dep, **s["syst"])
            dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
            dep.add_qualifier("Rapidity", r"$|y|<0.5$")
            if s.get("centrality"): dep.add_qualifier("Centrality", s["centrality"])
            dep.add_qualifier("Particle", P)
            t.add_variable(dep)
        sub.add_table(t)

def build_fig4a(sub: Submission, series_mpt: List[dict], img: Optional[Path]):
    if not series_mpt: return
    buckets: Dict[int, List[dict]] = {}
    for s in series_mpt:
        kind, x = s["xdef"]; n = len(x) if kind=="unbinned" else len(x)-1
        buckets.setdefault(n, []).append(s)
    items = buckets[max(buckets)]
    X = items[0]["xdef"][1] if items[0]["xdef"][0]=="unbinned" else 0.5*(np.asarray(items[0]["xdef"][1][:-1])+np.asarray(items[0]["xdef"][1][1:]))
    xerr = items[0].get("xerr_sym")
    xvar = make_x_with_optional_symerr(X, r"$\langle \mathrm{d}N_{\mathrm{ch}}/\mathrm{d}\eta \rangle$", "", xerr_sym=xerr)
    t = Table("Figure 4a")
    t.location = "Figure 4a"; t.description = DESC_FIG4A
    t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
    if img and img.exists(): t.add_image(str(img.resolve()))
    t.add_variable(xvar)
    for s in items:
        dep = Variable(r"$\langle p_{\mathrm{T}}\rangle$", is_independent=False, is_binned=False, units="GeV/c")
        dep.values = [float(v) for v in s["y"]]
        add_stat(dep, **s["stat"])
        if s.get("syst") is not None: add_syst(dep, **s["syst"])
        if s.get("particle"): dep.add_qualifier("Particle", s["particle"])
        dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
        t.add_variable(dep)
    sub.add_table(t)

def build_fig4b(sub: Submission, series: List[dict], img: Optional[Path]):
    if not series: return
    edges_series = [s for s in series if s["xdef"][0] == "edges"]
    if not edges_series: return
    buckets: Dict[Tuple, List[dict]] = {}
    for s in edges_series:
        _, e = s["xdef"]; buckets.setdefault((len(e), tuple(np.round(e,6))), []).append(s)
    can_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
    canonical_edges = np.asarray(list(can_key[1]), float)
    rebinned = rebin_series_to_edges(edges_series, canonical_edges)

    xvar = make_x_binned_from_edges(canonical_edges, r"$p_{\mathrm{T}}$", "GeV/c")
    t = Table("Figure 4b")
    t.location = "Figure 4b"; t.description = DESC_FIG4B
    t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
    if img and img.exists(): t.add_image(str(img.resolve()))
    t.add_variable(xvar)
    for s in rebinned:
        dep = Variable(r"$\Lambda/K^{0}_{\mathrm{S}}$", is_independent=False, is_binned=False)
        dep.values = [float(v) for v in s["y"]]
        add_stat(dep, **s["stat"])
        if s.get("syst") is not None: add_syst(dep, **s["syst"])
        if s.get("centrality"): dep.add_qualifier("Centrality", s["centrality"])
        dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
        t.add_variable(dep)
    sub.add_table(t)

def build_fig5(sub: Submission, series: List[dict], img: Optional[Path]):
    if not series: return
    buckets: Dict[int, List[dict]] = {}
    for s in series:
        kind, x = s["xdef"]; n = len(x) if kind=="unbinned" else len(x)-1
        buckets.setdefault(n, []).append(s)
    items = buckets[max(buckets)]
    X = items[0]["xdef"][1] if items[0]["xdef"][0]=="unbinned" else 0.5*(np.asarray(items[0]["xdef"][1][:-1])+np.asarray(items[0]["xdef"][1][1:]))
    xerr = items[0].get("xerr_sym")
    xvar = make_x_with_optional_symerr(X, r"$\langle \mathrm{d}N_{\mathrm{ch}}/\mathrm{d}\eta \rangle$", "", xerr_sym=xerr)
    t = Table("Figure 5")
    t.location = "Figure 5"; t.description = (
        r"$K^{0}_{\mathrm{S}},\,\Lambda+\bar{\Lambda},\,\Xi^{-}+\bar{\Xi}^{+},\,\Omega^{-}+\bar{\Omega}^{+}$ "
        r"yield ratios to $(\pi^{-}+\pi^{+})$ in Pb–Pb collisions at $\sqrt{s_{\mathrm{NN}}}=5.02\,\mathrm{TeV}$ "
        r"as a function of charged-particle multiplicity density at midrapidity."
    )
    t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
    if img and img.exists(): t.add_image(str(img.resolve()))
    t.add_variable(xvar)
    for s in items:
        dep = Variable(r"$\mathrm{Yield}/(\pi^{-}+\pi^{+})$", is_independent=False, is_binned=False)
        dep.values = [float(v) for v in s["y"]]
        add_stat(dep, **s["stat"])
        if s.get("syst") is not None: add_syst(dep, **s["syst"])
        if s.get("particle"): dep.add_qualifier("Particle", s["particle"])
        dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
        t.add_variable(dep)
    sub.add_table(t)

# Table 3a: dN/dy vs centrality (+ 0–90%)
def build_table3a_yields(sub: Submission, series_all: List[dict]):
    series_yld = [s for s in series_all if re.search(r"(yield|dndy)", s["name"], re.I)]
    if not series_yld: return

    by_part: Dict[str, dict] = {}
    for s in series_yld:
        P = s.get("particle")
        if P: by_part[P] = s

    any_s = next(iter(by_part.values()))
    n = len(any_s["y"])
    labels = ["0-10%","10-20%","20-30%","30-40%","40-50%","50-60%","60-70%","70-80%","80-90%"]
    labels = labels[:n] + ["0-90%"]

    xvar = Variable("Centrality", is_independent=True, is_binned=False)
    xvar.values = labels

    t = Table("Table 3a")
    t.location = "Table 3a"; t.description = DESC_T3A_YLD
    t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
    t.add_variable(xvar)

    for P, s in by_part.items():
        y = np.asarray(s["y"], float)

        if "sym" in s["stat"]:
            estat = np.asarray(s["stat"]["sym"], float)
        else:
            eyl = np.asarray(s["stat"].get("eyl", np.zeros_like(y)), float)
            eyh = np.asarray(s["stat"].get("eyh", np.zeros_like(y)), float)
            estat = 0.5*(np.abs(eyl)+np.abs(eyh))

        if s.get("syst") is None:
            esyst = np.zeros_like(y)
        elif "sym" in s["syst"]:
            esyst = np.asarray(s["syst"]["sym"], float)
        else:
            syl = np.asarray(s["syst"].get("eyl", np.zeros_like(y)), float)
            syh = np.asarray(s["syst"].get("eyh", np.zeros_like(y)), float)
            esyst = 0.5*(np.abs(syl)+np.abs(syh))

        if P in OVERRIDE_YIELD_0TO90:
            row = OVERRIDE_YIELD_0TO90[P]
            y_090   = float(row["value"])
            es_090  = float(row.get("stat", 0.0))
            eS_090  = float(row.get("syst", 0.0))
        else:
            w = np.ones_like(y); W = np.sum(w)
            y_090  = float(np.sum(w*y)/W)
            es_090 = float(np.sqrt(np.sum((w*estat)**2))/W)
            eS_090 = float(np.sqrt(np.sum((w*esyst)**2))/W)

        values_all = list(map(float, y)) + [y_090]
        estat_all  = list(map(float, estat)) + [es_090]
        esyst_all  = list(map(float, esyst)) + [eS_090]

        dep = Variable(r"$\mathrm{d}N/\mathrm{d}y$", is_independent=False, is_binned=False)
        dep.values = values_all
        add_stat(dep, sym=estat_all)
        add_syst(dep, sym=esyst_all)
        dep.add_qualifier("Particle", P)
        dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
        t.add_variable(dep)

    sub.add_table(t)

# Table 3b: <pT> vs centrality (+ 0–90%)
def build_table3b_meanpt(sub: Submission, series_mpt: List[dict], series_yld: List[dict]):
    series_mpt = [s for s in series_mpt if re.search(r"meanp?t", s["name"], re.I)]
    if not series_mpt: return

    by_part_mpt: Dict[str, dict] = {}
    for s in series_mpt:
        P = s.get("particle")
        if P: by_part_mpt[P] = s

    by_part_yld: Dict[str, dict] = {}
    for s in series_yld:
        P = s.get("particle")
        if P: by_part_yld[P] = s

    any_s = next(iter(by_part_mpt.values()))
    n = len(any_s["y"])
    labels = ["0-10%","10-20%","20-30%","30-40%","40-50%","50-60%","60-70%","70-80%","80-90%"]
    labels = labels[:n] + ["0-90%"]

    xvar = Variable("Centrality", is_independent=True, is_binned=False)
    xvar.values = labels

    t = Table("Table 3b")
    t.location = "Table 3b"; t.description = DESC_T3B_MPT
    t.keywords["reactions"] = ["Pb Pb -> X"]; t.keywords["cmenergies"] = [5020]
    t.add_variable(xvar)

    for P, s in by_part_mpt.items():
        vals = np.asarray(s["y"], float)

        if "sym" in s["stat"]:
            estat = np.asarray(s["stat"]["sym"], float)
        else:
            eyl = np.asarray(s["stat"]["eyl"], float); eyh = np.asarray(s["stat"]["eyh"], float)
            estat = 0.5*(np.abs(eyl)+np.abs(eyh))

        if s.get("syst") is None:
            esyst = np.zeros_like(vals)
        elif "sym" in s["syst"]:
            esyst = np.asarray(s["syst"]["sym"], float)
        else:
            syl = np.asarray(s["syst"]["eyl"], float); syh = np.asarray(s["syst"]["eyh"], float)
            esyst = 0.5*(np.abs(syl)+np.abs(syh))

        if P in OVERRIDE_MEANPT_0TO90:
            row = OVERRIDE_MEANPT_0TO90[P]
            m_0_90   = float(row["value"])
            es_0_90  = float(row.get("stat", 0.0))
            eS_0_90  = float(row.get("syst", 0.0))
        else:
            yld = by_part_yld.get(P)
            w = np.asarray(yld["y"], float) if yld is not None else np.ones_like(vals)
            W = np.sum(w) if np.sum(w) > 0 else 1.0
            m_0_90  = float(np.sum(w*vals)/W)
            es_0_90 = float(np.sqrt(np.sum((w*estat)**2))/W)
            eS_0_90 = float(np.sqrt(np.sum((w*esyst)**2))/W)

        values_all = list(map(float, vals)) + [m_0_90]
        estat_all  = list(map(float, estat)) + [es_0_90]
        esyst_all  = list(map(float, esyst)) + [eS_0_90]

        dep = Variable(r"$\langle p_{\mathrm{T}}\rangle$", is_independent=False, is_binned=False, units="GeV/c")
        dep.values = values_all
        add_stat(dep, sym=estat_all)
        add_syst(dep, sym=esyst_all)
        dep.add_qualifier("Particle", P)
        dep.add_qualifier("System", "Pb–Pb"); dep.add_qualifier("SQRT(S)/NUCLEON", 5020.0, "GeV")
        t.add_variable(dep)

    sub.add_table(t)

# ===================== scan & submission =====================

def scan(path: str, verbose=False) -> List[Tuple[str,object,str]]:
    p = Path(path)
    if not p.exists():
        print(f"[WARN] missing ROOT: {p}")
        return []
    f = uproot.open(p); out=[]
    for nm, obj, cls in iter_objects(f):
        out.append((nm, obj, cls))
    if verbose: print(f"[scan] {p.name:<34} objects={len(out)}")
    return out

def patch_submission_yaml(outdir: Path, abstract_text: str):
    """
    Inject the abstract ONLY and rebuild submission.tar.gz including
    all resources referenced by submission.yaml and every table YAML.
    """
    import yaml, tarfile

    sub_path = outdir / "submission.yaml"
    if not sub_path.exists():
        raise FileNotFoundError(f"{sub_path} not found.")

    # --- 1) Read existing submission.yaml written by hepdata_lib
    with open(sub_path, "r", encoding="utf-8") as f:
        docs = list(yaml.safe_load_all(f))
    if not docs:
        raise RuntimeError("submission.yaml is empty.")

    # --- 2) Add abstract (do not touch additional_resources here)
    top = docs[0] if isinstance(docs[0], dict) else {}
    top["data_abstract"] = abstract_text
    top["comment"]       = abstract_text
    docs[0] = top

    # --- 3) Write updated submission.yaml back to disk
    with open(sub_path, "w", encoding="utf-8") as f:
        yaml.safe_dump_all(docs, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    # --- 4) Collect ALL referenced files (from submission + tables)
    referenced = set()

    # submission-level resources (usually PNG + thumbnails with NO '/')
    for item in top.get("additional_resources", []) or []:
        loc = item.get("location")
        if isinstance(loc, str) and loc.strip():
            referenced.add(loc.strip())

    # table-level resources (image_file, thumbnail, and any 'auxiliary/...' PDFs)
    for yp in sorted(outdir.glob("*.yaml")):
        if yp.name == "submission.yaml":
            continue
        with open(yp, "r", encoding="utf-8") as f:
            y = yaml.safe_load(f) or {}

        # new hepdata_lib keys
        for k in ("image_file", "thumbnail"):
            if k in y and isinstance(y[k], str) and y[k].strip():
                referenced.add(y[k].strip())

        # table-level additional_resources
        for it in (y.get("additional_resources") or []):
            loc = it.get("location")
            if isinstance(loc, str) and loc.strip():
                referenced.add(loc.strip())

    # --- 5) Rebuild the tarball with YAMLs + every referenced file
    tar_path = outdir / "submission.tar.gz"
    if tar_path.exists():
        tar_path.unlink()

    with tarfile.open(tar_path, "w:gz") as tf:
        # all YAMLs
        for yp in sorted(outdir.glob("*.yaml")):
            tf.add(yp, arcname=yp.name)

        # all referenced resources
        for loc in sorted(referenced):
            p = outdir / loc
            if p.exists():
                tf.add(p, arcname=loc)
            else:
                print(f"[warn] Referenced file not found on disk: {loc}")

    print("[submission.yaml] abstract injected; tarball rebuilt with all referenced resources.")

# optional: TH1 → TGraphErrors converter
def convert_root_histos_to_graphs_on_disk(in_path: Path, out_path: Path, verbose=False) -> bool:
    if not HAS_PYROOT:
        if verbose: print(f"[graphify] PyROOT not available; skipping file conversion.")
        return False
    fin = ROOT.TFile.Open(str(in_path), "READ")
    if not fin or fin.IsZombie():
        print(f"[graphify] Cannot open {in_path}"); return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = ROOT.TFile.Open(str(out_path), "RECREATE")
    from array import array
    def recurse(din, dout):
        for key in din.GetListOfKeys():
            name = key.GetName()
            obj  = key.ReadObj()
            if obj.InheritsFrom("TDirectory"):
                newdir = dout.mkdir(name); newdir.cd(); recurse(obj, newdir); dout.cd()
            elif obj.InheritsFrom("TH1"):
                h = obj; nb = h.GetNbinsX(); xa = h.GetXaxis()
                x = array('d', [0.0]*nb); y = array('d', [0.0]*nb)
                ex = array('d', [0.0]*nb); ey = array('d', [0.0]*nb)
                for i in range(1, nb+1):
                    lo = xa.GetBinLowEdge(i); hi = xa.GetBinUpEdge(i)
                    x[i-1]  = 0.5*(lo+hi); ex[i-1] = 0.5*(hi-lo)
                    y[i-1]  = float(h.GetBinContent(i)); ey[i-1] = float(h.GetBinError(i))
                g = ROOT.TGraphErrors(nb, x, y, ex, ey)
                g.SetName(name); g.SetTitle(h.GetTitle() if h.GetTitle() else name)
                dout.WriteObject(g, name)
                if verbose: print(f"[graphify] TH1 -> TGraphErrors: {name}")
            elif obj.InheritsFrom("TGraph"):
                clone = obj.Clone(); clone.SetName(name); dout.WriteObject(clone, name)
    recurse(fin, fout); fout.Close(); fin.Close()
    if verbose: print(f"[graphify] Wrote graphs-only: {out_path}")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra",     default=DEFAULT_ROOT["spectra"])
    ap.add_argument("--lovk0s",      default=DEFAULT_ROOT["lovk0s"])
    ap.add_argument("--ratio-pions", default=DEFAULT_ROOT["ratio_pions"])
    ap.add_argument("--yield-mpt",   default=DEFAULT_ROOT["yield_mpt"])
    ap.add_argument("--fig3-img",      default=DEFAULT_IMGS["fig3_spectra"])
    ap.add_argument("--fig4a-img",     default=DEFAULT_IMGS["fig4a"])
    ap.add_argument("--fig4b-img",     default=DEFAULT_IMGS["fig4b"])
    ap.add_argument("--fig5-img",      default=DEFAULT_IMGS["fig5"])
    ap.add_argument("--outdir", default="hepdata_out")
    ap.add_argument("--images", default="auto", choices=["auto","on","off"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--write-converted-roots", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True)
    attach_images = (args.images=="on") or (args.images=="auto" and imagemagick_available())

    # Optional: write graphs-only ROOTs
    root_inputs = {"spectra": Path(args.spectra), "lovk0s": Path(args.lovk0s),
                   "ratio_pions": Path(args.ratio_pions), "yield_mpt": Path(args.yield_mpt)}
    root_for_scan = {}
    for key, p in root_inputs.items():
        if args.write_converted_roots and HAS_PYROOT:
            outp = p.with_name(p.stem + "_graphs.root")
            ok = convert_root_histos_to_graphs_on_disk(p, outp, verbose=args.verbose)
            root_for_scan[key] = outp if ok else p
        else:
            root_for_scan[key] = p

    # Scan & pair
    spec_series = pair_stat_syst(scan(str(root_for_scan["spectra"]), args.verbose))
    lok_series  = pair_stat_syst(scan(str(root_for_scan["lovk0s"]), args.verbose))
    rtp_series  = pair_stat_syst(scan(str(root_for_scan["ratio_pions"]), args.verbose))
    ym_series   = pair_stat_syst(scan(str(root_for_scan["yield_mpt"]), args.verbose))
    series_mpt  = [s for s in ym_series if re.search(r"meanp?t", s["name"], re.I)]
    series_yld  = [s for s in ym_series if re.search(r"(yield|dndy)", s["name"], re.I)]

    # Build in final order
    sub = Submission(); sub.description = ABSTRACT
    build_fig3_spectra(sub, spec_series, Path(args.fig3_img) if attach_images else None)
    build_fig4a(sub, series_mpt, Path(args.fig4a_img) if attach_images else None)
    build_fig4b(sub, lok_series, Path(args.fig4b_img) if attach_images else None)
    build_table3a_yields(sub, series_mpt + series_yld)
    build_table3b_meanpt(sub, series_mpt, series_yld)
    build_fig5(sub, rtp_series, Path(args.fig5_img) if attach_images else None)

    # Write YAMLs
    try:
        sub.create_files(str(outdir), remove_old=True)
    except TypeError:
        sub.create_files(str(outdir))

    # Copy images (optional)
    aux_paths = []
    # --- Copy your PDFs into auxiliary/ if you want them shown on the tables
    # (this is fine; table YAML will reference 'auxiliary/<name>.pdf')
    if attach_images:
        for p in [Path(args.fig3_img), Path(args.fig4a_img), Path(args.fig4b_img), Path(args.fig5_img)]:
            if p and p.exists():
                (outdir / "auxiliary").mkdir(exist_ok=True)
                shutil.copy2(p, outdir / "auxiliary" / p.name)

    # --- Inject abstract & pack ALL referenced files (PNGs, thumbnails, PDFs)
    patch_submission_yaml(outdir, ABSTRACT)

    print(f"\nDone. Output in: {outdir}")
    print("Upload:", outdir / "submission.tar.gz")

if __name__ == "__main__":
    main()
