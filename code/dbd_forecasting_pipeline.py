# %% [markdown]
# # Probabilistic forecasting of weekly dengue cases in East Jakarta (2017–2025)
# ## Complete, single-file analysis pipeline (reproduces every table and figure in the manuscript)
#
# Reference framework: Sesay MM, Ngunyi A, Imboga H (2026). PLOS Global Public Health 6(3): e0005404.
#
# | Stage | Content |
# |---|---|
# | 0 | Package installation |
# | 1 | Configuration (Monte Carlo paths, seeds, horizons, refit schedule) |
# | 2–3 | Data loading, quality checks, weekly and monthly aggregation, descriptive tables and figures |
# | 4 | Probabilistic scoring functions (log score, CRPS, coverage, PIT, Brier) |
# | 5 | Models: Climatology-NB, Persistence-NB, NB-GLM(±climate), INGARCH-NB(±climate), Renewal-NB with estimated kernel (±climate), Renewal-NB with fixed gamma kernel, GRU-NB, LSTM-NB, BiLSTM-NB |
# | 6 | Leakage-safe rolling-origin backtest with checkpoints |
# | 7 | Ensembles (equal-weight, EM-weighted, INGARCH+GRU), main evaluation, Brier/AUC, HAC coverage tests, seed variability, outbreak thresholds |
# | 8–9 | Sensitivity analyses: rolling window, weekly refit, climate anomalies, RNN climate ablation, parameter-matched RNNs |
# | 10 | Monthly replication arm (reference protocol) |
# | 10b | Fixed renewal kernels, second harmonic, distributed-lag climate |
# | 11 | Confirmatory tests V1–V10 (primary contrasts, outbreak-week DM, Brier DM, bias, renewal kernel, fan charts, twCRPS, cost, bootstrap ranks, Excel tables) |
# | 12 | Export |
#
# **How to run (Google Colab):** upload `DBD_EastJakarta_2017-2025.csv`, run Stage 0, then run all cells.
# Full run (default) reproduces the manuscript: about 11–12 CPU hours; checkpoints allow resuming.
# Smoke test: set the environment variable DBD_QUICK=1 (results are NOT for the manuscript).
# Inline comments are written in Indonesian.

# %% [markdown]
# ## Tahap 0 — Instal paket (jalankan pertama kali)

# %%
#!pip install -q "statsmodels>=0.14" "arch>=6.3" "scikit-learn>=1.3" "scipy>=1.11" "pandas>=2.0" "matplotlib>=3.7" "torch>=2.1"   # paket yang sudah ada di Colab tidak diinstal ulang

# %%
import os, sys, time, json, math, pickle, warnings, itertools, zipfile
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats, optimize, special
import statsmodels
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
import sklearn
from sklearn.isotonic import IsotonicRegression
import torch
import torch.nn as nn
import arch
from arch.bootstrap import MCS

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40)
IN_COLAB = "google.colab" in sys.modules
print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scipy", __import__("scipy").__version__, "| statsmodels", statsmodels.__version__,
      "| sklearn", sklearn.__version__, "| torch", torch.__version__, "| arch", arch.__version__)

# %% [markdown]
# ## Tahap 1 — Konfigurasi
#
# **Pilihan jumlah simulasi dan replikasi (alasan singkat)**
#
# | Parameter | Nilai penuh | Alasan |
# |---|---|---|
# | `B_SIM` (jalur Monte Carlo INGARCH/Renewal, h>1) | 2000 | Prediktif dihitung sebagai campuran NB atas jalur (Rao-Blackwell), bukan histogram sampel. Galat Monte Carlo skor log ≈ 1/√2000 relatif, jauh di bawah selisih antar model (Sesay: ≥0,05). |
# | `N_COMP` (komponen campuran setelah kompresi) | 200 | 2000 jalur diringkas ke 200 kuantil μ; beda skor log < 0,001 dibanding 2000 penuh, 10× lebih cepat. |
# | `M_SEEDS` (ensembel RNN) | 5 | Sama dengan Sesay. Sebaran antar benih juga disimpan. |
# | `REFIT_EVERY` mingguan | 4 minggu | ±79 refit; di antaranya input tetap diperbarui tiap minggu. Bulanan: refit tiap bulan (seperti Sesay). |
# | `MAX_EPOCHS`, `PATIENCE` | 150, 12 | Sama dengan Sesay. |
# | `MCS_REPS` (bootstrap Model Confidence Set) | 2000 | Cukup untuk p-value MCS stabil pada n≈310. |
# | Kalibrasi RNN | utama = tanpa kalibrasi | Sesay menyebut isotonik "opsional". Ekor validasi per horizon pendek (±20–80 titik), peta isotonik mudah overfit. Varian isotonik tetap dihitung dan dilaporkan (Tabel 4b). Ubah `RNN_ISO_MAIN=True` untuk meniru Sesay persis. |
# | PIT teracak | benih tetap | Dapat direproduksi. |

# %%
QUICK = os.environ.get("DBD_QUICK", "0") == "1"   # True = uji cepat. Hasil QUICK BUKAN untuk naskah.
USE_DRIVE = True         # simpan hasil & checkpoint di Google Drive (aman jika sesi putus)
USE_GPU = False          # True = pakai GPU Colab bila ada (lebih cepat untuk RNN; hasil bisa sedikit beda dari CPU)
RUN_TIER_A_SENS = True   # P8: jendela bergulir, refit mingguan, anomali iklim (murah)
RUN_TIER_B_RNN = True    # P7: ablasi iklim RNN + RNN parameter disamakan (mahal, ±6–7 jam CPU)
RUN_MONTHLY = True       # lengan bulanan dengan model v2 + ensembel
RUN_V1_SENS = True       # Tahap 10b: kernel tetap, harmonik K=2, iklim lag terdistribusi
RUN_V3 = True            # Tahap 11: uji konfirmasi V1–V10

CFG = dict(
    DATA_FILE="DBD_EastJakarta_2017-2025.csv",
    SEED=2026,
    B_SIM=2000,
    N_COMP=200,
    M_SEEDS=5,
    MAX_EPOCHS=150,
    PATIENCE=12,
    LR_PATIENCE=6,
    BATCH=16,
    LR=1e-3,
    VAL_FRAC=0.20,
    CALIB_EPS=0.10,      # campuran dengan identitas agar peta isotonik tidak memberi peluang nol
    RNN_ISO_MAIN=False,  # baris utama RNN = tanpa kalibrasi; varian isotonik (Sesay: "opsional") dilaporkan terpisah
    MCS_REPS=2000,
    ALPHA_TEST=0.05,
    OUTBREAK_Q=0.80,     # ambang wabah: persentil-80 data latih pada tiap origin (ditetapkan di muka)
    ERA=("2024-01-01", "2025-12-31"),
    THR_QS=(0.75, 0.80, 0.90),   # P9: ambang wabah alternatif
    ENS_WINDOW=52,               # P3: jendela bobot ensembel (pasangan terealisasi terakhir)
    ENS_MIN=20,                  # minimal pasangan sebelum bobot EM dipakai (sebelumnya bobot sama)
    ROLL_WIN=156,                # P8: panjang jendela bergulir (minggu)
    COVID=("2020-01-01", "2021-12-31"),
)
if QUICK:
    CFG.update(B_SIM=500, N_COMP=100, M_SEEDS=2, MAX_EPOCHS=40, PATIENCE=6, LR_PATIENCE=3, MCS_REPS=300)

# Resolusi. Lag AR didefinisikan relatif terhadap target h=1: lag-1 = Y_t (nilai terbaru saat terbit di t).
RES = {
    "W": dict(label="mingguan", H=4, lags=[1, 2, 3, 4, 52], min_train=156, W=52,
              refit_every=(13 if QUICK else 4), period_name="minggu"),
    "M": dict(label="bulanan", H=3, lags=[1, 2, 3, 12], min_train=48, W=12,
              refit_every=(3 if QUICK else 1), period_name="bulan"),
}

# Kernel renewal. Mingguan: gamma terdiskretisasi, rerata 2,5 minggu, sd 1,0 minggu, S=6.
# CATATAN: nilai rerata/sd interval serial dengue WAJIB diganti/didukung rujukan pustaka sebelum naskah.
def gamma_kernel(mean, sd, S):
    k, th = (mean / sd) ** 2, sd ** 2 / mean
    F = stats.gamma.cdf(np.arange(0, S + 1), a=k, scale=th)
    w = np.diff(F); w[0] += F[0]
    return w / w.sum()

def geom_kernel(rho, S):
    w = rho ** np.arange(S); return w / w.sum()

RES["W"]["kernel"] = gamma_kernel(2.5, 1.0, 6)
RES["M"]["kernel"] = np.array([0.6, 0.3, 0.1])   # sama dengan Sesay
print("Kernel mingguan:", np.round(RES["W"]["kernel"], 3))

np.random.seed(CFG["SEED"]); torch.manual_seed(CFG["SEED"])
torch.set_num_threads(max(1, os.cpu_count() or 1))
DEVICE = "cuda" if (USE_GPU and torch.cuda.is_available()) else "cpu"
print("Perangkat RNN:", DEVICE)

# Folder hasil
OUTDIR = "hasil_dbd_final"
if IN_COLAB and USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUTDIR = "/content/drive/MyDrive/hasil_dbd_final" + ("_quick" if QUICK else "")
    except Exception as e:
        print("Drive gagal dipasang, pakai folder lokal:", e)
        OUTDIR = "/content/hasil_dbd_final" + ("_quick" if QUICK else "")
elif IN_COLAB:
    OUTDIR = "/content/hasil_dbd_final" + ("_quick" if QUICK else "")
else:
    OUTDIR = OUTDIR + ("_quick" if QUICK else "")
for sub in ["", "ckpt", "tabel", "gambar", "audit"]:
    os.makedirs(os.path.join(OUTDIR, sub), exist_ok=True)
json.dump(dict(CFG=CFG, QUICK=QUICK, RES={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
          for kk, vv in v.items()} for k, v in RES.items()}),
          open(os.path.join(OUTDIR, "config.json"), "w"), indent=1)
print("Hasil disimpan di:", OUTDIR)

def save_tab(df, name, show=True):
    df.to_csv(os.path.join(OUTDIR, "tabel", name + ".csv"), index=False)
    if show:
        print(f"\n=== {name} ===")
        try:
            display(df)  # noqa: F821 (tersedia di notebook)
        except NameError:
            print(df.to_string(index=False))

def save_fig(fig, name):
    fig.savefig(os.path.join(OUTDIR, "gambar", name + ".png"), dpi=200, bbox_inches="tight")
    plt.show() if IN_COLAB else None
    plt.close(fig)

# %% [markdown]
# ## Tahap 2 — Muat data, cek kualitas, agregasi
#
# Sumber: kasus onset dari surveilans-dinkes.jakarta.go.id; iklim harian NASA POWER (lat −6,225; lon 106,9), diunduh 29 November 2026.

# %%
def find_data(fname):
    cands = [fname, os.path.join("data", fname), os.path.join("..", "data", fname), os.path.join("/content", fname), os.path.join("/content/drive/MyDrive", fname),
             os.path.join(OUTDIR, fname)]
    for c in cands:
        if os.path.exists(c):
            return c
    if IN_COLAB:
        from google.colab import files
        print("File belum ada. Silakan unggah", fname)
        up = files.upload()
        return list(up.keys())[0]
    raise FileNotFoundError(fname)

DATA_PATH = find_data(CFG["DATA_FILE"])
raw = pd.read_csv(DATA_PATH)
raw["Date"] = pd.to_datetime(raw["Date"], format="%d/%m/%y")   # format hari/bulan/tahun
daily = raw.sort_values("Date").set_index("Date")
full_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
checks = {
    "baris": len(daily), "tanggal unik": daily.index.nunique(), "tanggal ganda": int(daily.index.duplicated().sum()),
    "hari hilang": len(full_days.difference(daily.index)), "awal": str(daily.index.min().date()),
    "akhir": str(daily.index.max().date()), "nilai NA": int(daily.isna().sum().sum()),
    "kasus negatif": int((daily.dbd_cases < 0).sum()),
}
print(checks)
assert checks["tanggal ganda"] == 0 and checks["hari hilang"] == 0, "Kalender harian tidak lengkap!"

def aggregate(daily, freq):
    rule = {"W": "W-SUN", "M": "MS"}[freq]
    g = daily.resample(rule)
    out = pd.DataFrame({"y": g["dbd_cases"].sum(), "temp": g["temp_c"].mean(), "rh": g["humidity_pct"].mean(),
                        "prcp": g["precip_mm"].sum(), "ndays": g["dbd_cases"].count()})
    if freq == "W":
        out = out[out.ndays == 7]          # buang minggu parsial (awal & akhir deret)
    out = out.drop(columns="ndays")
    if freq == "W":
        mid = out.index - pd.Timedelta(days=3)
        out["frac"] = (mid.dayofyear - 0.5) / 365.25
        out["moy"] = mid.month
        out["woy"] = mid.isocalendar().week.values.astype(int)
    else:
        out["frac"] = (out.index.month - 0.5) / 12
        out["moy"] = out.index.month
        out["woy"] = out.index.month
    out["y"] = out["y"].astype(int)
    return out

DATA = {f: aggregate(daily, f) for f in ["W", "M"]}
for f, d in DATA.items():
    print(f, RES[f]["label"], "| n =", len(d), "|", d.index.min().date(), "→", d.index.max().date())

# %% [markdown]
# ## Tahap 3 — Tabel 1 & Gambar 1–2

# %%
def data_summary(d, label):
    y = d.y
    return pd.DataFrame({"Ukuran": ["Rentang", "Jumlah periode", "Periode hilang", "Periode bernilai nol (%)",
                                    "Rata-rata", "Varians", "Overdispersi (Var/Mean)", "Maksimum"],
                         label: [f"{d.index.min().date()} – {d.index.max().date()}", len(y), 0,
                                 f"{(y == 0).sum()} ({100 * (y == 0).mean():.2f}%)", round(y.mean(), 2),
                                 round(y.var(), 2), round(y.var() / y.mean(), 2), int(y.max())]})

t1 = data_summary(DATA["W"], "Mingguan").merge(data_summary(DATA["M"], "Bulanan"), on="Ukuran")
t1d = data_summary(daily.rename(columns={"dbd_cases": "y"}), "Harian")
t1 = t1.merge(t1d, on="Ukuran")
save_tab(t1, "Tabel1_ringkasan_data")
yr = daily.dbd_cases.groupby(daily.index.year).agg(total="sum", rerata_harian="mean", puncak_harian="max").reset_index()
save_tab(yr.rename(columns={"Date": "Tahun"}).round(2), "Tabel1b_per_tahun")

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(DATA["W"].index, DATA["W"].y, lw=0.9, color="#1f4e79")
ax[0].set_ylabel("Kasus DBD / minggu"); ax[0].set_title("Gambar 1. Kasus DBD mingguan, Jakarta Timur 2017–2025")
ax[1].plot(DATA["W"].index, DATA["W"].prcp, lw=0.7, color="#3a7d44", label="Curah hujan (mm/minggu)")
ax2 = ax[1].twinx(); ax2.plot(DATA["W"].index, DATA["W"].rh, lw=0.7, color="#b5651d", label="RH (%)")
ax[1].set_ylabel("Hujan (mm)"); ax2.set_ylabel("RH (%)"); ax[1].legend(loc="upper left"); ax2.legend(loc="upper right")
save_fig(fig, "Gambar1_deret_waktu")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
prof = DATA["W"].groupby("woy").y.agg(["mean", "std"])
ax[0].plot(prof.index, prof["mean"], color="#1f4e79"); ax[0].fill_between(prof.index, prof["mean"] - prof["std"],
           prof["mean"] + prof["std"], alpha=0.2, color="#1f4e79")
ax[0].set_xlabel("Minggu ke- (ISO)"); ax[0].set_ylabel("Rata-rata kasus"); ax[0].set_title("Profil mingguan (±1 sd)")
profm = DATA["M"].groupby("moy").y.mean()
ax[1].bar(profm.index, profm.values, color="#1f4e79"); ax[1].set_xticks(range(1, 13))
ax[1].set_xlabel("Bulan"); ax[1].set_title("Profil bulanan")
fig.suptitle("Gambar 2. Pola musiman kasus DBD", y=1.02)
save_fig(fig, "Gambar2_profil_musiman")

# Korelasi lag iklim (deskriptif, pendukung desain)
W = DATA["W"]
lagcor = pd.DataFrame({v: [W.y.corr(W[v].shift(k), method="spearman") for k in range(0, 17)] for v in ["prcp", "rh", "temp"]})
lagcor.index.name = "lag_minggu"
save_tab(lagcor.reset_index().round(3), "Tabel1c_korelasi_lag_iklim")

# %% [markdown]
# ## Tahap 4 — Fungsi skor probabilistik
#
# Setiap ramalan direpresentasikan sebagai pmf pada grid 0..G. Dari pmf dihitung: skor log (utama), PI 50%/90% (ekor sama), cakupan, lebar, PIT teracak, CRPS diskret (RPS), rerata dan median.

# %%
LOG_FLOOR = 1e-12

def nb_logpmf_grid(y, mu, alpha):
    """y: (G,), mu/alpha: (K,) -> (K,G) log pmf NB2."""
    mu = np.maximum(np.asarray(mu, float), 1e-8)[:, None]
    r = 1.0 / np.maximum(np.asarray(alpha, float), 1e-8)[:, None]
    y = np.asarray(y, float)[None, :]
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))

def grid_upper(mu, alpha):
    mu = np.asarray(mu, float); alpha = np.asarray(alpha, float)
    r = 1 / np.maximum(alpha, 1e-8); p = r / (r + mu)
    return int(min(60000, max(50, np.nanmax(stats.nbinom.ppf(1 - 1e-9, r, p)) + 5)))

def mixture_pmf(mu, alpha, w=None, y_obs=None):
    mu = np.atleast_1d(np.asarray(mu, float)); alpha = np.broadcast_to(np.atleast_1d(alpha), mu.shape).astype(float)
    w = np.full(mu.shape, 1 / mu.size) if w is None else np.asarray(w, float) / np.sum(w)
    G = grid_upper(mu, alpha)
    if y_obs is not None:
        G = max(G, int(y_obs) + 5)
    grid = np.arange(G + 1)
    pmf = (w[:, None] * np.exp(nb_logpmf_grid(grid, mu, alpha))).sum(0)
    return pmf / pmf.sum()

def compress_mu(mu_paths, n_comp):
    """Ringkas B nilai μ menjadi n_comp rerata-kelompok kuantil (bobot sama)."""
    mu_s = np.sort(mu_paths)
    if mu_s.size <= n_comp:
        return mu_s
    return np.array([c.mean() for c in np.array_split(mu_s, n_comp)])

def score_pmf(pmf, y, rng, thrs=None):
    y = int(y)
    if y >= pmf.size:
        pmf = np.concatenate([pmf, np.full(y - pmf.size + 1, 0.0)])
    cdf = np.cumsum(pmf); cdf[-1] = 1.0
    q = lambda a: int(np.searchsorted(cdf, a - 1e-12))
    lo50, hi50, lo90, hi90 = q(0.25), q(0.75), q(0.05), q(0.95)
    py = pmf[y]
    Fm1 = cdf[y - 1] if y > 0 else 0.0
    grid = np.arange(pmf.size)
    return dict(
        logs=float(np.log(max(py, LOG_FLOOR))), floor_hit=bool(py < LOG_FLOOR),
        cov50=int(lo50 <= y <= hi50), cov90=int(lo90 <= y <= hi90),
        w50=hi50 - lo50, w90=hi90 - lo90, lo90=lo90, hi90=hi90,
        tailmiss=int(y > hi90), pit=float(Fm1 + rng.uniform() * py),
        crps=float(np.sum((cdf - (grid >= y)) ** 2)),
        mean=float(np.sum(grid * pmf)), median=q(0.5),
        **({f"p_exc{int(round(100 * qq))}": float(1 - cdf[min(int(np.floor(th)), cdf.size - 1)])
            for qq, th in thrs.items()} if thrs else {}),
    )

def nb_mom_alpha(y, mu):
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-6)
    a = np.mean(((y - mu) ** 2 - mu) / mu ** 2)
    return float(np.clip(a, 1e-4, 5.0))

# Uji sederhana fungsi skor
_rng = np.random.default_rng(0)
_p = mixture_pmf([50.0], [0.1])
print("cek pmf:", round(_p.sum(), 6), "| skor y=50:", {k: round(v, 3) if isinstance(v, float) else v
      for k, v in score_pmf(_p, 50, _rng).items()})

# %% [markdown]
# ## Tahap 5 — Fitur dan model
#
# **Aturan waktu (anti-kebocoran)** pada titik terbit *t*:
# - Lag hitungan: Y_t, Y_{t−1}, … (lag relatif terhadap target h=1), ditransformasi log(1+y).
# - Harmonik musim dihitung untuk periode target (diketahui dari kalender, tidak bocor).
# - Iklim: nilai periode t−1 (lag-1 terhadap titik terbit, setara Sesay).
# - Standardisasi harmonik & iklim memakai rerata/sd jendela latih saja.

# %%
class Data:
    def __init__(self, d, R, K=1):
        self.d, self.R, self.K = d, R, K
        self.y = d.y.values.astype(float); self.T = len(self.y)
        self.dates = d.index
        frac = d.frac.values
        self.season = np.column_stack([f(2 * np.pi * k * frac) for k in range(1, K + 1) for f in (np.sin, np.cos)])
        self.clim = d[["prcp", "temp", "rh"]].values.astype(float)
        self.lags = R["lags"]; self.maxlag = max(self.lags)

    def ar_log(self, t):          # log(1+Y_{t+1-l}) untuk l di lags
        return np.log1p(self.y[[t + 1 - l for l in self.lags]])

    def ar_raw(self, t):
        return self.y[[t + 1 - l for l in self.lags]]

    def clim_lag(self, t, lag=1):
        return self.clim[t - lag]

    def first_valid(self):
        return max(self.maxlag - 1, 1, self.R["W"] - 1)

    def thr(self, t, q):
        return float(np.quantile(self.y[: t + 1], q))


class Standardizer:
    def fit(self, X):
        self.m = X.mean(0); self.s = X.std(0); self.s[self.s < 1e-8] = 1.0; return self
    def __call__(self, X):
        return (X - self.m) / self.s


# ---------------- Model referensi ----------------
class ClimatologyNB:
    """R1: μ = rerata kasus pada periode-tahun yang sama (±1) di data latih; α metode momen."""
    name = "Klimatologi-NB"
    def __init__(self, D): self.D = D
    def fit(self, t0):
        D = self.D; idx = np.arange(t0 + 1); woy = D.d.woy.values
        nper = 53 if D.R["label"] == "mingguan" else 12
        self.tab = {}
        for w in np.unique(woy):
            if nper == 53:
                near = np.isin(woy[idx], [((w - 2) % 53) + 1, w, (w % 53) + 1])
            else:
                near = woy[idx] == w
            self.tab[w] = D.y[idx][near].mean() if near.any() else D.y[idx].mean()
        mu_in = np.array([self.tab[w] for w in woy[idx]])
        self.alpha = nb_mom_alpha(D.y[idx], mu_in)
    def predict(self, t, h):
        w = self.D.d.woy.values[t + h]
        return np.array([self.tab.get(w, self.D.y[: t + 1].mean())]), np.array([self.alpha])


class PersistenceNB:
    """R2: μ = Y_t; α_h metode momen dari pasangan (Y_s, Y_{s+h}) di data latih."""
    name = "Persistensi-NB"
    def __init__(self, D): self.D = D
    def fit(self, t0):
        y = self.D.y[: t0 + 1]
        self.alpha = {h: nb_mom_alpha(y[h:], np.maximum(y[:-h], 0.5)) for h in range(1, self.D.R["H"] + 1)}
    def predict(self, t, h):
        return np.array([max(self.D.y[t], 0.5)]), np.array([self.alpha[h]])


# ---------------- NB-GLM (strategi langsung) ----------------
class NBGLM:
    def __init__(self, D, climate=False, distlag=False, anom=False, win=None, tag=""):
        self.D, self.climate, self.distlag, self.anom, self.win = D, climate or anom, distlag, anom, win
        self.name = ("NB-GLM" + ("+Iklim" if climate else "") + ("(lag 4-12)" if distlag else "")
                     + ("+AnomIklim" if anom else "") + tag)

    def _select_anom(self, t0):
        """P8: anomali iklim (dikurangi rerata minggu-ke-tahun data latih); lag 2–12 dipilih di data latih saja."""
        D = self.D; woy = D.d.woy.values; idx = np.arange(t0 + 1)
        mean_w = pd.DataFrame(D.clim[idx]).groupby(woy[idx]).mean()
        mw = mean_w.reindex(np.unique(woy)).ffill().bfill()
        self.anom_arr = D.clim - mw.loc[woy].values
        self.Lsel = []
        for v in (0, 2):                                   # hujan, RH
            best = (2, 0.0)
            for L in range(2, 13):
                ts = np.arange(max(L, 1), t0)              # target t+1 <= t0
                c = stats.spearmanr(self.anom_arr[ts + 1 - L, v], D.y[ts + 1]).correlation
                if np.isfinite(c) and abs(c) > abs(best[1]):
                    best = (L, c)
            self.Lsel.append(best[0])

    def _clim_feat(self, t):
        D = self.D
        if self.anom:
            return np.array([self.anom_arr[t + 1 - self.Lsel[0], 0], self.anom_arr[t + 1 - self.Lsel[1], 2]])
        if self.distlag:   # rerata iklim minggu t-11..t-3 (lag 4–12 relatif target h=1) -> hujan & RH saja
            return D.clim[t - 11: t - 2][:, [0, 2]].mean(0)
        return D.clim_lag(t, 1)

    def _row(self, t, h):
        D = self.D
        parts = [D.season[t + h], D.ar_log(t)]
        if self.climate:
            parts.append(self._clim_feat(t))
        return np.concatenate(parts)

    def _first(self):
        return max(self.D.first_valid(), 12 if self.distlag else 1)

    def fit(self, t0):
        D = self.D; self.models = {}
        ns = D.season.shape[1]
        if self.anom:
            self._select_anom(t0)
        for h in range(1, D.R["H"] + 1):
            ts = np.arange(self._first(), t0 - h + 1)
            if self.win:
                ts = ts[-self.win:]                         # P8: jendela bergulir
            X = np.array([self._row(t, h) for t in ts]); y = D.y[ts + h]
            nclim = 2 if (self.distlag or self.anom) else 3
            sc_cols = list(range(ns)) + (list(range(X.shape[1] - nclim, X.shape[1])) if self.climate else [])
            st = Standardizer().fit(X[:, sc_cols]); X[:, sc_cols] = st(X[:, sc_cols])
            Xc = sm.add_constant(X, has_constant="add")
            res = None
            try:
                start = np.append(sm.GLM(y, Xc, family=sm.families.Poisson()).fit().params, 0.1)
                res = NegativeBinomial(y, Xc, loglike_method="nb2").fit(start_params=start, disp=0, maxiter=500, method="bfgs")
                beta, alpha = res.params[:-1], float(res.params[-1])
                if not np.all(np.isfinite(beta)) or alpha <= 0:
                    raise ValueError
            except Exception:
                pois = sm.GLM(y, Xc, family=sm.families.Poisson()).fit()
                alpha = nb_mom_alpha(y, pois.mu)
                beta = sm.GLM(y, Xc, family=sm.families.NegativeBinomial(alpha=alpha)).fit().params
            self.models[h] = (beta, max(alpha, 1e-4), st, sc_cols)

    def predict(self, t, h):
        beta, alpha, st, sc_cols = self.models[h]
        x = self._row(t, h)[None, :]; x[:, sc_cols] = st(x[:, sc_cols])
        mu = float(np.exp(np.clip(np.concatenate([[1.0], x[0]]) @ beta, -20, 15)))
        return np.array([mu]), np.array([alpha])


# ---------------- INGARCH-NB ----------------
class INGARCH:
    """log μ_t = b0 + harmonik_t + b3·log(1+Y_{t-1}) + b4·log(1+μ_{t-1}); NB2. MLE L-BFGS-B."""
    def __init__(self, D, B=2000, n_comp=200, climate=False, win=None, tag=""):
        self.D, self.B, self.n_comp, self.climate, self.win = D, B, n_comp, climate, win
        self.name = "INGARCH-NB" + ("+Iklim" if climate else "") + tag

    def _eta_exo(self, b, t, issue=None):
        D = self.D; ns = D.season.shape[1]
        e = b[0] + D.season[t] @ b[1:1 + ns]
        if self.climate:
            ci = max(t - 2, 0) if issue is None else min(t - 2, issue - 1)   # v2: iklim > t_terbit-1 dibawa maju (tanpa bocor)
            e += self.cst(D.clim[ci][None, :])[0] @ b[3 + ns:6 + ns]
        return e

    def _filter(self, b, upto):
        D = self.D; ns = D.season.shape[1]; b3, b4 = b[1 + ns], b[2 + ns]
        mu = np.empty(upto + 1); mu[0] = self.mu0
        y = D.y
        for t in range(1, upto + 1):
            mu[t] = math.exp(min(self._eta_exo(b, t) + b3 * math.log1p(y[t - 1]) + b4 * math.log1p(mu[t - 1]), 15.0))
        return mu

    def fit(self, t0):
        D = self.D; ns = D.season.shape[1]; y = D.y[: t0 + 1]
        self.mu0 = float(y.mean())
        if self.climate:
            self.cst = Standardizer().fit(D.clim[: t0 + 1])
        nc = 3 if self.climate else 0
        def nll(p):
            b, la = p[:-1], p[-1]
            if b[1 + ns] + b[2 + ns] >= 0.999:
                return 1e10
            mu = self._filter(b, t0)[1:]
            r = math.exp(-la)
            ll = (special.gammaln(y[1:] + r) - special.gammaln(r) - special.gammaln(y[1:] + 1)
                  + r * np.log(r / (r + mu)) + y[1:] * np.log(mu / (r + mu)))
            return -(ll[-self.win:] if self.win else ll).sum()   # P8: jendela bergulir
        bounds = [(-10, 10)] + [(-3, 3)] * ns + [(0.0, 0.99), (0.0, 0.99)] + [(-2, 2)] * nc + [(-9, 2)]
        best = None
        for b3, b4 in [(0.6, 0.3), (0.3, 0.6), (0.9, 0.05)]:
            x0 = np.r_[np.log(self.mu0) * (1 - b3 - b4), np.zeros(ns), b3, b4, np.zeros(nc), np.log(0.05)]
            try:
                r = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
                if best is None or r.fun < best.fun:
                    best = r
            except Exception:
                pass
        self.p = best.x; self.b = best.x[:-1]; self.alpha = float(np.exp(best.x[-1])); self.conv = bool(best.success)
        self.cache = {}

    def predict_all(self, t, H, rng):
        """Prediktif untuk h=1..H dari titik terbit t (parameter tetap sejak refit terakhir)."""
        D = self.D; ns = D.season.shape[1]; b = self.b; b3, b4 = b[1 + ns], b[2 + ns]
        mu = self._filter(b, t)
        out = {}
        Hm = min(H, D.T - 1 - t)
        if Hm < 1:
            return out
        mu1 = math.exp(min(self._eta_exo(b, t + 1, t) + b3 * math.log1p(D.y[t]) + b4 * math.log1p(mu[t]), 15.0))
        out[1] = (np.array([mu1]), np.array([self.alpha]))
        r = 1 / self.alpha
        mu_prev = np.full(self.B, mu1)
        for h in range(2, Hm + 1):
            ysim = rng.negative_binomial(r, r / (r + mu_prev))
            mu_new = np.exp(np.minimum(self._eta_exo(b, t + h, t) + b3 * np.log1p(ysim) + b4 * np.log1p(mu_prev), 15.0))
            out[h] = (compress_mu(mu_new, self.n_comp), np.array([self.alpha]))
            mu_prev = mu_new
        return out


# ---------------- Renewal-NB ----------------
class Renewal:
    """μ_t = R_t · Σ_s w_s Y_{t-s},  log R_t = γ0 + harmonik_t (+ δ·iklim_{t-2}); NB2."""
    def __init__(self, D, kernel, B=2000, n_comp=200, climate=False, tag=""):
        self.D, self.w, self.B, self.n_comp, self.climate = D, np.asarray(kernel, float), B, n_comp, climate
        self.S = len(self.w)
        self.name = "Renewal-NB" + ("+Iklim" if climate else "") + tag

    def _logR(self, g, t, clim_row=None):
        D = self.D; ns = D.season.shape[1]
        e = g[0] + D.season[t] @ g[1:1 + ns]
        if self.climate:
            e = e + clim_row @ g[1 + ns:4 + ns]
        return e

    def fit(self, t0):
        D = self.D; ns = D.season.shape[1]; S = self.S
        ts = np.arange(max(S, 2), t0 + 1)
        Lam = np.array([self.w @ D.y[t - S:t][::-1] for t in ts])
        if self.climate:
            self.cst = Standardizer().fit(D.clim[: t0 + 1])
            C = self.cst(D.clim[ts - 2])
        y = D.y[ts]; seas = D.season[ts]
        def nll(p):
            g, la = p[:-1], p[-1]
            lr = g[0] + seas @ g[1:1 + ns] + (C @ g[1 + ns:4 + ns] if self.climate else 0)
            mu = np.maximum(np.exp(np.clip(lr, -10, 5)) * Lam, 0.1)
            r = math.exp(-la)
            return -(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                     + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))).sum()
        nc = 3 if self.climate else 0
        bounds = [(-5, 5)] + [(-2, 2)] * ns + [(-2, 2)] * nc + [(-9, 2)]
        x0 = np.r_[0.0, np.zeros(ns + nc), np.log(0.05)]
        r = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=1000))
        self.g = r.x[:-1]; self.alpha = float(np.exp(r.x[-1])); self.conv = bool(r.success)

    def predict_all(self, t, H, rng):
        D = self.D; S = self.S; out = {}
        Hm = min(H, D.T - 1 - t)
        if Hm < 1:
            return out
        r = 1 / self.alpha
        hist = np.tile(D.y[t - S + 1: t + 1][::-1], (self.B, 1))   # kolom 0 = Y_t (terbaru)
        for h in range(1, Hm + 1):
            crow = None
            if self.climate:
                crow = self.cst(D.clim[min(t + h - 2, t - 1)][None, :])[0]   # iklim > t-1 tidak dipakai: dibawa maju
            Rt = math.exp(np.clip(self._logR(self.g, t + h, crow), -10, 5))
            mu = np.maximum(Rt * (hist @ self.w), 0.1)
            if h == 1:
                out[1] = (np.array([mu[0]]), np.array([self.alpha]))
            else:
                out[h] = (compress_mu(mu, self.n_comp), np.array([self.alpha]))
            ysim = rng.negative_binomial(r, r / (r + mu))
            hist = np.column_stack([ysim, hist[:, :-1]])
        return out


class RenewalEst(Renewal):
    """P1: kernel geometrik w_s ∝ ρ^(s-1), s=1..S, dengan ρ diestimasi MLE bersama γ, α di tiap fold latih."""
    def __init__(self, D, S=6, B=2000, n_comp=200, climate=False, tag=""):
        super().__init__(D, geom_kernel(0.5, S), B, n_comp, climate, tag="")
        self.name = "Renewal-NB(ρ)" + ("+Iklim" if climate else "") + tag

    def fit(self, t0):
        D = self.D; ns = D.season.shape[1]; S = self.S
        ts = np.arange(max(S, 2), t0 + 1)
        Ylag = np.array([D.y[t - S:t][::-1] for t in ts])          # kolom 0 = Y_{t-1}
        if self.climate:
            self.cst = Standardizer().fit(D.clim[: t0 + 1])
            C = self.cst(D.clim[ts - 2])
        y = D.y[ts]; seas = D.season[ts]; nc = 3 if self.climate else 0
        def nll(p):
            g, lrho, la = p[:-2], p[-2], p[-1]
            w = geom_kernel(1 / (1 + math.exp(-lrho)), S)
            lr = g[0] + seas @ g[1:1 + ns] + (C @ g[1 + ns:4 + ns] if self.climate else 0)
            mu = np.maximum(np.exp(np.clip(lr, -10, 5)) * (Ylag @ w), 0.1)
            r = math.exp(-la)
            return -(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                     + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))).sum()
        bounds = [(-5, 5)] + [(-2, 2)] * ns + [(-2, 2)] * nc + [(-6, 6), (-9, 2)]
        best = None
        for lr0 in (-1.0, 0.0, 1.0):
            r = optimize.minimize(nll, np.r_[0.0, np.zeros(ns + nc), lr0, np.log(0.05)], method="L-BFGS-B",
                                  bounds=bounds, options=dict(maxiter=1000))
            if best is None or r.fun < best.fun:
                best = r
        self.g = best.x[:-2]; self.rho = float(1 / (1 + math.exp(-best.x[-2])))
        self.w = geom_kernel(self.rho, S); self.alpha = float(np.exp(best.x[-1])); self.conv = bool(best.success)


# ---------------- RNN-NB (BiLSTM / LSTM / GRU) ----------------
class RNNNet(nn.Module):
    def __init__(self, cell, bidir, hidden, d_aux, n_ar, H, dense=64, drop=0.2, amin=1e-4, amax=2.0):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.cell, self.bidir = cell, bidir
        self.rnn = rnn_cls(1, hidden, num_layers=2, batch_first=True, bidirectional=bidir)
        emb = hidden * (2 if bidir else 1)
        self.dense = nn.Sequential(nn.Linear(emb, dense), nn.ReLU(), nn.Dropout(drop))
        self.head_mu = nn.Linear(dense + d_aux, H)
        self.head_a = nn.Linear(dense + d_aux, H)
        self.ar = nn.Linear(n_ar, H, bias=False)    # skip AR (lag hitungan mentah/skala) -> rerata
        nn.init.zeros_(self.ar.weight)
        self.amin, self.amax = amin, amax

    def forward(self, xseq, aux, arx):
        _, hN = self.rnn(xseq)
        if self.cell == "lstm":
            hN = hN[0]
        e = torch.cat([hN[-2], hN[-1]], 1) if self.bidir else hN[-1]
        z = torch.cat([self.dense(e), aux], 1)
        mu = nn.functional.softplus(self.head_mu(z) + self.ar(arx)) + 1e-4
        alpha = self.amin + (self.amax - self.amin) * torch.sigmoid(self.head_a(z))
        return mu, alpha


def nb_nll_torch(y, mu, alpha, mask):
    r = 1 / alpha
    ll = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
          + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu)))
    return -(ll * mask).sum() / mask.sum().clamp(min=1)


class RNNNB:
    """Ensembel M benih, kepala NB multi-horizon, skip AR, kalibrasi isotonik PIT (dari ekor validasi)."""
    def __init__(self, D, cell="lstm", bidir=False, hidden=32, W=None, climate=True, cfg=CFG, tag=""):
        self.D, self.cell, self.bidir, self.hidden, self.climate, self.cfg = D, cell, bidir, hidden, climate, cfg
        self.Wn = W or D.R["W"]
        base = ("BiLSTM" if bidir else cell.upper()) + "-NB"
        self.name = base + tag
        self.H = D.R["H"]

    # ----- bangun input untuk titik terbit t -----
    def _inputs(self, ts):
        D = self.D
        seq = np.stack([np.log1p(D.y[t - self.Wn + 1: t + 1]) for t in ts])
        aux = [D.season[ts + 1], np.stack([D.ar_log(t) for t in ts])]
        if self.climate:
            aux.append(D.clim[ts - 1])
        aux = np.concatenate(aux, 1)
        arx = np.stack([D.ar_raw(t) for t in ts]) / self.yscale
        return seq, aux, arx

    def _tensors(self, ts):
        seq, aux, arx = self._inputs(ts)
        seq = (seq - self.seq_m) / self.seq_s
        aux = self.aux_st(aux)
        f = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
        return f(seq[:, :, None]), f(aux), f(arx)

    def fit(self, t0):
        D, cfg, H = self.D, self.cfg, self.H
        start = max(D.first_valid(), self.Wn - 1, 1)
        ts = np.arange(start, t0)                    # target t+1 <= t0
        self.yscale = float(D.y[: t0 + 1].mean())
        ly = np.log1p(D.y[: t0 + 1]); self.seq_m, self.seq_s = ly.mean(), ly.std() + 1e-8
        _, aux_raw, _ = self._inputs(ts)
        self.aux_st = Standardizer().fit(aux_raw)
        Y = np.full((len(ts), H), 0.0); Mk = np.zeros((len(ts), H))
        for j, h in enumerate(range(1, H + 1)):
            ok = ts + h <= t0; Y[ok, j] = D.y[ts[ok] + h]; Mk[ok, j] = 1
        nval = max(int(round(cfg["VAL_FRAC"] * len(ts))), H + 2)
        tr, va = np.arange(len(ts) - nval), np.arange(len(ts) - nval, len(ts))
        Xs, Xa, Xr = self._tensors(ts)
        Yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE); Mt = torch.tensor(Mk, dtype=torch.float32, device=DEVICE)
        self.nets, self.train_info = [], []
        for m in range(cfg["M_SEEDS"]):
            seed = cfg["SEED"] + 1009 * m
            torch.manual_seed(seed); g = np.random.default_rng(seed)
            net = RNNNet(self.cell, self.bidir, self.hidden, Xa.shape[1], Xr.shape[1], H).to(DEVICE)
            opt = torch.optim.Adam(net.parameters(), lr=cfg["LR"])
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=cfg["LR_PATIENCE"])
            best, best_state, bad, ep_used = np.inf, None, 0, 0
            for ep in range(cfg["MAX_EPOCHS"]):
                net.train(); perm = g.permutation(tr)
                for i in range(0, len(perm), cfg["BATCH"]):
                    b = perm[i:i + cfg["BATCH"]]
                    mu, al = net(Xs[b], Xa[b], Xr[b])
                    loss = nb_nll_torch(Yt[b], mu * self.yscale, al, Mt[b])
                    l2 = 1e-4 * sum((p ** 2).sum() for n_, p in net.dense.named_parameters() if "weight" in n_)
                    opt.zero_grad(); (loss + l2).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                net.eval()
                with torch.no_grad():
                    mu, al = net(Xs[va], Xa[va], Xr[va])
                    vl = nb_nll_torch(Yt[va], mu * self.yscale, al, Mt[va]).item()
                sched.step(vl); ep_used = ep + 1
                if vl < best - 1e-6:
                    best, bad = vl, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= cfg["PATIENCE"]:
                        break
            net.load_state_dict(best_state); net.eval()
            self.nets.append(net); self.train_info.append(dict(seed=seed, epochs=ep_used, val_nll=best))
        # ----- kalibrasi isotonik (hanya data jendela latih: ekor validasi) -----
        self.calib = {}
        rng = np.random.default_rng(cfg["SEED"] + t0)
        mus, als = self._ens(ts[va])
        for j, h in enumerate(range(1, H + 1)):
            ok = Mk[va, j] == 1
            u = []
            for i in np.where(ok)[0]:
                pmf = mixture_pmf(mus[:, i, j], als[:, i, j], y_obs=Y[va][i, j])
                yv = int(Y[va][i, j]); F = np.cumsum(pmf)
                u.append((F[yv - 1] if yv > 0 else 0) + rng.uniform() * pmf[yv])
            u = np.sort(np.array(u))
            if len(u) >= 8:
                xs = np.r_[0.0, u, 1.0]; ys = np.r_[0.0, np.arange(1, len(u) + 1) / (len(u) + 1), 1.0]
                wts = np.r_[100.0, np.ones(len(u)), 100.0]
                self.calib[h] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(xs, ys, sample_weight=wts)

    def _ens(self, ts):
        Xs, Xa, Xr = self._tensors(np.atleast_1d(ts))
        mus, als = [], []
        with torch.no_grad():
            for net in self.nets:
                mu, al = net(Xs, Xa, Xr)
                mus.append(mu.cpu().numpy() * self.yscale); als.append(al.cpu().numpy())
        return np.array(mus), np.array(als)      # (M, n, H)

    def predict_all(self, t, H, rng=None):
        mus, als = self._ens([t])
        return {h: (mus[:, 0, h - 1], als[:, 0, h - 1]) for h in range(1, min(H, self.D.T - 1 - t) + 1)}

    def calibrate_pmf(self, pmf, h):
        iso = self.calib.get(h)
        if iso is None:
            return pmf
        F = np.cumsum(pmf); F[-1] = 1.0
        G = (1 - self.cfg["CALIB_EPS"]) * iso.predict(F) + self.cfg["CALIB_EPS"] * F
        G = np.maximum.accumulate(G); G[-1] = 1.0
        p = np.diff(np.r_[0.0, G])
        return np.maximum(p, 0) / p.sum()


def rnn_param_count(cell, bidir, hidden):
    return sum(p.numel() for p in RNNNet(cell, bidir, hidden, 10, 5, 4).rnn.parameters())

print("Parameter rekuren (hidden=32): BiLSTM", rnn_param_count("lstm", True, 32), "| LSTM", rnn_param_count("lstm", False, 32),
      "| GRU", rnn_param_count("gru", False, 32))

# %% [markdown]
# ## Tahap 6 — Backtest rolling-origin (jendela mengembang) dengan checkpoint
#
# Setiap model dilatih ulang tiap `refit_every` periode. Pada setiap titik terbit *t* (mulai `min_train`−1), model meramal h = 1..H. Semua skor dihitung langsung dan disimpan per titik terbit–target. Jejak audit (tanggal terbit, tanggal target, origin refit) disimpan.

# %%
ALT_SUFFIX = " (mentah)" if CFG["RNN_ISO_MAIN"] else " (isotonik)"

COMPS = {}   # (res_key, nama_model) -> {(h, issue): (mu float32, alpha float32)}

def run_backtest(model, D, res_key, tag="", log_every=25, refit_every=None):
    """Kembalikan DataFrame skor per (issue, target). Model RNN menghasilkan dua baris: utama & varian kalibrasi."""
    ck = os.path.join(OUTDIR, "ckpt", f"{res_key}_{model.name}{tag}.pkl".replace("/", "_").replace(" ", ""))
    state = pickle.load(open(ck, "rb")) if os.path.exists(ck) else dict(recs=[], done=-1, finished=False, fitlog=[], comps={})
    if state["finished"]:
        print(f"[lewati] {model.name}{tag} sudah selesai ({len(state['recs'])} baris)")
        COMPS[(res_key, model.name + tag)] = state["comps"]
        return pd.DataFrame(state["recs"])
    refit_every = refit_every or D.R["refit_every"]
    R, H = D.R, D.R["H"]
    first = R["min_train"] - 1
    issues = [t for t in range(first, D.T - 1) if t > state["done"]]
    rng = np.random.default_rng(CFG["SEED"] + 7)
    is_rnn = isinstance(model, RNNNB)
    t_start = time.time(); need_fit = True; last_fit = None
    for k, t in enumerate(issues):
        if need_fit or (t - first) % refit_every == 0:
            tf = time.time(); model.fit(t); last_fit = t; need_fit = False
            state["fitlog"].append(dict(refit_origin=t, sec=round(time.time() - tf, 2),
                                        conv=getattr(model, "conv", None),
                                        epochs=[i["epochs"] for i in getattr(model, "train_info", [])] if is_rnn else None))
        rng_t = np.random.default_rng(CFG["SEED"] * 1000 + t)
        if hasattr(model, "predict_all"):
            preds = model.predict_all(t, H, rng_t)
        else:
            preds = {h: model.predict(t, h) for h in range(1, min(H, D.T - 1 - t) + 1)}
        thr = D.thr(t, CFG["OUTBREAK_Q"])
        thrs = {qq: D.thr(t, qq) for qq in CFG["THR_QS"]}
        for h, (mu, al) in preds.items():
            y = D.y[t + h]
            state["comps"][(h, t)] = (np.asarray(mu, np.float32), np.asarray(al, np.float32))
            pmf = mixture_pmf(mu, al, y_obs=y)
            variants = [(model.name + tag, pmf)]
            if is_rnn:
                iso = model.calibrate_pmf(pmf, h)
                variants = ([(model.name + tag, iso), (model.name + tag + ALT_SUFFIX, pmf)] if CFG["RNN_ISO_MAIN"]
                            else [(model.name + tag, pmf), (model.name + tag + ALT_SUFFIX, iso)])
            for nm, p in variants:
                sc = score_pmf(p, y, np.random.default_rng(CFG["SEED"] + 31 * t + h), thrs)
                sc.update(model=nm, h=h, issue=t, target=t + h, issue_date=D.dates[t], target_date=D.dates[t + h],
                          y=int(y), thr=thr, refit_origin=last_fit, target_moy=int(D.d.moy.values[t + h]),
                          **{f"thr{int(round(100 * qq))}": v for qq, v in thrs.items()})
                state["recs"].append(sc)
        state["done"] = t
        if is_rnn or (k % log_every == 0):
            pickle.dump(state, open(ck, "wb"))
        if k % log_every == 0:
            el = time.time() - t_start
            print(f"  {model.name}{tag} [{res_key}] issue {k + 1}/{len(issues)} | {el / 60:.1f} mnt | "
                  f"perkiraan sisa {el / (k + 1) * (len(issues) - k - 1) / 60:.1f} mnt")
    state["finished"] = True
    pickle.dump(state, open(ck, "wb"))
    COMPS[(res_key, model.name + tag)] = state["comps"]
    pd.DataFrame(state["fitlog"]).to_csv(os.path.join(OUTDIR, "audit", f"fitlog_{res_key}_{model.name}{tag}.csv".replace(" ", "")), index=False)
    print(f"[selesai] {model.name}{tag}: {len(state['recs'])} baris, {(time.time() - t_start) / 60:.1f} mnt")
    return pd.DataFrame(state["recs"])


def build_models(D, res_key):
    R = D.R
    return [
        ClimatologyNB(D), PersistenceNB(D),
        NBGLM(D), NBGLM(D, climate=True),
        INGARCH(D, B=CFG["B_SIM"], n_comp=CFG["N_COMP"]),
        INGARCH(D, B=CFG["B_SIM"], n_comp=CFG["N_COMP"], climate=True),                    # P2
        RenewalEst(D, S=(6 if R["label"] == "mingguan" else 3), B=CFG["B_SIM"], n_comp=CFG["N_COMP"]),                # P1
        RenewalEst(D, S=(6 if R["label"] == "mingguan" else 3), B=CFG["B_SIM"], n_comp=CFG["N_COMP"], climate=True),  # P1
        Renewal(D, R["kernel"], B=CFG["B_SIM"], n_comp=CFG["N_COMP"], tag="[gamma v1]"),     # pembanding v1
        RNNNB(D, "gru", False),       # termurah dulu
        RNNNB(D, "lstm", False),
        RNNNB(D, "lstm", True),
    ]


def run_arm(res_key, K=1):
    D = Data(DATA[res_key], RES[res_key], K=K)
    print(f"\n######## Lengan {RES[res_key]['label']}: T={D.T}, titik terbit pertama={D.dates[RES[res_key]['min_train'] - 1].date()}")
    out = []
    for m in build_models(D, res_key):
        out.append(run_backtest(m, D, res_key))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(os.path.join(OUTDIR, f"skor_per_ramalan_{res_key}.csv"), index=False)
    df[["model", "h", "issue_date", "target_date", "refit_origin"]].to_csv(
        os.path.join(OUTDIR, "audit", f"audit_issue_target_{res_key}.csv"), index=False)
    return D, df

# %% [markdown]
# ## Tahap 7 — Fungsi evaluasi (Tabel 2–7, Gambar 3–13, Lampiran S1–S6)

# %%
MAIN_W = ["INGARCH-NB", "INGARCH-NB+Iklim", "BiLSTM-NB", "LSTM-NB", "GRU-NB", "Renewal-NB(ρ)", "Renewal-NB(ρ)+Iklim",
          "NB-GLM", "NB-GLM+Iklim", "ENS-Rata", "ENS-INGARCH+GRU", "ENS-EM"]
ENS_MEMBERS = ["INGARCH-NB", "NB-GLM", "Renewal-NB(ρ)", "GRU-NB", "LSTM-NB", "BiLSTM-NB"]
REF = ["Klimatologi-NB", "Persistensi-NB"]
COLORS = {"INGARCH-NB": "#1f4e79", "BiLSTM-NB": "#c0392b", "LSTM-NB": "#e67e22", "GRU-NB": "#8e44ad",
          "Renewal-NB": "#27ae60", "Renewal-NB+Iklim": "#82c99a", "NB-GLM": "#7f8c8d", "NB-GLM+Iklim": "#bdc3c7",
          "Klimatologi-NB": "#000000", "Persistensi-NB": "#555555", "INGARCH-NB+Iklim": "#5b8dc9",
          "Renewal-NB(ρ)": "#27ae60", "Renewal-NB(ρ)+Iklim": "#82c99a", "ENS-Rata": "#d4ac0d",
          "ENS-INGARCH+GRU": "#16a085", "ENS-EM": "#e84393"}

def aligned(df, models):
    d = df[df.model.isin(models)]
    keys = d.groupby(["h", "issue", "target"]).model.nunique()
    keys = keys[keys == len(models)].reset_index()[["h", "issue", "target"]]
    return d.merge(keys, on=["h", "issue", "target"])

def summarize(d, by=("model", "h")):
    g = d.groupby(list(by))
    s = g.agg(n=("logs", "size"), mean_log=("logs", "mean"), crps=("crps", "mean"),
              cover50=("cov50", "mean"), cover90=("cov90", "mean"), width50=("w50", "median"),
              width90=("w90", "median"), tailmiss=("tailmiss", "mean"), mae_median=("median", lambda x: 0)).reset_index()
    s["mae_median"] = g.apply(lambda x: np.mean(np.abs(x["median"] - x["y"]))).values
    s["cover50"] *= 100; s["cover90"] *= 100; s["tailmiss"] *= 100
    return s

def table2(df, models, ref="Klimatologi-NB", name="Tabel2"):
    d = aligned(df, models + [ref])
    s = summarize(d)
    refm = s[s.model == ref].set_index("h").mean_log
    s["skill_vs_klim"] = s.apply(lambda r: r.mean_log - refm[r.h], axis=1)
    s = s.sort_values(["h", "mean_log"], ascending=[True, False]).round(3)
    save_tab(s, name)
    return s, d

def dm_test(ls1, ls2, h):
    """DM pada selisih skor log (positif = model 1 lebih baik). HAC Newey-West L=h-1 + koreksi HLN."""
    d = np.asarray(ls1) - np.asarray(ls2); n = len(d)
    if n < 5 or np.allclose(d, 0):
        return dict(n=n, mean_diff=float(np.mean(d)) if n else np.nan, dm=np.nan, p=np.nan)
    dbar = d.mean(); L = max(h - 1, 0)
    gam = [np.sum((d[j:] - dbar) * (d[:n - j] - dbar)) / n for j in range(L + 1)]
    var = gam[0] + 2 * sum((1 - j / (L + 1)) * gam[j] for j in range(1, L + 1))
    if var <= 0:
        var = gam[0]
    dm = dbar / math.sqrt(var / n)
    k = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * k
    p = 2 * stats.t.sf(abs(dm_hln), df=n - 1)
    return dict(n=n, mean_diff=float(dbar), dm=float(dm_hln), p=float(p))

def holm(p):
    p = np.asarray(p, float); m = np.sum(~np.isnan(p)); order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full_like(p, np.nan); run = 0
    for i, idx in enumerate(order):
        if np.isnan(p[idx]):
            continue
        run = max(run, min(1, (m - i) * p[idx])); adj[idx] = run
    return adj

def dm_all_pairs(df, models, name):
    rows = []
    for h in sorted(df.h.unique()):
        for m1, m2 in itertools.combinations(models, 2):
            d = aligned(df[df.h == h], [m1, m2])
            a = d[d.model == m1].sort_values("issue"); b = d[d.model == m2].sort_values("issue")
            r = dm_test(a.logs.values, b.logs.values, h); r.update(model1=m1, model2=m2, h=h); rows.append(r)
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("h").p.transform(lambda x: holm(x.values))
    out["lebih_baik"] = np.where(out.mean_diff > 0, out.model1, out.model2)
    out = out[["model1", "model2", "h", "n", "mean_diff", "dm", "p", "p_holm", "lebih_baik"]].round(4)
    save_tab(out, name, show=False)
    return out

def mcs_table(d, models, name, size=0.10):
    rows = []
    for h in sorted(d.h.unique()):
        dd = aligned(d[d.h == h], models)
        L = dd.pivot_table(index="issue", columns="model", values="logs").dropna()
        loss = -L
        try:
            mcs = MCS(loss, size=size, reps=CFG["MCS_REPS"], block_size=max(h, 2), method="R", seed=CFG["SEED"])
            mcs.compute()
            pv = mcs.pvalues.iloc[:, 0]
            for m in models:
                rows.append(dict(h=h, model=m, mcs_p=float(pv.get(m, np.nan)), masuk_MCS90=m in mcs.included))
        except Exception as e:
            print("MCS gagal h=", h, e)
    out = pd.DataFrame(rows).round(4)
    save_tab(out, name)
    return out

# ---------- Gambar ----------
def bar_metric(s, col, title, fname, ref_line=None, models=None):
    models = models or [m for m in s.model.unique()]
    hs = sorted(s.h.unique()); x = np.arange(len(hs)); w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 4))
    sub = s[s.model.isin(models)][col]
    base = (np.nanmin(sub) - 0.15) if col == "mean_log" else 0.0   # skor log negatif: batang tumbuh dari bawah
    for i, m in enumerate(models):
        v = np.array([s[(s.model == m) & (s.h == h)][col].values[0] if len(s[(s.model == m) & (s.h == h)]) else np.nan for h in hs])
        ax.bar(x + i * w - 0.4 + w / 2, v - base, w, bottom=base, label=m, color=COLORS.get(m.replace(ALT_SUFFIX, ""), None))
    if ref_line is not None:
        ax.axhline(ref_line, ls="--", color="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"h={h}" for h in hs]); ax.set_title(title)
    if col == "mean_log":
        ax.set_ylim(base, np.nanmax(sub) + 0.1); ax.set_ylabel("Skor log rata-rata (lebih tinggi lebih baik)")
    ax.legend(ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.12), loc="upper center")
    save_fig(fig, fname)

def overview_lines(s, models, fname, title):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for m in models:
        q = s[s.model == m].sort_values("h")
        for a, col in zip(ax, ["mean_log", "cover90", "width90"]):
            a.plot(q.h, q[col], marker="o", label=m, color=COLORS.get(m))
    for a, t in zip(ax, ["Skor log rata-rata (↑)", "Cakupan PI 90% (→90)", "Lebar median PI 90% (↓)"]):
        a.set_title(t); a.set_xlabel("h")
    ax[1].axhline(90, ls="--", color="k", lw=1)
    ax[0].legend(fontsize=7)
    fig.suptitle(title, y=1.03); save_fig(fig, fname)

def wins_plot(dm, models, fname, title):
    sig = dm[dm.p_holm < CFG["ALPHA_TEST"]]
    cnt = sig.groupby(["lebih_baik", "h"]).size().unstack(fill_value=0).reindex(models).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    cnt.plot(kind="bar", ax=ax); ax.set_ylabel("Jumlah menang signifikan (Holm)"); ax.set_title(title)
    plt.xticks(rotation=30, ha="right"); save_fig(fig, fname)
    return cnt

def pit_grid(d, models, fname):
    hs = sorted(d.h.unique())
    fig, ax = plt.subplots(len(models), len(hs), figsize=(2.6 * len(hs), 1.7 * len(models)), sharex=True)
    ax = np.atleast_2d(ax)
    for i, m in enumerate(models):
        for j, h in enumerate(hs):
            u = d[(d.model == m) & (d.h == h)].pit.values
            nb = max(5, int(np.ceil(np.sqrt(len(u)))))
            ax[i, j].hist(u, bins=nb, range=(0, 1), density=True, color=COLORS.get(m.replace(ALT_SUFFIX, ""), "gray"))
            ax[i, j].axhline(1, color="k", lw=0.8, ls="--")
            p_ks = stats.kstest(u, "uniform").pvalue if len(u) > 5 else np.nan
            ax[i, j].set_title(f"{m} h={h}\nKS p={p_ks:.2f}", fontsize=7)
    fig.suptitle("Lampiran S1. Histogram PIT teracak (selaras)", y=1.0); fig.tight_layout(); save_fig(fig, fname)

def heatmaps(s, models, fname):
    hs = sorted(s.h.unique())
    M = s.pivot(index="model", columns="h", values="mean_log").reindex(models)
    C = s.pivot(index="model", columns="h", values="cover90").reindex(models)
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.45 * len(models) + 1.5))
    for a, X, t, fmt in [(ax[0], M, "S2. Skor log rata-rata", "{:.3f}"), (ax[1], C, "S3. Cakupan PI 90% (%)", "{:.1f}")]:
        im = a.imshow(X.values, aspect="auto", cmap="viridis")
        a.set_xticks(range(len(hs))); a.set_xticklabels([f"h={h}" for h in hs]); a.set_yticks(range(len(models))); a.set_yticklabels(models)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                a.text(j, i, fmt.format(X.values[i, j]), ha="center", va="center", color="w", fontsize=7)
        a.set_title(t); fig.colorbar(im, ax=a)
    save_fig(fig, fname)

def regime_tables(d, models, name):
    d = d.copy(); d["regime"] = np.where(d.y > d.thr, "Wabah", "Bukan wabah")
    s = summarize(d, by=("h", "regime", "model"))
    s = s[["h", "regime", "model", "n", "mean_log", "cover90", "width90", "tailmiss", "crps"]]
    s = s.sort_values(["h", "regime", "mean_log"], ascending=[True, True, False]).round(3)
    save_tab(s, name)
    return s

def regime_plot(s, models, fname):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for a, rg in zip(ax, ["Bukan wabah", "Wabah"]):
        for m in models:
            q = s[(s.model == m) & (s.regime == rg)].sort_values("h")
            a.plot(q.h, q.mean_log, marker="o", label=m, color=COLORS.get(m))
        a.set_title(rg); a.set_xlabel("h")
    ax[0].set_ylabel("Skor log rata-rata"); ax[1].legend(fontsize=7)
    fig.suptitle("Gambar 11. Skor log per regime", y=1.02); save_fig(fig, fname)

def regime_dash(s, models, h, fname):
    q = s[s.h == h]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, col, t in zip(ax, ["mean_log", "cover90", "width90", "tailmiss"],
                         ["Skor log", "Cakupan 90%", "Lebar 90%", "Lolos ekor atas (%)"]):
        piv = q.pivot(index="model", columns="regime", values=col).reindex(models)
        piv.plot(kind="bar", ax=a, legend=False); a.set_title(t); a.tick_params(axis="x", labelsize=7, rotation=60)
        if col == "width90":
            a.set_yscale("log")
    hd, lb = ax[0].get_legend_handles_labels(); fig.legend(hd, lb, loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"Dasbor regime h={h}", y=1.02); save_fig(fig, fname)

def seasonal_plot(d, models, h, fname, res_label):
    q = d[d.h == h].groupby(["model", "target_moy"]).logs.agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for m in models:
        z = q[q.model == m]; ax.plot(z.target_moy, z["mean"], marker="o", label=m, color=COLORS.get(m))
    ax.set_xticks(range(1, 13)); ax.set_xlabel("Bulan target"); ax.set_ylabel("Skor log rata-rata")
    nper = int(q.groupby("target_moy")["size"].mean().mean()) if len(q) else 0
    ax.set_title(f"Pola musiman skor log ({res_label}), h={h} (±{nper} ramalan/bulan/model)"); ax.legend(fontsize=7)
    save_fig(fig, fname)

def full_evaluation(df, D, res_key, main_models):
    lab = RES[res_key]["label"]; px = f"{res_key}_"
    present = [m for m in main_models if m in df.model.unique()]
    # Tabel 2 + gambar 3–5, 7
    s2, d2 = table2(df, present, name=px + "Tabel2_kinerja_selaras")
    s2m = s2[s2.model.isin(present)]
    bar_metric(s2m, "mean_log", f"Gambar 3. Skor log rata-rata, selaras global ({lab})", px + "Gambar3_skor_log",
               models=present)
    bar_metric(s2m, "cover90", f"Gambar 4. Cakupan PI 90% ({lab})", px + "Gambar4_cakupan90", ref_line=90, models=present)
    bar_metric(s2m, "width90", f"Gambar 5. Lebar median PI 90% ({lab})", px + "Gambar5_lebar90", models=present)
    overview_lines(s2m, present, px + "Gambar7_ringkasan", f"Gambar 7. Akurasi–kalibrasi–ketajaman ({lab})")
    # Tabel 3 + Gambar 6 (DM)
    dm = dm_all_pairs(df, present, px + "Tabel3_DM_semua_pasangan")
    focus = [("INGARCH-NB", "NB-GLM"), ("INGARCH-NB", "BiLSTM-NB"), ("INGARCH-NB", "LSTM-NB"), ("INGARCH-NB", "GRU-NB"),
             ("BiLSTM-NB", "LSTM-NB"), ("BiLSTM-NB", "GRU-NB"), ("LSTM-NB", "GRU-NB"), ("INGARCH-NB", "Renewal-NB(ρ)"),
             ("ENS-EM", "INGARCH-NB"), ("ENS-Rata", "INGARCH-NB"), ("ENS-INGARCH+GRU", "INGARCH-NB"),
             ("ENS-EM", "ENS-Rata")]
    f = dm[dm.apply(lambda r: (r.model1, r.model2) in focus or (r.model2, r.model1) in focus, axis=1)]
    save_tab(f.sort_values(["model1", "model2", "h"]), px + "Tabel3_DM_fokus")
    wins = wins_plot(dm, present, px + "Gambar6_menang_signifikan", f"Gambar 6. Menang signifikan DM (Holm, {lab})")
    save_tab(wins.reset_index(), px + "Tabel3b_jumlah_menang")
    # skill vs referensi
    dmr = []
    for m in present:
        for h in sorted(df.h.unique()):
            d = aligned(df[df.h == h], [m, "Klimatologi-NB"])
            a = d[d.model == m].sort_values("issue"); b = d[d.model == "Klimatologi-NB"].sort_values("issue")
            r = dm_test(a.logs.values, b.logs.values, h); r.update(model=m, h=h); dmr.append(r)
    save_tab(pd.DataFrame(dmr)[["model", "h", "n", "mean_diff", "dm", "p"]].round(4), px + "Tabel3c_DM_vs_klimatologi")
    # MCS
    mcs_table(df, present, px + "Tabel3d_MCS")
    # Tabel 4: ablasi iklim
    rows = []
    for a, b in [("NB-GLM+Iklim", "NB-GLM"), ("INGARCH-NB+Iklim", "INGARCH-NB"), ("Renewal-NB(ρ)+Iklim", "Renewal-NB(ρ)")]:
        if a not in df.model.unique() or b not in df.model.unique():
            continue
        for h in sorted(df.h.unique()):
            d = aligned(df[df.h == h], [a, b])
            r = dm_test(d[d.model == a].sort_values("issue").logs.values, d[d.model == b].sort_values("issue").logs.values, h)
            r.update(perbandingan=f"{a} vs {b}", h=h, lebih_baik=a if r["mean_diff"] > 0 else b); rows.append(r)
    save_tab(pd.DataFrame(rows)[["perbandingan", "h", "n", "lebih_baik", "mean_diff", "dm", "p"]].round(4), px + "Tabel4_ablasi_iklim")
    # Kalibrasi RNN: mentah vs terkalibrasi
    rn = [m for m in ["BiLSTM-NB", "LSTM-NB", "GRU-NB"] if m in present]
    cal = summarize(aligned(df, rn + [m + ALT_SUFFIX for m in rn]))
    save_tab(cal.sort_values(["h", "model"]).round(3), px + "Tabel4b_RNN_kalibrasi_vs_mentah")
    # Tabel 5 + Gambar 11 + S4–S6
    s5 = regime_tables(d2[d2.model.isin(present)], present, px + "Tabel5_regime")
    regime_plot(s5, present, px + "Gambar11_regime")
    for h in sorted(df.h.unique()):
        regime_dash(s5, present, h, px + f"S{3 + h}_dasbor_regime_h{h}")
    # Tabel 6–7 + Gambar 12–13: era
    e0, e1 = pd.Timestamp(CFG["ERA"][0]), pd.Timestamp(CFG["ERA"][1])
    de = df[(df.target_date >= e0) & (df.target_date <= e1)]
    s6, _ = table2(de, present, name=px + "Tabel6_era_2024_2025")
    bar_metric(s6[s6.model.isin(present)], "mean_log", f"Gambar 12. Skor log, era 2024–2025 ({lab})", px + "Gambar12_era_skor", models=present)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for m in present:
        q = s6[s6.model == m].sort_values("h")
        ax[0].plot(q.h, q.cover90, marker="o", label=m, color=COLORS.get(m)); ax[1].plot(q.h, q.width90, marker="o", color=COLORS.get(m))
    ax[0].axhline(90, ls="--", color="k"); ax[0].set_title("Cakupan 90%"); ax[1].set_title("Lebar median 90%"); ax[0].legend(fontsize=7)
    fig.suptitle("Gambar 13. Kalibrasi & ketajaman, era 2024–2025", y=1.03); save_fig(fig, px + "Gambar13_era_kalibrasi")
    dme = dm_all_pairs(de, present, px + "Tabel7_DM_era")
    save_tab(dme[dme.p_holm < 0.10].sort_values(["h", "p"]), px + "Tabel7_DM_era_signifikan")
    # COVID dikeluarkan
    c0, c1 = pd.Timestamp(CFG["COVID"][0]), pd.Timestamp(CFG["COVID"][1])
    table2(df[(df.target_date < c0) | (df.target_date > c1)], present, name=px + "Tabel2b_tanpa_COVID")
    # Gambar 8–10: musim
    for h in sorted(df.h.unique()):
        seasonal_plot(d2, [m for m in ["INGARCH-NB", "GRU-NB", "BiLSTM-NB", "ENS-EM"] if m in present], h,
                      px + f"Gambar8_musiman_h{h}", lab)   # P10: nama tidak bentrok
    # Lampiran S1–S3
    pit_grid(d2, present, px + "S1_PIT")
    heatmaps(s2m, present, px + "S2_S3_heatmap")
    # Tabel per-model tidak diselaraskan
    save_tab(summarize(df).round(3), px + "TabelS_tidak_selaras", show=False)
    return s2

# %% [markdown]
# ## Tahap 7a — Fungsi v2: ensembel (P3), Brier (P4), uji cakupan (P5), benih RNN (P6), sensitivitas (P8–P9)

# %%
from sklearn.metrics import roc_auc_score

def ens_pmf(parts, y):
    """parts: daftar (mu, alpha, bobot_model). Campuran berbobot dari campuran NB tiap model."""
    mus, als, ws = [], [], []
    for mu, al, wm in parts:
        if wm <= 0:
            continue
        mu = np.atleast_1d(mu).astype(float); al = np.broadcast_to(np.atleast_1d(al), mu.shape).astype(float)
        mus.append(mu); als.append(al); ws.append(np.full(mu.size, wm / mu.size))
    return mixture_pmf(np.concatenate(mus), np.concatenate(als), np.concatenate(ws), y_obs=y)

def em_weights(P, iters=500):
    """Bobot campuran yang memaksimalkan skor log masa lalu (EM). P: (n, K) densitas teramati."""
    K = P.shape[1]; w = np.full(K, 1 / K); P = np.maximum(P, 1e-300)
    for _ in range(iters):
        R = w * P; R /= R.sum(1, keepdims=True); w_new = R.mean(0)
        done = np.max(np.abs(w_new - w)) < 1e-7; w = w_new
        if done:
            break
    return w

def build_ensembles(df, D, res_key):
    """ENS-Rata (bobot sama, 6 model), ENS-INGARCH+GRU (bobot sama), ENS-EM (bobot EM dari ≤52 pasangan terealisasi)."""
    members = [m for m in ENS_MEMBERS if (res_key, m) in COMPS]
    ck = os.path.join(OUTDIR, "ckpt", f"{res_key}_ENSEMBEL.pkl")
    if os.path.exists(ck):
        e = pickle.load(open(ck, "rb")); print("[lewati] ensembel sudah dihitung")
        return pd.concat([df, e["recs"]], ignore_index=True), e["weights"]
    if len(members) < 2:
        print("Ensembel dilewati: anggota kurang", members); return df, None
    specs = {"ENS-Rata": members, "ENS-EM": members,
             "ENS-INGARCH+GRU": [m for m in ["INGARCH-NB", "GRU-NB"] if m in members]}
    L = df[df.model.isin(members)].pivot_table(index=["h", "issue"], columns="model", values="logs")
    recs, wlog = [], []; t0 = time.time()
    for h in sorted(df.h.unique()):
        Lh = L.loc[h][members].dropna()
        for t in Lh.index:
            y = D.y[t + h]; thr = D.thr(t, CFG["OUTBREAK_Q"]); thrs = {q: D.thr(t, q) for q in CFG["THR_QS"]}
            for name, mem in specs.items():
                if len(mem) < 2:
                    continue
                if name == "ENS-EM":
                    past = Lh[Lh.index <= t - h].tail(CFG["ENS_WINDOW"])     # hanya target yang sudah terjadi
                    w = em_weights(np.exp(past.values)) if len(past) >= CFG["ENS_MIN"] else np.full(len(mem), 1 / len(mem))
                    wlog.append(dict(h=h, issue=t, issue_date=D.dates[t], **dict(zip(mem, w))))
                else:
                    w = np.full(len(mem), 1 / len(mem))
                pmf = ens_pmf([(*COMPS[(res_key, m)][(h, t)], wi) for m, wi in zip(mem, w)], y)
                sc = score_pmf(pmf, y, np.random.default_rng(CFG["SEED"] + 31 * t + h), thrs)
                sc.update(model=name, h=h, issue=t, target=t + h, issue_date=D.dates[t], target_date=D.dates[t + h],
                          y=int(y), thr=thr, refit_origin=np.nan, target_moy=int(D.d.moy.values[t + h]),
                          **{f"thr{int(round(100 * q))}": v for q, v in thrs.items()})
                recs.append(sc)
    e = dict(recs=pd.DataFrame(recs), weights=pd.DataFrame(wlog))
    pickle.dump(e, open(ck, "wb"))
    print(f"[selesai] ensembel {res_key}: {len(recs)} baris, {(time.time() - t0) / 60:.1f} mnt")
    return pd.concat([df, e["recs"]], ignore_index=True), e["weights"]

def plot_weights(W, res_key):
    if W is None or W.empty:
        return
    hs = sorted(W.h.unique()); fig, ax = plt.subplots(1, len(hs), figsize=(4 * len(hs), 3.4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, h in zip(ax, hs):
        q = W[W.h == h].set_index("issue_date").drop(columns=["h", "issue"])
        a.stackplot(q.index, q.T.values, labels=q.columns, colors=[COLORS.get(c) for c in q.columns], alpha=0.85)
        a.set_title(f"h={h}"); a.tick_params(axis="x", rotation=45, labelsize=7)
    ax[0].set_ylabel("Bobot EM"); ax[-1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Bobot ensembel EM dari waktu ke waktu (P3)", y=1.03); save_fig(fig, f"{res_key}_P3_bobot_ensembel")
    save_tab(W.groupby("h").mean(numeric_only=True).drop(columns="issue").round(3).reset_index(), f"{res_key}_P3_bobot_rerata")

def brier_tables(df, models, res_key):
    """P4: peluang Y_{t+h} > ambang (persentil-q data latih di t). Brier, BSS vs klimatologi, AUC."""
    d = aligned(df, models); rows = []
    for q in CFG["THR_QS"]:
        k = int(round(100 * q))
        for (m, h), g in d.groupby(["model", "h"]):
            o = (g.y > g[f"thr{k}"]).astype(int).values; p = g[f"p_exc{k}"].values
            rows.append(dict(q=q, model=m, h=h, n=len(o), kejadian=int(o.sum()), brier=np.mean((p - o) ** 2),
                             auc=roc_auc_score(o, p) if 0 < o.sum() < len(o) else np.nan))
    out = pd.DataFrame(rows)
    ref = out[out.model == "Klimatologi-NB"].set_index(["q", "h"]).brier
    out["BSS_vs_klim"] = 1 - out.brier / [ref.get((r.q, r.h), np.nan) for r in out.itertuples()]
    out = out.sort_values(["q", "h", "brier"]).round(4)
    save_tab(out[out.q == CFG["OUTBREAK_Q"]], f"{res_key}_P4_Brier_q80")
    save_tab(out, f"{res_key}_P4_Brier_semua_q", show=False)
    return out, d

def reliability_plot(d, models, res_key, q=0.80):
    k = int(round(100 * q)); hs = sorted(d.h.unique())
    fig, ax = plt.subplots(1, len(hs), figsize=(3.6 * len(hs), 3.6), sharey=True); ax = np.atleast_1d(ax)
    bins = np.linspace(0, 1, 11)
    for a, h in zip(ax, hs):
        for m in models:
            g = d[(d.model == m) & (d.h == h)]
            if g.empty:
                continue
            p = g[f"p_exc{k}"].values; o = (g.y > g[f"thr{k}"]).values
            idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
            xs = [p[idx == i].mean() for i in range(10) if (idx == i).sum() >= 5]
            ys = [o[idx == i].mean() for i in range(10) if (idx == i).sum() >= 5]
            a.plot(xs, ys, marker="o", label=m, color=COLORS.get(m))
        a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set_title(f"h={h}"); a.set_xlabel("Peluang ramalan")
    ax[0].set_ylabel("Frekuensi teramati"); ax[-1].legend(fontsize=7)
    fig.suptitle(f"P4. Diagram reliabilitas: P(kasus > persentil-{k})", y=1.03); save_fig(fig, f"{res_key}_P4_reliabilitas")

def hac_mean_test(x, h):
    x = np.asarray(x, float); n = len(x); xb = x.mean()
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) + max(h - 1, 0)
    gam = [np.sum((x[j:] - xb) * (x[:n - j] - xb)) / n for j in range(L + 1)]
    var = gam[0] + 2 * sum((1 - j / (L + 1)) * gam[j] for j in range(1, L + 1))
    var = max(var, 0.1 * gam[0])
    z = xb / math.sqrt(var / n) if var > 0 else np.nan
    return z, 2 * stats.norm.sf(abs(z))

def calibration_tests(df, models, res_key):
    """P5: uji cakupan 50/90% dengan varians HAC; ringkasan PIT (bias & dispersi); KS PIT hanya h=1."""
    rows = []
    for (m, h), g in aligned(df, models).groupby(["model", "h"]):
        g = g.sort_values("issue")
        r = dict(model=m, h=h, n=len(g))
        for tau, col in [(0.5, "cov50"), (0.9, "cov90")]:
            z, p = hac_mean_test(g[col].values - tau, h)
            r[f"cakupan{int(tau * 100)}"] = 100 * g[col].mean(); r[f"p_HAC{int(tau * 100)}"] = p
        r["PIT_rerata"] = g.pit.mean()                       # 0,5 = tak bias; >0,5 = cenderung meramal terlalu rendah
        r["PIT_var_x12"] = 12 * g.pit.var()                   # 1 = dispersi pas; <1 = terlalu lebar; >1 = terlalu sempit
        r["p_KS_h1"] = stats.kstest(g.pit, "uniform").pvalue if h == 1 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(["h", "model"]).round(4)
    save_tab(out, f"{res_key}_P5_uji_kalibrasi")
    return out

def seed_table(D, res_key):
    """P6: skor log tiap benih RNN vs ensembel 5 benih."""
    rows = []
    for m in ["GRU-NB", "LSTM-NB", "BiLSTM-NB"]:
        C = COMPS.get((res_key, m))
        if not C:
            continue
        per = {}
        for (h, t), (mu, al) in C.items():
            y = D.y[t + h]
            lp = nb_logpmf_grid([y], mu, al)[:, 0]
            per.setdefault(h, []).append(np.r_[lp, special.logsumexp(lp) - np.log(len(lp))])
        for h, arr in per.items():
            A = np.array(arr); seeds = A[:, :-1].mean(0)
            rows.append(dict(model=m, h=h, n=len(A), ensembel=A[:, -1].mean(), benih_rerata=seeds.mean(),
                             benih_sd=seeds.std(ddof=1), benih_min=seeds.min(), benih_maks=seeds.max(),
                             untung_ensembel=A[:, -1].mean() - seeds.mean()))
    out = pd.DataFrame(rows).sort_values(["h", "model"]).round(4)
    save_tab(out, f"{res_key}_P6_variasi_benih_RNN")
    return out

def compare_variants(df_all, pairs, res_key, name):
    """Bandingkan varian vs model dasar: skor log, cakupan, lebar + DM (HLN) per h. Tanpa baris ganda (perbaikan bug v1)."""
    rows = []
    for var, base in pairs:
        if var not in df_all.model.unique() or base not in df_all.model.unique():
            continue
        for h in sorted(df_all.h.unique()):
            d = aligned(df_all[df_all.h == h].drop_duplicates(["model", "h", "issue"]), [var, base])
            a = d[d.model == var].sort_values("issue"); b = d[d.model == base].sort_values("issue")
            r = dm_test(a.logs.values, b.logs.values, h)
            rows.append(dict(varian=var, dasar=base, h=h, n=r["n"], log_varian=a.logs.mean(), log_dasar=b.logs.mean(),
                             selisih=r["mean_diff"], dm=r["dm"], p=r["p"], cak90_varian=100 * a.cov90.mean(),
                             cak90_dasar=100 * b.cov90.mean(), lebar90_varian=a.w90.median(), lebar90_dasar=b.w90.median()))
    out = pd.DataFrame(rows).round(4)
    save_tab(out, name)
    return out

def regime_by_q(df, models, res_key):
    """P9: tabel regime untuk ambang q = 0,75 / 0,80 / 0,90."""
    outs = []
    for q in CFG["THR_QS"]:
        k = int(round(100 * q)); d = aligned(df, models).copy(); d["thr"] = d[f"thr{k}"]
        d["regime"] = np.where(d.y > d.thr, "Wabah", "Bukan wabah")
        s = summarize(d, by=("h", "regime", "model"))[["h", "regime", "model", "n", "mean_log", "cover90", "width90", "tailmiss"]]
        s.insert(0, "q", q); outs.append(s)
    out = pd.concat(outs).sort_values(["q", "h", "regime", "mean_log"], ascending=[True, True, True, False]).round(3)
    save_tab(out[out.regime == "Wabah"], f"{res_key}_P9_regime_wabah_per_q")
    save_tab(out, f"{res_key}_P9_regime_semua_q", show=False)
    return out

def final_summary(df, models, res_key, brier):
    """Ringkasan akhir per horizon: peringkat skor log, anggota MCS, Brier terbaik, kalibrasi."""
    s = summarize(aligned(df, models)); mcs = pd.read_csv(os.path.join(OUTDIR, "tabel", f"{res_key}_Tabel3d_MCS.csv"))
    rows = []
    for h in sorted(s.h.unique()):
        q = s[s.h == h].sort_values("mean_log", ascending=False)
        b = brier[(brier.q == CFG["OUTBREAK_Q"]) & (brier.h == h) & (brier.model.isin(models))].sort_values("brier")
        rows.append(dict(h=h, terbaik_skor_log=q.iloc[0].model, skor=round(q.iloc[0].mean_log, 3),
                         kedua=q.iloc[1].model, skor_kedua=round(q.iloc[1].mean_log, 3),
                         anggota_MCS90=", ".join(mcs[(mcs.h == h) & mcs.masuk_MCS90].model),
                         terbaik_Brier=b.iloc[0].model if len(b) else "", brier=round(b.iloc[0].brier, 4) if len(b) else np.nan,
                         cakupan90_terdekat=q.iloc[(q.cover90 - 90).abs().argsort().iloc[0]].model))
    out = pd.DataFrame(rows); save_tab(out, f"{res_key}_RINGKASAN_AKHIR")
    return out

def v2_evaluation(df, D, res_key):
    df, W = build_ensembles(df, D, res_key)
    df.to_csv(os.path.join(OUTDIR, f"skor_per_ramalan_{res_key}.csv"), index=False)
    present = [m for m in MAIN_W if m in df.model.unique()]
    full_evaluation(df, D, res_key, present)                       # Tabel 2–7, Gambar 3–13, S1–S6 (versi v2)
    plot_weights(W, res_key)
    br, dbr = brier_tables(df, present + ["Klimatologi-NB"], res_key)
    reliability_plot(dbr, [m for m in ["INGARCH-NB", "GRU-NB", "NB-GLM", "ENS-EM", "Klimatologi-NB"] if m in present + ["Klimatologi-NB"]], res_key)
    calibration_tests(df, present, res_key)
    seed_table(D, res_key)
    regime_by_q(df, present, res_key)
    compare_variants(df, [("Renewal-NB(ρ)", "Renewal-NB[gamma v1]"), ("INGARCH-NB+Iklim", "INGARCH-NB"),
                          ("NB-GLM+Iklim", "NB-GLM"), ("Renewal-NB(ρ)+Iklim", "Renewal-NB(ρ)"),
                          ("ENS-EM", "INGARCH-NB"), ("ENS-Rata", "INGARCH-NB"), ("ENS-INGARCH+GRU", "INGARCH-NB"),
                          ("ENS-EM", "GRU-NB")], res_key, f"{res_key}_P1P2P3_varian_vs_dasar")
    final_summary(df, present, res_key, br)
    return df

# %% [markdown]
# ## Tahap 7b — JALANKAN lengan utama MINGGUAN (Tier A: semua model + ensembel + ukuran baru)

# %%
DW, dfW = run_arm("W")
dfW = v2_evaluation(dfW, DW, "W")
# nilai ρ kernel renewal yang diestimasi (rerata atas refit) dicatat di audit
for nm in ["Renewal-NB(ρ)", "Renewal-NB(ρ)+Iklim"]:
    f = os.path.join(OUTDIR, "audit", f"fitlog_W_{nm}.csv".replace(" ", ""))
    if os.path.exists(f):
        print(nm, "konvergen:", pd.read_csv(f).conv.mean())

# %% [markdown]
# ## Tahap 8 — Sensitivitas murah (P8): jendela bergulir, refit mingguan, anomali iklim

# %%
if RUN_TIER_A_SENS:
    D = DW; sens = []
    sens.append(run_backtest(INGARCH(D, CFG["B_SIM"], CFG["N_COMP"], win=CFG["ROLL_WIN"], tag="[roll156]"), D, "W"))
    sens.append(run_backtest(NBGLM(D, win=CFG["ROLL_WIN"], tag="[roll156]"), D, "W"))
    sens.append(run_backtest(INGARCH(D, CFG["B_SIM"], CFG["N_COMP"], tag="[refit1]"), D, "W", refit_every=1))
    sens.append(run_backtest(NBGLM(D, tag="[refit1]"), D, "W", refit_every=1))
    sens.append(run_backtest(RenewalEst(D, B=CFG["B_SIM"], n_comp=CFG["N_COMP"], tag="[refit1]"), D, "W", refit_every=1))
    sens.append(run_backtest(NBGLM(D, anom=True), D, "W"))
    dS = pd.concat([dfW] + sens, ignore_index=True)
    compare_variants(dS, [("INGARCH-NB[roll156]", "INGARCH-NB"), ("NB-GLM[roll156]", "NB-GLM"),
                          ("INGARCH-NB[refit1]", "INGARCH-NB"), ("NB-GLM[refit1]", "NB-GLM"),
                          ("Renewal-NB(ρ)[refit1]", "Renewal-NB(ρ)"), ("NB-GLM+AnomIklim", "NB-GLM")],
                     "W", "W_P8_sensitivitas_jendela_refit_anomali")
    # pergeseran distribusi: era 2024–2025 saja
    e0, e1 = pd.Timestamp(CFG["ERA"][0]), pd.Timestamp(CFG["ERA"][1])
    compare_variants(dS[(dS.target_date >= e0) & (dS.target_date <= e1)],
                     [("INGARCH-NB[roll156]", "INGARCH-NB"), ("NB-GLM[roll156]", "NB-GLM")], "W", "W_P8_jendela_era2024_2025")

# %% [markdown]
# ## Tahap 9 — Tier B (P7): ablasi iklim RNN & RNN dengan jumlah parameter disamakan (mahal)

# %%
if RUN_TIER_B_RNN:
    D = DW
    target = rnn_param_count("lstm", True, 32)
    hl = min(range(16, 128), key=lambda k: abs(rnn_param_count("lstm", False, k) - target))
    hg = min(range(16, 128), key=lambda k: abs(rnn_param_count("gru", False, k) - target))
    print(f"Parameter rekuren BiLSTM(32)={target} → LSTM hidden={hl} ({rnn_param_count('lstm', False, hl)}), "
          f"GRU hidden={hg} ({rnn_param_count('gru', False, hg)})")
    rb = [run_backtest(RNNNB(D, "gru", False, climate=False, tag="[tanpa iklim]"), D, "W"),
          run_backtest(RNNNB(D, "lstm", False, climate=False, tag="[tanpa iklim]"), D, "W"),
          run_backtest(RNNNB(D, "lstm", True, climate=False, tag="[tanpa iklim]"), D, "W"),
          run_backtest(RNNNB(D, "gru", False, hidden=hg, tag=f"[h={hg}]"), D, "W"),
          run_backtest(RNNNB(D, "lstm", False, hidden=hl, tag=f"[h={hl}]"), D, "W")]
    dB = pd.concat([dfW] + rb, ignore_index=True)
    compare_variants(dB, [("GRU-NB", "GRU-NB[tanpa iklim]"), ("LSTM-NB", "LSTM-NB[tanpa iklim]"),
                          ("BiLSTM-NB", "BiLSTM-NB[tanpa iklim]"), (f"GRU-NB[h={hg}]", "BiLSTM-NB"),
                          (f"LSTM-NB[h={hl}]", "BiLSTM-NB"), (f"GRU-NB[h={hg}]", "GRU-NB"), (f"LSTM-NB[h={hl}]", "LSTM-NB")],
                     "W", "W_P7_RNN_iklim_dan_ukuran")

# %% [markdown]
# ## Tahap 10 — Lengan BULANAN dengan model v2 + ensembel

# %%
if RUN_MONTHLY:
    DM_, dfM = run_arm("M")
    dfM = v2_evaluation(dfM, DM_, "M")

# %% [markdown]
# ## Tahap 10b — Sensitivitas tambahan: kernel renewal tetap, harmonik kedua, iklim lag terdistribusi

# %%
if RUN_V1_SENS:
    D = DW; kern = []
    for S_ in [3, 6, 9]:
        for shape, w in [("gamma", gamma_kernel(2.5, 1.0, S_)), ("geom", geom_kernel(0.5, S_))]:
            kern.append(run_backtest(Renewal(D, w, B=CFG["B_SIM"], n_comp=CFG["N_COMP"], tag=f"[{shape},S={S_}]"), D, "W"))
    compare_variants(pd.concat([dfW] + kern, ignore_index=True),
                     [(k.model.iloc[0], "Renewal-NB(ρ)") for k in kern], "W", "W_S1_kernel_tetap_vs_rho")
    D2 = Data(DATA["W"], RES["W"], K=2)
    k2 = [run_backtest(NBGLM(D2), D2, "W", tag="[K=2]"),
          run_backtest(INGARCH(D2, CFG["B_SIM"], CFG["N_COMP"]), D2, "W", tag="[K=2]")]
    compare_variants(pd.concat([dfW] + k2, ignore_index=True), [("NB-GLM[K=2]", "NB-GLM"), ("INGARCH-NB[K=2]", "INGARCH-NB")],
                     "W", "W_S2_harmonik_K2")
    dl = run_backtest(NBGLM(D, climate=True, distlag=True), D, "W")
    compare_variants(pd.concat([dfW, dl], ignore_index=True), [(dl.model.iloc[0], "NB-GLM")], "W", "W_S3_iklim_lag_terdistribusi")

# %% [markdown]
# ## Tahap 11 — Uji konfirmasi V1–V10 (memakai skor per ramalan & checkpoint dari tahap sebelumnya)

# %%
if not RUN_V3:
    raise SystemExit("RUN_V3=False: berhenti sebelum uji konfirmasi.")
V2 = OUTDIR; CKPT = os.path.join(OUTDIR, "ckpt"); OUT = os.path.join(OUTDIR, "v3_konfirmasi")
for sub in ["", "tabel", "gambar"]:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
import glob
import matplotlib.dates as mdates
SEED = CFG["SEED"]
S = pd.read_csv(os.path.join(V2, "skor_per_ramalan_W.csv"), parse_dates=["issue_date", "target_date"])
SM = pd.read_csv(os.path.join(V2, "skor_per_ramalan_M.csv"), parse_dates=["issue_date", "target_date"]) \
    if os.path.exists(os.path.join(V2, "skor_per_ramalan_M.csv")) else None
MAIN = ["INGARCH-NB", "INGARCH-NB+Iklim", "BiLSTM-NB", "LSTM-NB", "GRU-NB", "Renewal-NB(ρ)", "Renewal-NB(ρ)+Iklim",
        "NB-GLM", "NB-GLM+Iklim", "ENS-Rata", "ENS-INGARCH+GRU", "ENS-EM"]
ENS = ["ENS-Rata", "ENS-EM", "ENS-INGARCH+GRU"]
COLORS = {"INGARCH-NB": "#1f4e79", "GRU-NB": "#8e44ad", "BiLSTM-NB": "#c0392b", "ENS-Rata": "#d4ac0d",
          "ENS-INGARCH+GRU": "#16a085", "ENS-EM": "#e84393", "NB-GLM": "#7f8c8d", "Renewal-NB(ρ)": "#27ae60",
          "LSTM-NB": "#e67e22", "Klimatologi-NB": "#000000"}
print(S.shape, "| model:", sorted(S.model.unique()))

def save_tab(df, name, show=True):
    df.to_csv(os.path.join(OUT, "tabel", name + ".csv"), index=False)
    TABLES[name] = df
    if show:
        print(f"\n=== {name} ===")
        try:
            display(df)  # noqa: F821
        except NameError:
            print(df.to_string(index=False))

def save_fig(fig, name):
    fig.savefig(os.path.join(OUT, "gambar", name + ".png"), dpi=300, bbox_inches="tight")
    if IN_COLAB:
        plt.show()
    plt.close(fig)

TABLES = {}

# %% [markdown]
# ## Tahap 2 — Fungsi uji (DM-HLN, Holm, HAC)

# %%
def aligned(df, models):
    d = df[df.model.isin(models)]
    k = d.groupby(["h", "issue"]).model.nunique()
    k = k[k == len(models)].reset_index()[["h", "issue"]]
    return d.merge(k, on=["h", "issue"])

def pair(df, m1, m2, h, col):
    d = aligned(df[df.h == h], [m1, m2])
    a = d[d.model == m1].sort_values("issue")[col].values
    b = d[d.model == m2].sort_values("issue")[col].values
    return a, b

def dm_test(s1, s2, h):
    """DM pada selisih skor (positif = model 1 lebih baik). Varians HAC (Newey-West, L=h-1) + koreksi HLN."""
    d = np.asarray(s1, float) - np.asarray(s2, float); n = len(d)
    if n < 8 or np.allclose(d, 0):
        return dict(n=n, selisih=float(d.mean()) if n else np.nan, dm=np.nan, p=np.nan)
    db = d.mean(); L = max(h - 1, 0)
    g = [np.sum((d[j:] - db) * (d[:n - j] - db)) / n for j in range(L + 1)]
    v = g[0] + 2 * sum((1 - j / (L + 1)) * g[j] for j in range(1, L + 1))
    v = v if v > 0 else g[0]
    dm = db / math.sqrt(v / n) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dict(n=n, selisih=float(db), dm=float(dm), p=float(2 * stats.t.sf(abs(dm), n - 1)))

def holm(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); m = ok.sum(); out = np.full(p.shape, np.nan)
    order = np.argsort(np.where(ok, p, np.inf)); run = 0
    for i, j in enumerate(order[:m]):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out

def hac_mean(x, h):
    x = np.asarray(x, float); n = len(x); xb = x.mean()
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) + max(h - 1, 0)
    g = [np.sum((x[j:] - xb) * (x[:n - j] - xb)) / n for j in range(L + 1)]
    v = max(g[0] + 2 * sum((1 - j / (L + 1)) * g[j] for j in range(1, L + 1)), 0.1 * g[0])
    z = xb / math.sqrt(v / n) if v > 0 else np.nan
    return xb, z, 2 * stats.norm.sf(abs(z))

S["neg_crps"] = -S["crps"]
for q in (75, 80, 90):
    S[f"o{q}"] = (S.y > S[f"thr{q}"]).astype(int)
    S[f"neg_brier{q}"] = -(S[f"p_exc{q}"] - S[f"o{q}"]) ** 2

# %% [markdown]
# ## V1 — Kontras utama (pra-spesifikasi di P3): ensembel vs INGARCH-NB

# %%
rows = []
for loss, col in [("skor log", "logs"), ("CRPS", "neg_crps")]:
    for e in ENS:
        for h in sorted(S.h.unique()):
            a, b = pair(S, e, "INGARCH-NB", h, col)
            r = dm_test(a, b, h); r.update(ukuran=loss, model=e, pembanding="INGARCH-NB", h=h); rows.append(r)
V1 = pd.DataFrame(rows)
V1["p_holm"] = V1.groupby("ukuran").p.transform(lambda x: holm(x.values))
V1["kesimpulan"] = np.where(V1.p_holm < 0.05, np.where(V1.selisih > 0, "ensembel lebih baik", "INGARCH lebih baik"), "tidak berbeda nyata")
save_tab(V1[["ukuran", "model", "pembanding", "h", "n", "selisih", "dm", "p", "p_holm", "kesimpulan"]].round(4), "V1_kontras_utama_ensembel")

# %% [markdown]
# ## V2 — Uji DM di dalam regime wabah

# %%
rows = []
cands = ["ENS-Rata", "ENS-INGARCH+GRU", "ENS-EM", "BiLSTM-NB", "GRU-NB"]
for q in (75, 80, 90):
    sub = S[S.y > S[f"thr{q}"]]
    for h in sorted(S.h.unique()):
        for m in cands:
            a, b = pair(sub, m, "INGARCH-NB", h, "logs")
            r = dm_test(a, b, h); r.update(q=q / 100, regime="Wabah", model=m, pembanding="INGARCH-NB", h=h); rows.append(r)
            a, b = pair(sub, m, "INGARCH-NB", h, "tailmiss")
            r["lolos_ekor_model_%"] = 100 * a.mean() if len(a) else np.nan
            r["lolos_ekor_INGARCH_%"] = 100 * b.mean() if len(b) else np.nan
V2t = pd.DataFrame(rows)
V2t["p_holm"] = V2t.groupby("q").p.transform(lambda x: holm(x.values))
save_tab(V2t[V2t.q == 0.80].round(4), "V2_DM_regime_wabah_q80")
save_tab(V2t.round(4), "V2_DM_regime_wabah_semua_q", show=False)
print("Catatan: minggu wabah tidak berurutan; varians HAC adalah pendekatan. Sajikan sebagai uji pendukung.")

# %% [markdown]
# ## V3 — Skor Brier: uji DM & dekomposisi Murphy

# %%
rows = []
for q in (75, 80, 90):
    for m in ENS + ["GRU-NB", "BiLSTM-NB", "NB-GLM", "Renewal-NB(ρ)", "INGARCH-NB+Iklim"]:
        for h in sorted(S.h.unique()):
            a, b = pair(S, m, "INGARCH-NB", h, f"neg_brier{q}")
            r = dm_test(a, b, h); r.update(q=q / 100, model=m, pembanding="INGARCH-NB", h=h,
                                          brier_model=-a.mean(), brier_INGARCH=-b.mean()); rows.append(r)
V3 = pd.DataFrame(rows); V3["p_holm"] = V3.groupby("q").p.transform(lambda x: holm(x.values))
save_tab(V3[V3.q == 0.80].round(5), "V3_DM_Brier_q80")
save_tab(V3.round(5), "V3_DM_Brier_semua_q", show=False)

def murphy(p, o, bins=10):
    p, o = np.asarray(p), np.asarray(o); N = len(p); ob = o.mean()
    idx = np.clip((p * bins).astype(int), 0, bins - 1); rel = res = 0.0
    for k in range(bins):
        s = idx == k
        if s.any():
            rel += s.sum() * (p[s].mean() - o[s].mean()) ** 2; res += s.sum() * (o[s].mean() - ob) ** 2
    return rel / N, res / N, ob * (1 - ob)

rows = []
for (m, h), g in aligned(S, MAIN + ["Klimatologi-NB"]).groupby(["model", "h"]):
    rel, res, unc = murphy(g.p_exc80, g.o80)
    rows.append(dict(model=m, h=h, brier=np.mean((g.p_exc80 - g.o80) ** 2), reliabilitas=rel, resolusi=res, ketidakpastian=unc))
save_tab(pd.DataFrame(rows).sort_values(["h", "brier"]).round(5), "V3b_dekomposisi_Brier_q80")
print("Brier ≈ reliabilitas − resolusi + ketidakpastian (pendekatan karena pengelompokan 10 bin).")

# %% [markdown]
# ## V4 — Bias ramalan (mengapa PIT rerata > 0,5?)

# %%
rows = []
era_cut = pd.Timestamp("2024-01-01")
for (m, h), g in aligned(S, MAIN).groupby(["model", "h"]):
    g = g.sort_values("issue")
    for era, gg in [("semua", g), ("2020–2023", g[g.target_date < era_cut]), ("2024–2025", g[g.target_date >= era_cut])]:
        e, ze, pe = hac_mean(gg.y - gg["median"], h); u, zu, pu = hac_mean(gg.pit - 0.5, h)
        rows.append(dict(model=m, h=h, era=era, n=len(gg), galat_median=e, p_galat=pe, PIT_minus_05=u, p_PIT=pu,
                         galat_rel_pct=100 * (gg.y - gg["median"]).sum() / gg.y.sum()))
V4 = pd.DataFrame(rows).round(4)
save_tab(V4[V4.era == "semua"], "V4_bias_semua")
save_tab(V4, "V4_bias_per_era", show=False)
print("Galat positif = observasi lebih tinggi dari median ramalan (ramalan terlalu rendah).")

# %% [markdown]
# ## V5 — Renewal-NB(ρ): estimasi ρ, interval generasi efektif, R_t musiman

# %%
daily = pd.read_csv(DATA_PATH); daily["Date"] = pd.to_datetime(daily["Date"], format="%d/%m/%y")
daily = daily.set_index("Date").sort_index()
g = daily.resample("W-SUN")
W = pd.DataFrame({"y": g["dbd_cases"].sum(), "prcp": g["precip_mm"].sum(), "temp": g["temp_c"].mean(),
                  "rh": g["humidity_pct"].mean(), "nd": g["dbd_cases"].count()})
W = W[W.nd == 7].drop(columns="nd")
mid = W.index - pd.Timedelta(days=3); frac = (mid.dayofyear - 0.5) / 365.25
seas = np.column_stack([np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)]); yW = W.y.values.astype(float)

def geom_kernel(rho, S_):
    w = rho ** np.arange(S_); return w / w.sum()

def fit_renewal_rho(t0, S_=6):
    ts = np.arange(max(S_, 2), t0 + 1); Ylag = np.array([yW[t - S_:t][::-1] for t in ts]); y = yW[ts]; se = seas[ts]
    def nll(p):
        gm, lrho, la = p[:3], p[3], p[4]
        w = geom_kernel(1 / (1 + math.exp(-lrho)), S_)
        mu = np.maximum(np.exp(np.clip(gm[0] + se @ gm[1:3], -10, 5)) * (Ylag @ w), 0.1); r = math.exp(-la)
        return -(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + mu))
                 + y * np.log(mu / (r + mu))).sum()
    best = None
    for lr0 in (-1.0, 0.0, 1.0):
        r = optimize.minimize(nll, np.r_[0, 0, 0, lr0, np.log(0.05)], method="L-BFGS-B",
                              bounds=[(-5, 5), (-2, 2), (-2, 2), (-6, 6), (-9, 2)], options=dict(maxiter=1000))
        best = r if best is None or r.fun < best.fun else best
    rho = 1 / (1 + math.exp(-best.x[3])); w = geom_kernel(rho, S_)
    return dict(t0=t0, tanggal=W.index[t0].date(), rho=rho, interval_generasi_mg=float(np.sum(np.arange(1, S_ + 1) * w)),
                w1=w[0], alpha=math.exp(best.x[4]), gamma0=best.x[0], gamma_sin=best.x[1], gamma_cos=best.x[2],
                amplitudo_logR=math.hypot(best.x[1], best.x[2]), konvergen=bool(best.success))

origins = list(range(155, len(yW) - 1, 4)) + [len(yW) - 1]
V5 = pd.DataFrame([fit_renewal_rho(t) for t in origins])
save_tab(V5.round(4), "V5_renewal_rho_per_refit", show=False)
save_tab(V5[["rho", "interval_generasi_mg", "w1", "alpha", "amplitudo_logR"]].describe().round(4).reset_index(),
         "V5_renewal_rho_ringkasan")
last = V5.iloc[-1]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(pd.to_datetime(V5.tanggal), V5.rho, marker=".", color="#27ae60"); ax[0].set_ylabel("ρ (estimasi)")
ax2 = ax[0].twinx(); ax2.plot(pd.to_datetime(V5.tanggal), V5.interval_generasi_mg, color="gray", lw=1)
ax2.set_ylabel("Interval generasi efektif (minggu)", color="gray"); ax[0].set_title("ρ per refit")
wk = np.arange(1, 53); fr = (wk * 7 - 3.5) / 365.25
Rt = np.exp(last.gamma0 + last.gamma_sin * np.sin(2 * np.pi * fr) + last.gamma_cos * np.cos(2 * np.pi * fr))
ax[1].plot(wk, Rt, color="#27ae60"); ax[1].axhline(1, ls="--", color="k", lw=0.8)
ax[1].set_xlabel("Minggu ke-"); ax[1].set_ylabel("R_t efektif"); ax[1].set_title("R_t musiman (fit data penuh)")
fig.suptitle("V5. Parameter Renewal-NB(ρ)", y=1.02); save_fig(fig, "V5_renewal_rho_Rt")
print(f"ρ akhir = {last.rho:.3f}; bobot lag-1 = {last.w1:.3f}; interval generasi efektif = {last.interval_generasi_mg:.2f} minggu")
print("Bandingkan dengan interval serial dengue dari pustaka (WAJIB dirujuk di naskah).")

# %% [markdown]
# ## V6 — Gambar kipas: ramalan vs observasi

# %%
def fan(models, h, start=None, name=""):
    fig, ax = plt.subplots(len(models), 1, figsize=(12, 2.6 * len(models)), sharex=True)
    ax = np.atleast_1d(ax)
    for a, m in zip(ax, models):
        g = S[(S.model == m) & (S.h == h)].sort_values("target_date")
        if start:
            g = g[g.target_date >= pd.Timestamp(start)]
        a.fill_between(g.target_date, g.lo90, g.hi90, color=COLORS.get(m, "gray"), alpha=0.25, label="PI 90%")
        a.plot(g.target_date, g["median"], color=COLORS.get(m, "gray"), lw=1.2, label="median ramalan")
        a.plot(g.target_date, g.y, "k.", ms=3, label="observasi")
        miss = g[(g.y > g.hi90) | (g.y < g.lo90)]
        a.plot(miss.target_date, miss.y, "rx", ms=4, label="di luar PI 90%")
        a.set_title(f"{m} — h={h} minggu (cakupan 90%: {100 * g.cov90.mean():.1f}%)", fontsize=10)
        a.set_ylabel("Kasus/minggu")
    ax[0].legend(ncol=4, fontsize=8, loc="upper left")
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout(); save_fig(fig, name)

for h in (1, 4):
    fan(["INGARCH-NB", "ENS-Rata", "GRU-NB"], h, None, f"V6_kipas_penuh_h{h}")
    fan(["INGARCH-NB", "ENS-Rata", "GRU-NB"], h, "2023-10-01", f"V6_kipas_wabah2024_h{h}")

# %% [markdown]
# ## V7 — CRPS berbobot ekor (twCRPS) — butuh checkpoint v2 (`hasil_dbd_v2/ckpt/*.pkl` di Drive)

# %%
def nb_logpmf_grid(y, mu, alpha):
    mu = np.maximum(np.asarray(mu, float), 1e-8)[:, None]; r = 1 / np.maximum(np.asarray(alpha, float), 1e-8)[:, None]
    y = np.asarray(y, float)[None, :]
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))

def mix_cdf(parts, G):
    """parts: daftar (mu, alpha, bobot_model) -> CDF pada 0..G."""
    grid = np.arange(G + 1); pmf = np.zeros(G + 1)
    for mu, al, wm in parts:
        mu = np.atleast_1d(mu).astype(float); al = np.broadcast_to(np.atleast_1d(al), mu.shape).astype(float)
        pmf += wm * np.exp(nb_logpmf_grid(grid, mu, al)).mean(0)
    c = np.cumsum(pmf); return np.minimum(c / max(c[-1], 1e-12), 1.0)

def twcrps(cdf, y, thr):
    k = np.arange(cdf.size); w = (k >= thr).astype(float)
    return float(np.sum(w * (cdf - (k >= y)) ** 2))

MEM = ["INGARCH-NB", "NB-GLM", "Renewal-NB(ρ)", "GRU-NB", "LSTM-NB", "BiLSTM-NB"]
def load_comps(name):
    f = os.path.join(CKPT, f"W_{name}.pkl".replace(" ", ""))
    return pickle.load(open(f, "rb"))["comps"] if os.path.exists(f) else None

C = {m: load_comps(m) for m in MEM} if os.path.isdir(CKPT) else {}
if C and all(v is not None for v in C.values()):
    t0 = time.time(); rows = []
    base = S[(S.model == "INGARCH-NB")][["h", "issue", "y", "thr80"]]
    specs = {**{m: [(m, 1.0)] for m in ["INGARCH-NB", "GRU-NB", "BiLSTM-NB", "NB-GLM", "Renewal-NB(ρ)"]},
             "ENS-Rata": [(m, 1 / 6) for m in MEM], "ENS-INGARCH+GRU": [("INGARCH-NB", 0.5), ("GRU-NB", 0.5)]}
    for r_ in base.itertuples():
        key = (r_.h, r_.issue)
        if not all(key in C[m] for m in MEM):
            continue
        G = int(max(r_.y, r_.thr80) * 4 + 200)
        for nm, parts in specs.items():
            cdf = mix_cdf([(*C[m][key], w) for m, w in parts], G)
            rows.append(dict(model=nm, h=r_.h, issue=r_.issue, twcrps=twcrps(cdf, r_.y, r_.thr80)))
    TW = pd.DataFrame(rows); TW["neg_tw"] = -TW.twcrps
    summ = TW.groupby(["h", "model"]).twcrps.mean().reset_index().sort_values(["h", "twcrps"])
    save_tab(summ.round(3), "V7_twCRPS_rerata")
    rr = []
    for m in ["ENS-Rata", "ENS-INGARCH+GRU", "GRU-NB", "BiLSTM-NB"]:
        for h in sorted(TW.h.unique()):
            a, b = pair(TW, m, "INGARCH-NB", h, "neg_tw"); r = dm_test(a, b, h); r.update(model=m, pembanding="INGARCH-NB", h=h); rr.append(r)
    V7 = pd.DataFrame(rr); V7["p_holm"] = holm(V7.p.values)
    save_tab(V7.round(4), "V7_DM_twCRPS")
    print(f"V7 selesai dalam {(time.time() - t0) / 60:.1f} menit")
else:
    print("V7 dilewati: checkpoint v2 tidak ditemukan di", CKPT,
          "\n→ Jalankan notebook ini dengan Drive yang sama seperti run v2 (folder hasil_dbd_v2/ckpt).")

# %% [markdown]
# ## V8 — Biaya komputasi

# %%
rows = []
for f in sorted(glob.glob(os.path.join(V2, "audit", "fitlog_W_*.csv"))):
    d = pd.read_csv(f); nm = os.path.basename(f)[len("fitlog_W_"):-4]
    rows.append(dict(model=nm, refit=len(d), total_menit=round(d.sec.sum() / 60, 2), detik_per_refit=round(d.sec.mean(), 2)))
V8 = pd.DataFrame(rows).sort_values("total_menit", ascending=False)
try:
    import torch.nn as nn
    def nparam(cell, bidir, hdn):
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell](1, hdn, num_layers=2, batch_first=True, bidirectional=bidir)
        return sum(p.numel() for p in rnn.parameters())
    P = {"BiLSTM-NB": nparam("lstm", True, 32), "LSTM-NB": nparam("lstm", False, 32), "GRU-NB": nparam("gru", False, 32),
         "GRU-NB[h=61]": nparam("gru", False, 61), "LSTM-NB[h=52]": nparam("lstm", False, 52)}
    V8["param_rekuren"] = V8.model.map(P)
except Exception:
    pass
save_tab(V8, "V8_biaya_komputasi")
print("Catatan: waktu tergantung perangkat (CPU/GPU) run v2; tulis spesifikasi perangkat di naskah.")

# %% [markdown]
# ## V9 — Bootstrap blok: seberapa pasti \"model terbaik\"?

# %%
B, BL = 2000, 8
rng = np.random.default_rng(SEED); rows = []
for h in sorted(S.h.unique()):
    L = aligned(S[S.h == h], MAIN).pivot_table(index="issue", columns="model", values="logs")[MAIN].dropna()
    X = L.values; n = len(X); nb = int(np.ceil(n / BL)); best = np.zeros(len(MAIN)); rank = np.zeros(len(MAIN))
    for _ in range(B):
        st = rng.integers(0, n - BL + 1, nb); idx = (st[:, None] + np.arange(BL)).ravel()[:n]
        mu = X[idx].mean(0); best[np.argmax(mu)] += 1; rank += stats.rankdata(-mu)
    for k, m in enumerate(MAIN):
        rows.append(dict(h=h, model=m, peluang_terbaik=best[k] / B, rerata_peringkat=rank[k] / B, skor_log=X[:, k].mean()))
V9 = pd.DataFrame(rows).sort_values(["h", "rerata_peringkat"]).round(3)
save_tab(V9, "V9_bootstrap_peringkat")
piv = V9.pivot(index="model", columns="h", values="peluang_terbaik").reindex(MAIN)
fig, ax = plt.subplots(figsize=(7, 5)); im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"h={h}" for h in piv.columns]); ax.set_yticks(range(len(MAIN))); ax.set_yticklabels(MAIN)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="k" if piv.values[i, j] < 0.6 else "w")
fig.colorbar(im, label="Peluang menjadi terbaik (skor log)"); ax.set_title("V9. Bootstrap blok (B=2000, panjang blok 8 minggu)")
save_fig(fig, "V9_peluang_terbaik")

# %% [markdown]
# ## V10 — Tabel naskah (Excel) & ekspor

# %%
def main_table(df, models):
    d = aligned(df, models + ["Klimatologi-NB"])
    s = d.groupby(["model", "h"]).agg(n=("logs", "size"), skor_log=("logs", "mean"), CRPS=("crps", "mean"),
                                      cakupan50=("cov50", "mean"), cakupan90=("cov90", "mean"),
                                      lebar50=("w50", "median"), lebar90=("w90", "median")).reset_index()
    s[["cakupan50", "cakupan90"]] *= 100
    return s.sort_values(["h", "skor_log"], ascending=[True, False]).round(3)

save_tab(main_table(S, MAIN), "N_Tabel_utama_mingguan", show=False)
if SM is not None:
    save_tab(main_table(SM, MAIN), "N_Tabel_bulanan_suplemen", show=False)
xl = os.path.join(OUT, "tabel_naskah_v3.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    for k, v in TABLES.items():
        v.to_excel(w, sheet_name=k[:31], index=False)
    for f in ["W_Tabel4_ablasi_iklim", "W_P7_RNN_iklim_dan_ukuran", "W_P8_sensitivitas_jendela_refit_anomali",
              "W_P6_variasi_benih_RNN", "W_P5_uji_kalibrasi", "Tabel1_ringkasan_data"]:
        p = os.path.join(V2, "tabel", f + ".csv")
        if os.path.exists(p):
            pd.read_csv(p).to_excel(w, sheet_name=("v2_" + f)[:31], index=False)
print("Excel:", xl)
zp = OUT.rstrip("/") + ".zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(OUT):
        for fn in fs:
            z.write(os.path.join(root, fn), os.path.relpath(os.path.join(root, fn), OUT))
print("Zip:", zp)

# %% [markdown]
# ## Tahap 12 — Ekspor semua hasil

# %%
zpath = os.path.join(OUTDIR, "..", os.path.basename(OUTDIR.rstrip("/")) + ".zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files_ in os.walk(OUTDIR):
        for fn in files_:
            if fn.endswith(".pkl"):
                continue
            z.write(os.path.join(root, fn), os.path.relpath(os.path.join(root, fn), OUTDIR))
print("Zip hasil:", os.path.abspath(zpath))
if IN_COLAB:
    from google.colab import files
    files.download(zpath)
