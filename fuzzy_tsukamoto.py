"""Modul perhitungan Fuzzy Inference System (FIS) Metode Tsukamoto
untuk studi kasus Pemilihan Kos-Kosan (lanjutan Project 1 SPK).
"""

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class FuzzyDomain:
    """Rentang domain [min_val, max_val] untuk fungsi keanggotaan linear."""

    min_val: float
    max_val: float


# Domain baku yang selaras dengan studi kasus Pemilihan Kos-Kosan
DEFAULT_DOMAINS: Dict[str, FuzzyDomain] = {
    "harga": FuzzyDomain(500_000, 2_500_000),   # Rupiah/bulan
    "jarak": FuzzyDomain(0.5, 4.0),           # km ke kampus
    "fasilitas": FuzzyDomain(1.0, 5.0),       # skala 1 (Dasar) - 5 (Sangat lengkap)
    "keamanan": FuzzyDomain(1.0, 5.0),        # skala 1 (Kurang aman) - 5 (Sangat aman)
    "kelayakan": FuzzyDomain(0.0, 100.0),     # skor rekomendasi 0 - 100
}

# Data awal 4 kos dari Project 1 (SAW)
DEFAULT_KOS_DATA: List[Dict] = [
    {
        "Kode": "A1",
        "Nama Kos": "Kos Valencia",
        "Harga (Rp)": 750_000,
        "Jarak (km)": 3.6,
        "Fasilitas (1-5)": 3.0,
        "Keamanan (1-5)": 3.0,
    },
    {
        "Kode": "A2",
        "Nama Kos": "Kos Macan Tutul",
        "Harga (Rp)": 1_000_000,
        "Jarak (km)": 2.3,
        "Fasilitas (1-5)": 5.0,
        "Keamanan (1-5)": 5.0,
    },
    {
        "Kode": "A3",
        "Nama Kos": "Kos Dirgantara",
        "Harga (Rp)": 750_000,
        "Jarak (km)": 0.7,
        "Fasilitas (1-5)": 1.0,
        "Keamanan (1-5)": 1.0,
    },
    {
        "Kode": "A4",
        "Nama Kos": "Kos Casa Kita",
        "Harga (Rp)": 2_200_000,
        "Jarak (km)": 1.7,
        "Fasilitas (1-5)": 5.0,
        "Keamanan (1-5)": 3.0,
    },
]


def linear_turun(x: float, x_min: float, x_max: float) -> float:
    """Fungsi keanggotaan linear turun dari 1 (di x_min) ke 0 (di x_max)."""
    if x <= x_min:
        return 1.0
    if x >= x_max:
        return 0.0
    return (x_max - x) / (x_max - x_min)


def linear_naik(x: float, x_min: float, x_max: float) -> float:
    """Fungsi keanggotaan linear naik dari 0 (di x_min) ke 1 (di x_max)."""
    if x <= x_min:
        return 0.0
    if x >= x_max:
        return 1.0
    return (x - x_min) / (x_max - x_min)


def fuzzifikasi(
    harga: float,
    jarak: float,
    fasilitas: float,
    keamanan: float,
    domains: Dict[str, FuzzyDomain] = DEFAULT_DOMAINS,
) -> Dict[str, Dict[str, float]]:
    """Menghitung derajat keanggotaan setiap variabel input."""
    dh = domains["harga"]
    dj = domains["jarak"]
    df = domains["fasilitas"]
    dk = domains["keamanan"]

    return {
        "harga": {
            "Murah": linear_turun(harga, dh.min_val, dh.max_val),
            "Mahal": linear_naik(harga, dh.min_val, dh.max_val),
        },
        "jarak": {
            "Dekat": linear_turun(jarak, dj.min_val, dj.max_val),
            "Jauh": linear_naik(jarak, dj.min_val, dj.max_val),
        },
        "fasilitas": {
            "Kurang": linear_turun(fasilitas, df.min_val, df.max_val),
            "Lengkap": linear_naik(fasilitas, df.min_val, df.max_val),
        },
        "keamanan": {
            "Kurang Aman": linear_turun(keamanan, dk.min_val, dk.max_val),
            "Sangat Aman": linear_naik(keamanan, dk.min_val, dk.max_val),
        },
    }


def generate_rules() -> List[Dict[str, str]]:
    """Menghasilkan 16 aturan fuzzy (2^4 kombinasi) berbasis prioritas kriteria."""
    rules: List[Dict[str, str]] = []
    kombinasi = product(
        ["Murah", "Mahal"],
        ["Dekat", "Jauh"],
        ["Lengkap", "Kurang"],
        ["Sangat Aman", "Kurang Aman"],
    )

    for idx, (h, j, f, k) in enumerate(kombinasi, start=1):
        # Skor prioritas selaras dengan bobot Project 1:
        # Harga (0.30), Jarak (0.30), Fasilitas (0.20), Keamanan (0.20)
        skor_kualitas = (
            (0.30 if h == "Murah" else 0.0)
            + (0.30 if j == "Dekat" else 0.0)
            + (0.20 if f == "Lengkap" else 0.0)
            + (0.20 if k == "Sangat Aman" else 0.0)
        )
        konsekuen = "Layak" if skor_kualitas >= 0.50 else "Kurang Layak"
        rules.append(
            {
                "Rule": f"R{idx}",
                "Harga": h,
                "Jarak": j,
                "Fasilitas": f,
                "Keamanan": k,
                "Output": konsekuen,
            }
        )
    return rules


FUZZY_RULES: List[Dict[str, str]] = generate_rules()


def inferensi_dan_defuzzifikasi(
    harga: float,
    jarak: float,
    fasilitas: float,
    keamanan: float,
    domains: Dict[str, FuzzyDomain] = DEFAULT_DOMAINS,
    rules: List[Dict[str, str]] = FUZZY_RULES,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict], float, str]:
    """Menjalankan seluruh tahapan Fuzzy Tsukamoto:
    1. Fuzzifikasi
    2. Evaluasi aturan (operator Zadeh: min) & pencarian z_i per aturan
    3. Defuzzifikasi rata-rata terbobot: sum(alpha_i * z_i) / sum(alpha_i)
    """
    mu = fuzzifikasi(harga, jarak, fasilitas, keamanan, domains)
    dz = domains["kelayakan"]
    rentang_z = dz.max_val - dz.min_val

    detail_aturan: List[Dict] = []
    total_alpha_z = 0.0
    total_alpha = 0.0

    for rule in rules:
        mu_h = mu["harga"][rule["Harga"]]
        mu_j = mu["jarak"][rule["Jarak"]]
        mu_f = mu["fasilitas"][rule["Fasilitas"]]
        mu_k = mu["keamanan"][rule["Keamanan"]]

        # Operator AND Zadeh -> min
        alpha = min(mu_h, mu_j, mu_f, mu_k)

        # Cari nilai crisp z_i dari fungsi keanggotaan monoton output
        if rule["Output"] == "Layak":
            # alpha = (z - z_min) / (z_max - z_min)
            z_i = dz.min_val + alpha * rentang_z
        else:
            # alpha = (z_max - z) / (z_max - z_min)
            z_i = dz.max_val - alpha * rentang_z

        alpha_z = alpha * z_i
        total_alpha_z += alpha_z
        total_alpha += alpha

        detail_aturan.append(
            {
                "Rule": rule["Rule"],
                "Harga": f"{rule['Harga']} ({mu_h:.4f})",
                "Jarak": f"{rule['Jarak']} ({mu_j:.4f})",
                "Fasilitas": f"{rule['Fasilitas']} ({mu_f:.4f})",
                "Keamanan": f"{rule['Keamanan']} ({mu_k:.4f})",
                "Output": rule["Output"],
                "Alpha-Predikat": alpha,
                "z_i": z_i,
                "Alpha * z_i": alpha_z,
            }
        )

    skor_akhir = total_alpha_z / total_alpha if total_alpha > 0 else 0.0
    kategori = kategori_kelayakan(skor_akhir)
    return mu, detail_aturan, skor_akhir, kategori


def kategori_kelayakan(skor: float) -> str:
    """Mengelompokkan skor akhir 0-100 ke label rekomendasi yang mudah dibaca."""
    if skor >= 70:
        return "Sangat Direkomendasikan"
    if skor >= 50:
        return "Direkomendasikan"
    if skor >= 35:
        return "Dipertimbangkan"
    return "Kurang Direkomendasikan"
