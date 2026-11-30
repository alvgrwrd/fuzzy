"""Aplikasi Streamlit SPK Pemilihan Kos-Kosan menggunakan Fuzzy Inference System
Metode Tsukamoto (Project 2 - Sistem Pendukung Keputusan).
"""

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fuzzy_tsukamoto import (
    DEFAULT_DOMAINS,
    DEFAULT_KOS_DATA,
    FUZZY_RULES,
    FuzzyDomain,
    inferensi_dan_defuzzifikasi,
    linear_naik,
    linear_turun,
)

NAVY = "#0D3B56"
AMBER = "#F4A922"
TEAL = "#2E6F8E"
SLATE = "#64748B"

st.set_page_config(
    page_title="SPK Pemilihan Kos - Fuzzy Tsukamoto",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    f"""
    <style>
    .hero-box {{
        background: linear-gradient(135deg, {NAVY} 0%, #165173 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
        border-left: 6px solid {AMBER};
    }}
    .hero-box h1 {{
        margin: 0;
        font-size: 1.8rem;
        color: white;
    }}
    .hero-box p {{
        margin: 0.35rem 0 0 0;
        color: #E2E8F0;
        font-size: 0.95rem;
    }}
    .winner-card {{
        background-color: #FFFBEB;
        border: 2px solid {AMBER};
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def plot_membership_input(
    judul: str,
    satuan: str,
    domain: FuzzyDomain,
    label_turun: str,
    label_naik: str,
    nilai_input: float,
    mu_turun: float,
    mu_naik: float,
):
    """Membuat grafik kurva fungsi keanggotaan linear turun & naik beserta titik input."""
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    pad = (domain.max_val - domain.min_val) * 0.12
    xs = np.linspace(domain.min_val - pad, domain.max_val + pad, 300)
    y_turun = [linear_turun(x, domain.min_val, domain.max_val) for x in xs]
    y_naik = [linear_naik(x, domain.min_val, domain.max_val) for x in xs]

    ax.plot(xs, y_turun, color=AMBER, linewidth=2.2, label=label_turun)
    ax.plot(xs, y_naik, color=NAVY, linewidth=2.2, label=label_naik)

    ax.axvline(nilai_input, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Input: {nilai_input:g}")
    ax.scatter([nilai_input, nilai_input], [mu_turun, mu_naik], color="#DC2626", zorder=5, s=36)

    ax.set_title(f"{judul} ({satuan})", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_ylim(-0.08, 1.12)
    ax.set_ylabel("μ(x)", fontsize=9)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return fig


def plot_membership_output(domain: FuzzyDomain, skor_akhir: float):
    """Membuat grafik fungsi keanggotaan output monoton (Kurang Layak & Layak)."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    xs = np.linspace(domain.min_val, domain.max_val, 300)
    y_turun = [linear_turun(x, domain.min_val, domain.max_val) for x in xs]
    y_naik = [linear_naik(x, domain.min_val, domain.max_val) for x in xs]

    ax.plot(xs, y_turun, color=AMBER, linewidth=2.2, label="Kurang Layak")
    ax.plot(xs, y_naik, color=NAVY, linewidth=2.2, label="Layak")
    ax.axvline(skor_akhir, color="#16A34A", linestyle="--", linewidth=2.0, label=f"Output z = {skor_akhir:.2f}")

    ax.set_title("Fungsi Keanggotaan Output: Skor Kelayakan Kos (0–100)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Skor Kelayakan (z)", fontsize=9)
    ax.set_ylabel("μ(z)", fontsize=9)
    ax.set_ylim(-0.08, 1.12)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    return fig


def plot_ranking_chart(df_hasil: pd.DataFrame):
    """Membuat diagram batang skor akhir seluruh kandidat kos."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    df_sorted = df_hasil.sort_values("Skor Kelayakan", ascending=True)
    labels = [f"{row['Kode']} - {row['Nama Kos']}" for _, row in df_sorted.iterrows()]
    scores = df_sorted["Skor Kelayakan"].tolist()
    colors = [AMBER if i == len(scores) - 1 else NAVY for i in range(len(scores))]

    bars = ax.barh(labels, scores, color=colors, height=0.55)
    for bar, score in zip(bars, scores):
        ax.text(
            min(score + 1.5, 96),
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_xlim(0, 108)
    ax.set_xlabel("Skor Kelayakan Fuzzy Tsukamoto (0–100)", fontsize=9.5)
    ax.set_title("Perbandingan Skor Kelayakan Kos", fontsize=11, fontweight="bold", color=NAVY)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    fig.tight_layout()
    return fig


def build_domains_from_sidebar() -> Dict[str, FuzzyDomain]:
    """Mengambil konfigurasi domain batas fungsi keanggotaan dari sidebar."""
    st.sidebar.header("⚙️ Pengaturan Domain Fuzzy")
    st.sidebar.caption("Batas bawah & atas fungsi keanggotaan linear (monoton).")

    with st.sidebar.expander("Ubah Batas Variabel Input", expanded=False):
        h_min = st.number_input("Harga Murah (Rp)", min_value=200_000, max_value=2_000_000, value=500_000, step=50_000)
        h_max = st.number_input("Harga Mahal (Rp)", min_value=h_min + 100_000, max_value=5_000_000, value=2_500_000, step=100_000)

        j_min = st.number_input("Jarak Dekat (km)", min_value=0.1, max_value=3.0, value=0.5, step=0.1)
        j_max = st.number_input("Jarak Jauh (km)", min_value=j_min + 0.5, max_value=15.0, value=4.0, step=0.5)

        f_min = st.number_input("Fasilitas Kurang (1–5)", min_value=1.0, max_value=4.0, value=1.0, step=0.5)
        f_max = st.number_input("Fasilitas Lengkap (1–5)", min_value=f_min + 0.5, max_value=5.0, value=5.0, step=0.5)

        k_min = st.number_input("Keamanan Kurang (1–5)", min_value=1.0, max_value=4.0, value=1.0, step=0.5)
        k_max = st.number_input("Keamanan Sangat Aman (1–5)", min_value=k_min + 0.5, max_value=5.0, value=5.0, step=0.5)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **Tentang Metode Tsukamoto:**
        1. **Fuzzifikasi**: ubah nilai *crisp* ke derajat keanggotaan $\\mu \\in [0, 1]$.
        2. **Inferensi**: evaluasi 16 aturan dengan operator `min` ($\\alpha$-predikat) & cari nilai $z_i$.
        3. **Defuzzifikasi**: hitung rata-rata terbobot:
        $$z = \\frac{\\sum (\\alpha_i \\cdot z_i)}{\\sum \\alpha_i}$$
        """
    )

    return {
        "harga": FuzzyDomain(float(h_min), float(h_max)),
        "jarak": FuzzyDomain(float(j_min), float(j_max)),
        "fasilitas": FuzzyDomain(float(f_min), float(f_max)),
        "keamanan": FuzzyDomain(float(k_min), float(k_max)),
        "kelayakan": DEFAULT_DOMAINS["kelayakan"],
    }


def main():
    st.markdown(
        """
        <div class="hero-box">
            <h1>🏠 SPK Pemilihan Kos-Kosan — Metode Fuzzy Tsukamoto</h1>
            <p>Sistem Pendukung Keputusan (Project 2) • Lanjutan Studi Kasus Kos-Kosan (UPN "Veteran" Yogyakarta)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    domains = build_domains_from_sidebar()

    if "kos_df" not in st.session_state:
        st.session_state["kos_df"] = pd.DataFrame(DEFAULT_KOS_DATA)

    tab_rank, tab_detail, tab_sim, tab_rules = st.tabs(
        [
            "📊 Data & Perangkingan Kos",
            "🧮 Detail Perhitungan Tsukamoto",
            "🎛️ Simulasi Input Custom",
            "📜 Basis Aturan (16 Rules)",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Data & Perangkingan
    # ------------------------------------------------------------------
    with tab_rank:
        col_left, col_right = st.columns([1.2, 1], gap="large")

        with col_left:
            st.subheader("1. Data Alternatif Kos")
            st.caption("Data awal mengikuti Project 1 (SAW). Kamu bisa mengedit nilai atau menambah baris kos baru langsung di tabel.")
            edited_df = st.data_editor(
                st.session_state["kos_df"],
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "Harga (Rp)": st.column_config.NumberColumn(min_value=100_000, max_value=10_000_000, step=50_000, format="Rp %d"),
                    "Jarak (km)": st.column_config.NumberColumn(min_value=0.0, max_value=20.0, step=0.1, format="%.1f km"),
                    "Fasilitas (1-5)": st.column_config.NumberColumn(min_value=1.0, max_value=5.0, step=0.5),
                    "Keamanan (1-5)": st.column_config.NumberColumn(min_value=1.0, max_value=5.0, step=0.5),
                },
                key="editor_kos",
            )
            st.session_state["kos_df"] = edited_df

            if st.button("🔄 Reset ke 4 Kos Default (Project 1)"):
                st.session_state["kos_df"] = pd.DataFrame(DEFAULT_KOS_DATA)
                st.rerun()

        valid_df = edited_df.dropna(subset=["Nama Kos", "Harga (Rp)", "Jarak (km)", "Fasilitas (1-5)", "Keamanan (1-5)"]).copy()

        if valid_df.empty:
            st.warning("Masukkan minimal 1 data kos yang lengkap untuk dihitung.")
            return

        hasil_rows = []
        for _, row in valid_df.iterrows():
            _, _, skor, kategori = inferensi_dan_defuzzifikasi(
                harga=float(row["Harga (Rp)"]),
                jarak=float(row["Jarak (km)"]),
                fasilitas=float(row["Fasilitas (1-5)"]),
                keamanan=float(row["Keamanan (1-5)"]),
                domains=domains,
            )
            hasil_rows.append(
                {
                    "Kode": row.get("Kode", "-"),
                    "Nama Kos": row["Nama Kos"],
                    "Harga (Rp)": float(row["Harga (Rp)"]),
                    "Jarak (km)": float(row["Jarak (km)"]),
                    "Fasilitas": float(row["Fasilitas (1-5)"]),
                    "Keamanan": float(row["Keamanan (1-5)"]),
                    "Skor Kelayakan": round(skor, 2),
                    "Kategori": kategori,
                }
            )

        df_hasil = pd.DataFrame(hasil_rows).sort_values("Skor Kelayakan", ascending=False).reset_index(drop=True)
        df_hasil.insert(0, "Peringkat", range(1, len(df_hasil) + 1))

        with col_right:
            st.subheader("2. Hasil Perangkingan Fuzzy Tsukamoto")
            top = df_hasil.iloc[0]
            st.markdown(
                f"""
                <div class="winner-card">
                    <strong style="color:{NAVY}; font-size:1.05rem;">🏆 Rekomendasi Terbaik: {top['Kode']} — {top['Nama Kos']}</strong><br>
                    <span>Skor Kelayakan: <strong>{top['Skor Kelayakan']:.2f} / 100</strong> ({top['Kategori']})</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.pyplot(plot_ranking_chart(df_hasil), use_container_width=True)

        st.subheader("3. Tabel Rekapitulasi Ranking")
        st.dataframe(
            df_hasil.style.format({"Harga (Rp)": "Rp {:,.0f}", "Jarak (km)": "{:.1f}", "Skor Kelayakan": "{:.2f}"}),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 2: Detail Perhitungan Step-by-Step
    # ------------------------------------------------------------------
    with tab_detail:
        st.subheader("Bedah Perhitungan Step-by-Step (Metode Tsukamoto)")
        pilihan_list = [f"{r['Kode']} - {r['Nama Kos']}" for _, r in valid_df.iterrows()]
        pilihan = st.selectbox("Pilih Kos yang ingin dilihat rincian hitungannya:", pilihan_list)
        idx_pilih = pilihan_list.index(pilihan)
        row_pilih = valid_df.iloc[idx_pilih]

        h_val = float(row_pilih["Harga (Rp)"])
        j_val = float(row_pilih["Jarak (km)"])
        f_val = float(row_pilih["Fasilitas (1-5)"])
        k_val = float(row_pilih["Keamanan (1-5)"])

        mu, detail_aturan, skor_akhir, kategori = inferensi_dan_defuzzifikasi(
            h_val, j_val, f_val, k_val, domains=domains
        )

        # Langkah 1: Fuzzifikasi
        st.markdown("### Langkah 1: Fuzzifikasi (Derajat Keanggotaan)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Harga", f"Rp {h_val:,.0f}", f"Murah: {mu['harga']['Murah']:.3f} | Mahal: {mu['harga']['Mahal']:.3f}")
        c2.metric("Jarak", f"{j_val:.1f} km", f"Dekat: {mu['jarak']['Dekat']:.3f} | Jauh: {mu['jarak']['Jauh']:.3f}")
        c3.metric("Fasilitas", f"{f_val:.1f} / 5", f"Kurang: {mu['fasilitas']['Kurang']:.3f} | Lengkap: {mu['fasilitas']['Lengkap']:.3f}")
        c4.metric("Keamanan", f"{k_val:.1f} / 5", f"Kurang: {mu['keamanan']['Kurang Aman']:.3f} | Aman: {mu['keamanan']['Sangat Aman']:.3f}")

        g1, g2 = st.columns(2)
        with g1:
            st.pyplot(
                plot_membership_input("Harga Sewa", "Rp/bulan", domains["harga"], "Murah", "Mahal", h_val, mu["harga"]["Murah"], mu["harga"]["Mahal"]),
                use_container_width=True,
            )
            st.pyplot(
                plot_membership_input("Fasilitas", "Skala 1–5", domains["fasilitas"], "Kurang", "Lengkap", f_val, mu["fasilitas"]["Kurang"], mu["fasilitas"]["Lengkap"]),
                use_container_width=True,
            )
        with g2:
            st.pyplot(
                plot_membership_input("Jarak ke Kampus", "km", domains["jarak"], "Dekat", "Jauh", j_val, mu["jarak"]["Dekat"], mu["jarak"]["Jauh"]),
                use_container_width=True,
            )
            st.pyplot(
                plot_membership_input("Keamanan", "Skala 1–5", domains["keamanan"], "Kurang Aman", "Sangat Aman", k_val, mu["keamanan"]["Kurang Aman"], mu["keamanan"]["Sangat Aman"]),
                use_container_width=True,
            )

        # Langkah 2: Inferensi
        st.markdown("### Langkah 2: Inferensi (Evaluasi Aturan & Nilai $z_i$)")
        hanya_aktif = st.checkbox("Tampilkan hanya aturan yang aktif (α-predikat > 0)", value=True)
        df_aturan = pd.DataFrame(detail_aturan)
        if hanya_aktif:
            df_tampil = df_aturan[df_aturan["Alpha-Predikat"] > 0].copy()
        else:
            df_tampil = df_aturan.copy()

        st.dataframe(
            df_tampil.style.format({"Alpha-Predikat": "{:.4f}", "z_i": "{:.2f}", "Alpha * z_i": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        # Langkah 3: Defuzzifikasi
        st.markdown("### Langkah 3: Defuzzifikasi (Rata-Rata Terbobot)")
        sum_az = df_aturan["Alpha * z_i"].sum()
        sum_a = df_aturan["Alpha-Predikat"].sum()

        col_def1, col_def2 = st.columns([1.1, 1])
        with col_def1:
            st.latex(
                rf"z = \frac{{\sum (\alpha_i \cdot z_i)}}{{\sum \alpha_i}} = \frac{{{sum_az:.4f}}}{{{sum_a:.4f}}} = {skor_akhir:.2f}"
            )
            st.success(f"Hasil Akhir untuk **{pilihan}**: **{skor_akhir:.2f} / 100** (**{kategori}**)")
        with col_def2:
            st.pyplot(plot_membership_output(domains["kelayakan"], skor_akhir), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Simulasi Input Custom
    # ------------------------------------------------------------------
    with tab_sim:
        st.subheader("🎛️ Uji Coba / Simulasi Kos Baru Secara Interaktif")
        st.caption("Geser slider untuk mensimulasikan kondisi kos secara langsung saat demo presentasi.")

        sc1, sc2 = st.columns(2)
        with sc1:
            s_harga = st.slider("Harga Sewa per Bulan (Rp)", 500_000, 2_500_000, 1_000_000, step=50_000)
            s_jarak = st.slider("Jarak ke Kampus (km)", 0.5, 4.0, 1.5, step=0.1)
        with sc2:
            s_fasilitas = st.slider("Skor Fasilitas (1 = Dasar, 3 = +WiFi, 5 = +AC Lengkap)", 1.0, 5.0, 4.0, step=0.5)
            s_keamanan = st.slider("Skor Keamanan (1 = Tanpa CCTV, 3 = CCTV, 5 = +Penjaga)", 1.0, 5.0, 4.0, step=0.5)

        mu_s, detail_s, skor_s, kat_s = inferensi_dan_defuzzifikasi(
            float(s_harga), float(s_jarak), float(s_fasilitas), float(s_keamanan), domains=domains
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Skor Kelayakan (Tsukamoto)", f"{skor_s:.2f} / 100")
        m2.metric("Status Rekomendasi", kat_s)
        aktif_count = sum(1 for r in detail_s if r["Alpha-Predikat"] > 0)
        m3.metric("Aturan Aktif (α > 0)", f"{aktif_count} dari {len(detail_s)} aturan")

        st.pyplot(plot_membership_output(domains["kelayakan"], skor_s), use_container_width=True)

        with st.expander("Lihat Detail Aturan Aktif untuk Simulasi Ini"):
            df_sim_rules = pd.DataFrame(detail_s)
            df_sim_rules = df_sim_rules[df_sim_rules["Alpha-Predikat"] > 0]
            st.dataframe(
                df_sim_rules.style.format({"Alpha-Predikat": "{:.4f}", "z_i": "{:.2f}", "Alpha * z_i": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: Basis Aturan
    # ------------------------------------------------------------------
    with tab_rules:
        st.subheader("📜 Daftar 16 Aturan Fuzzy (Rule Base)")
        st.caption(
            "Konsekuen aturan disusun berdasarkan kombinasi prioritas kriteria dari Project 1 "
            "(Harga & Jarak berbobot 30%, Fasilitas & Keamanan berbobot 20%)."
        )
        rules_display = [
            {
                "Rule": r["Rule"],
                "Aturan IF-THEN": (
                    f"IF Harga {r['Harga']} AND Jarak {r['Jarak']} AND "
                    f"Fasilitas {r['Fasilitas']} AND Keamanan {r['Keamanan']} "
                    f"THEN Kelayakan {r['Output']}"
                ),
                "Konsekuen": r["Output"],
            }
            for r in FUZZY_RULES
        ]
        st.dataframe(pd.DataFrame(rules_display), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
