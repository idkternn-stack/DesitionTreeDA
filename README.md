# Environmental Risk & AQI Classification (Streamlit App)
**Kelompok 6 — IS388 Data Analysis Practicum (Week 13: Evaluation & Deployment)**

## Daftar File
- `train_model.ipynb` : Notebook pelatihan, evaluasi, analisis underfit/overfit, dan ekspor `model.pkl`.
- `model.pkl` : Model pipeline terlatih (Decision Tree & SVM untuk Skenario A, B, dan C).
- `app.py` : Aplikasi web interaktif menggunakan Streamlit.
- `environmental_impact_data.csv` : Dataset proyek (3.000 baris, 20 kolom).
- `requirements.txt` : Daftar library Python yang dibutuhkan.

## Cara Menjalankan di Lokal (Anaconda Prompt)
1. Masuk ke folder ini:
   ```bash
   cd path/ke/01_Classification_DecisionTree
   ```
2. Install library:
   ```bash
   pip install -r requirements.txt
   ```
3. (Opsional) Jalankan ulang `train_model.ipynb` (*Run All*) di Jupyter Notebook untuk membuat ulang `model.pkl`.
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Buka URL lokal di browser (biasanya `http://localhost:8501`).

## Cara Deploy ke Streamlit Community Cloud (Publik URL)
1. Buat repository baru di GitHub dan upload seluruh isi folder ini (`app.py`, `model.pkl`, `environmental_impact_data.csv`, `requirements.txt`, `train_model.ipynb`, `README.md`).
2. Buka https://share.streamlit.io dan login menggunakan akun GitHub.
3. Klik **Create app** -> pilih repository, branch `main`, dan main file path `app.py`.
4. Klik **Deploy!** dan salin link publik (`https://...streamlit.app`) ke laporan praktikum Week 13.
