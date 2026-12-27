# 🧠 Alzheimer's Disease Prediction App (`zahaymar_ai`)

An interactive **Machine Learning web application** built with **Python** and **Streamlit** that predicts the likelihood of Alzheimer's disease using a trained **Gradient Boosting** classification model (`scikit-learn`).

---

## ✨ Features
- **Fast & Interactive UI:** Clean, easy-to-use web interface powered by Streamlit.
- **ML-Powered Predictions:** Uses a pre-trained serialized model (`alzheimer_gb_model.joblib`) built with `scikit-learn`.
- **Lightweight Deployment:** Optimized model size (`~264 KB`) for quick cloud deployment on Streamlit Community Cloud.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Web Framework:** Streamlit
- **Machine Learning:** Scikit-learn, Joblib
- **Data Processing:** Pandas, NumPy

---

## 📂 Project Structure
```text
zahaymar_ai/
├── app2.py                      # Main Streamlit application
├── alzheimer_gb_model.joblib    # Trained Gradient Boosting model
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
