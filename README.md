# IoT Sensor Data Clustering for Anomaly Detection

![Dashboard Demo](demo.gif)

An unsupervised machine learning pipeline that detects operational anomalies in industrial water pump sensor data — without ever using labeled data during training.

---

## Overview

Raw telemetry from 51 IoT sensors is compressed into 2D via PCA, then clustered using K-Means and DBSCAN. The discovered clusters align almost perfectly with the ground truth failure labels (`NORMAL` / `BROKEN` / `RECOVERING`), validating unsupervised learning as a viable strategy for predictive maintenance.

---

## Key Features

- **Two algorithms compared** — K-Means for state segmentation, DBSCAN for explicit anomaly flagging
- **Elbow Method** to determine optimal k — confirmed at k=3, matching the pump's three real operational states
- **Silhouette Score of 0.8180** — indicating highly well-separated, meaningful clusters
- **346 anomalies flagged** by DBSCAN on a 15k-point sample, corresponding to real failure events
- **Interactive HTML dashboard** — upload `sensor.csv` and run live K-Means / DBSCAN in the browser with no server required; all ML (PCA, clustering, silhouette) runs client-side in JavaScript

---

## Tech Stack

- **Core ML:** `scikit-learn` (K-Means, DBSCAN, PCA, StandardScaler)
- **Data:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Dashboard:** Vanilla JS + Plotly.js (runs entirely in the browser)

---

## Getting Started

**1. Get the dataset**

Download `sensor.csv` from [Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) and place it in the project root.

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the notebook**

```bash
jupyter notebook projectcode_commented.ipynb
```

**4. Open the dashboard**

Open `dashboard.html` directly in any browser — no server needed. Upload `sensor.csv` via the sidebar to run the full analysis on real data, or explore the demo mode immediately on load.

---

## Project Structure

```
├── projectcode_commented.ipynb   # Step-by-step ML pipeline with full commentary
├── dashboard.html                # Interactive browser dashboard (no Python needed)
├── requirements.txt
├── .gitignore
└── README.md
```

> `sensor.csv` is not tracked — download separately from Kaggle.
