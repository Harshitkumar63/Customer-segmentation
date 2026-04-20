# Customer Segmentation Studio 🎯

An end-to-end **ML-powered customer segmentation** web application built with **Streamlit**, **scikit-learn**, and **Plotly**. Segment your customers using K-Means, DBSCAN, or Hierarchical Clustering — then explore interactive visualisations and auto-generated business insights.

---

## 📸 Features

| Feature | Description |
|---|---|
| **Multi-dataset support** | Mall Customers (2-D demographics) & Online Retail (RFM features) |
| **3 clustering algorithms** | K-Means, DBSCAN, Agglomerative Hierarchical |
| **Interactive controls** | Live parameter tuning via sidebar sliders |
| **Rich visualisation** | Plotly scatter plots + cluster distribution bar charts |
| **PCA toggle** | Optionally reduce high-dim data to 2-D before clustering |
| **Auto-insights** | Business-ready cluster descriptions generated automatically |
| **Download results** | One-click CSV export of clustered data |

---

## 🚀 Quick Start

### 1. Clone & navigate

```bash
cd customer-segmentation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
python -m streamlit run app.py
```

The app will open at [http://localhost:8501](http://localhost:8501).

---

## 📁 Project Structure

```
customer-segmentation/
├── Data/
│   ├── Mall_Customers.csv       # 200 customers — demographics
│   └── online_retail.csv        # ~540 k transactions — e-commerce
│
├── app.py                       # Streamlit UI & orchestration
├── clustering.py                # K-Means / DBSCAN / Hierarchical
├── preprocessing.py             # Data loading, cleaning, RFM engineering
├── utils.py                     # PCA, plotting, insight generation
├── requirements.txt
└── README.md
```

---

## 📊 Datasets

### Mall Customers
- 200 customers with **Annual Income** and **Spending Score**
- Great for demonstrating clear 2-D clustering

### Online Retail
- ~540 k transaction records from a UK retailer
- Preprocessed into **RFM** (Recency, Frequency, Monetary) features per customer
- Cleaning: null CustomerIDs removed, duplicates dropped, negative quantities filtered

---

## ⚙️ Algorithms Explained

### K-Means
Partitions data into **k** clusters by minimising within-cluster variance (inertia). Fast, scalable, but requires you to specify *k* upfront.

### DBSCAN
Density-based algorithm that discovers arbitrarily shaped clusters and labels sparse points as **noise**. Two key parameters: `eps` (neighbourhood radius) and `min_samples`.

### Hierarchical (Agglomerative)
Bottom-up approach that merges the closest pair of clusters until the desired count is reached. Uses **Ward linkage** (minimises variance). Produces well-balanced clusters without random initialisation.

---

## 🧠 Evaluation Metrics

| Metric | Description |
|---|---|
| **Silhouette Score** | Measures how similar a point is to its own cluster vs. nearest cluster (range -1 to 1; higher is better) |
| **Number of Clusters** | How many groups the algorithm found |
| **Inertia** | *(K-Means only)* Sum of squared distances to centroids |
| **Noise Points** | *(DBSCAN only)* Points not assigned to any cluster |

---

## 📦 Requirements

- Python ≥ 3.9
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- streamlit
- plotly

---

## 📜 License

This project is for educational and demonstration purposes.
