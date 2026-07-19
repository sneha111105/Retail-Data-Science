# Retail Sales Analysis and Sales Prediction

## Project Overview
This project performs an End-to-End Data Science pipeline analyzing Superstore retail sales data. It cleans and preprocesses the transaction records, performs Exploratory Data Analysis (EDA), saves illustrative charts, and trains a Random Forest regression model to predict sales volume.

## Folder Structure
```
Retail-Data-Science/
│── data/               # Input data (CSV files)
│── models/             # Trained serialized models (sales_model.pkl)
│── charts/             # Saved exploratory visualizations (PNG)
│── reports/            # Markdown reports (Business_Report.md)
│── src/                # Module scripts
│   ├── preprocess.py   # Data cleaning and feature engineering
│   ├── eda.py          # Descriptive statistical calculations
│   ├── model.py        # Model training and assessment
│   └── visualization.py# Plot generation routines
│── main.py             # Orchestrator running the whole workflow
│── requirements.txt    # Declared software requirements
│── README.md           # Documentation
└── .gitignore          # Git exclusion rules
```

## Technologies
- **Python 3**
- **pandas**
- **numpy**
- **matplotlib**
- **seaborn**
- **scikit-learn**
- **joblib**

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python main.py
   ```

## Results
- **Model Evaluation:** Detailed performance statistics (MAE, RMSE, R² Score) and generated visualizations will be saved to the `reports/` and `charts/` directories respectively.
