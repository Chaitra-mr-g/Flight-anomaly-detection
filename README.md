# Flight Anomaly Detection (Advanced) ✈️

## Overview
An end-to-end machine learning pipeline to detect anomalies in flight data, inspired by real-world aerospace data systems.

## Key Features
- Data preprocessing & scaling
- Feature engineering
- Unsupervised anomaly detection (Isolation Forest)
- Model comparison capability
- Visualization & EDA

## Architecture
- Modular pipeline (src/)
- Notebook for EDA
- Model persistence

## Feature Engineering
- Speed to altitude ratio
- Temperature-pressure interaction

## Model
Isolation Forest for anomaly detection

## Results
- Detected abnormal flight conditions
- High vibration + abnormal altitude patterns flagged

## Future Scope
- Real-time anomaly detection
- Deployment using Flask/FastAPI
- Dashboard using Streamlit

## Tech Stack
Python, Pandas, Scikit-learn, Matplotlib, Seaborn

## Run

```bash
pip install -r requirements.txt
python main.py