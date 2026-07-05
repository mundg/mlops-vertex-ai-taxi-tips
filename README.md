
# Serverless Taxi Tip Predictor via Vertex AI & KFP

## Overview

Transitioning from monolithic custom training scripts to an orchestrated MLOps architecture, I designed and deployed an end-to-end serverless training pipeline on **Vertex AI using Kubeflow Pipelines (KFP)**. I leveraged **Google BigQuery** to query and extract the underlying SQL dataset, a modular Directed Acyclic Graph (DAG) that isolates data preprocessing on lightweight CPU containers from XGBoost model training. By implementing this strategy, I optimized cloud resource costs and capitalized on KFP's native caching mechanisms for rapid iteration. 

Furthermore, I integrated **Vertex ML Metadata and Experiments** to automatically log model evaluation metrics and map the physical lineage between specific data snapshots and registered model versions, delivering a traceable, enterprise-ready ML lifecycle that replaces ad-hoc engineering with disciplined automation.

---

![Vertex AI Pipeline Graph](images/pipeline.png)

## Architecture & DAG Workflow

The workflow is broken into modular, single-responsibility containers to ensure hardware efficiency and robust execution caching:

```mermaid
graph LR
    A[(BigQuery SQL)] -->|Extract| B[CPU Preprocessing]
    B -->|Cached Dataset| C[GPU XGBoost Training]
    C -->|Trained Artifact| D[Evaluation & Registry]

    style A fill:#4285F4,stroke:#333,stroke-width:2px,color:#fff
    style B fill:#F4B400,stroke:#333,stroke-width:1px,color:#fff
    style C fill:#0F9D58,stroke:#333,stroke-width:2px,color:#fff
    style D fill:#DB4437,stroke:#333,stroke-width:1px,color:#fff

```

1. **Data Extraction:** Executes an optimized SQL query natively in **BigQuery** to pull relevant taxi features.
2. **Preprocessing:** Performs data cleaning and split operations using a lightweight CPU instance (`python:3.11-slim`).
3. **Model Training:** XGBoost
4. **Evaluation & Registration:** Analyzes performance metrics and conditionally registers the model to the **Vertex AI Model Registry**.

---

## MLOps & Lineage Capabilities

* **Automated Data Lineage:** Vertex ML Metadata tracks exactly which BigQuery data snapshot produced which specific model artifact inside Google Cloud Storage (GCS).
* **Cost Optimization (Heterogeneous Compute):** GPU billing is strictly limited to the training component runtime; upstream and downstream steps default to low-cost CPU resources.
* **Deterministic Caching:** Intelligently skips successful upstream components on re-runs if code logic or datasets remain unchanged, shrinking debugging turnaround times.

---

### Experiments and Metadata

![Vertex AI Experiments](images/experiments.png)
![Vertex AI Metadata](images/metadata.png)