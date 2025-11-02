#  IMDB Movie Review Sentiment Analysis using FastText & MLflow

This project demonstrates an end-to-end **Machine Learning pipeline** for **sentiment analysis** on the IMDB movie reviews dataset.  
It uses **pretrained FastText embeddings** for text vectorization and tracks all experiments using **MLflow** for transparency and comparison.

##  Project Overview

The model leverages **FastText embeddings** (`wiki-news-300d-1M.vec`) to convert each review into a vector representation by averaging the embeddings of its words. These numerical representations are then used to train machine learning classifiers such as:

- Logistic Regression  
- Linear SVM  
- Random Forest  

After training, each model’s performance is evaluated and compared using various metrics.

##  Model Performance Summary

The table below summarizes the metrics recorded via **MLflow** for each model.

| Model              | Accuracy | Precision | Recall | F1-score |
|--------------------|-----------|------------|---------|-----------|
| **Logistic Regression** | 0.8488 | 0.85 | 0.85 | 0.85 |
| **Linear SVM**          | 0.8546 | 0.85 | 0.86 | 0.85 |
| **XGBoost**             | 0.8405 | 0.84 | 0.84 | 0.84 |

**Best Performing Model:** 🔹 *Linear SVM* achieved the highest accuracy and recall among the three.

##  Experiment Tracking with MLflow

This project uses **MLflow** to manage and visualize experiments.

### MLflow is used to:
- Log model parameters (like vector size, classifier type, etc.)  
- Track metrics (Accuracy, Precision, Recall, F1-score)  
- Save trained model artifacts  
- Compare multiple model runs side by side  

### How it helps:
- Every training run is automatically recorded in MLflow.
- The MLflow dashboard provides a centralized view of performance metrics.
- You can easily identify which model performs best based on tracked results.


#### Model Comparison
![Model Comparison](images/comparison.png)

#### Precision  Curves
![Precision ](images/precision.png)

#### Recall  Curves
![Recall ](images/recall.png)

#### Accuracy Trend
![Accuracy Trend](images/accuracy.png)


#### t-SNE Embedding Visualization
![t-SNE Embeddings](images/tsne.png)
