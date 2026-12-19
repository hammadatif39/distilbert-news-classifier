# Fine-Tuned NLP Text Classifier (DistilBERT News Classifier)
**IEEE LGU Student Branch — AI/ML Domain Final Capstone Project**

## Project Introduction
This project implements a Fine-Tuned NLP Text Classifier using Hugging Face's pretrained `distilbert-base-uncased` transformer model. It automatically categorizes news headlines and short articles into four topics (**World**, **Sports**, **Business**, and **Sci/Tech**) and provides an interactive Gradio web interface displaying predicted categories and confidence scores.

## Problem Statement
Media platforms and news aggregators process thousands of articles daily. Manually tagging and routing articles into categories is slow and error-prone. This application solves that by using a fine-tuned transformer model to classify incoming news text in real time.

## Dataset Information
* **Dataset:** [AG News (`fancyzhx/ag_news`)](https://huggingface.co/datasets/fancyzhx/ag_news) via Hugging Face Datasets
* **Classes (4):** World (0), Sports (1), Business (2), Sci/Tech (3)
* **Splits Used:** 4,000 training samples, 1,000 validation samples, and 1,000 test samples (stratified and balanced across all 4 classes after deduplication and whitespace cleaning).

## Technologies Used
* **Environment:** Google Colab (T4 GPU)
* **Model:** Pretrained DistilBERT (`distilbert-base-uncased`)
* **Libraries:** PyTorch, Hugging Face `transformers`, `datasets`, Pandas, Scikit-learn, Matplotlib, Seaborn, Gradio

## Evaluation Results (Test Set — 1,000 Samples)
* **Accuracy:** `89.50%` (0.8950)
* **Weighted Precision:** `89.61%` (0.8961)
* **Weighted Recall:** `89.50%` (0.8950)
* **Weighted F1-Score:** `89.50%` (0.8950)

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **World** | 0.90 | 0.88 | 0.89 | 250 |
| **Sports** | 0.97 | 0.96 | 0.96 | 250 |
| **Business** | 0.86 | 0.83 | 0.84 | 250 |
| **Sci/Tech** | 0.85 | 0.92 | 0.88 | 250 |

![Evaluation Results and Confusion Matrix](evaluation_results.png)

## Application Demo
![Gradio Demo 1 - Sci/Tech](gradio_demo_1.png)
![Gradio Demo 2 - Sports](gradio_demo_2.png)
![Gradio Demo 3 - Business](gradio_demo_3.png)

## How to Reproduce & Run
1. Open `distilbert_news_classifier.ipynb` in Google Colab.
2. Enable GPU acceleration via **Runtime > Change runtime type > T4 GPU**.
3. Click **Runtime > Run all** to install dependencies, download and clean the dataset, fine-tune DistilBERT, save the model to `./saved_distilbert_news_model`, evaluate test metrics, and launch the interactive Gradio UI.
4. To reload the saved model later:
   ```python
   from transformers import AutoTokenizer, AutoModelForSequenceClassification
   tokenizer = AutoTokenizer.from_pretrained("./saved_distilbert_news_model")
   model = AutoModelForSequenceClassification.from_pretrained("./saved_distilbert_news_model")
