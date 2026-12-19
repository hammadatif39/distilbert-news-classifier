# Project Report: Fine-Tuned DistilBERT News Classifier
**Author:** Muhammad Hammad Atif  
**Domain:** IEEE LGU Student Branch — AI/ML Domain Final Capstone

## 1. Problem Statement
Automatically classifying news text into topical categories (*World*, *Sports*, *Business*, and *Sci/Tech*) enables scalable content routing, recommendation systems, and media analytics. Unlike traditional keyword-based models, pretrained transformer models capture deeper context and semantics across entire sentences.

## 2. Dataset Selection & Preprocessing
We used the publicly available **AG News** dataset (`fancyzhx/ag_news`) from Hugging Face Datasets. Raw entries were inspected for missing values, normalized for whitespace, and deduplicated. To ensure balanced training and rapid experimentation on a Google Colab T4 GPU, we constructed stratified splits of **4,000 training**, **1,000 validation**, and **1,000 test** samples (exact 25% balance per class).

## 3. Model Selection & Fine-Tuning Process
We selected **`distilbert-base-uncased`**, a distilled version of BERT that retains ~97% of BERT's language understanding capabilities while being 40% smaller and 60% faster.
* **Tokenization:** Text was tokenized using DistilBERT's WordPiece tokenizer with truncation at 128 tokens and dynamic padding (`DataCollatorWithPadding`).
* **Fine-Tuning Setup:** Trained using Hugging Face `Trainer` with PyTorch on a T4 GPU for **3 epochs**, learning rate **2e-5**, batch size **16**, weight decay **0.01**, and mixed-precision (`fp16`) training. The best checkpoint was automatically retained based on validation F1-score.

## 4. Evaluation Results
On the held-out test set of 1,000 unseen articles (250 per class), the fine-tuned model achieved:
* **Accuracy:** 89.50% (0.8950)
* **Weighted Precision:** 89.61% (0.8961)
* **Weighted Recall:** 89.50% (0.8950)
* **Weighted F1-Score:** 89.50% (0.8950)

Per-class performance was strongest on **Sports** (0.96 F1; 239/250 correct), followed by **World** (0.89 F1; 219/250 correct), **Sci/Tech** (0.88 F1; 230/250 correct), and **Business** (0.84 F1; 207/250 correct). The confusion matrix revealed that most misclassifications occurred between *Business* and *Sci/Tech* (32 Business articles predicted as Sci/Tech) and between *World* and *Business* (19 World articles predicted as Business), reflecting natural topical overlap in corporate technology and international economic news.

## 5. Application Interface & Conclusion
The saved fine-tuned model was integrated into an interactive **Gradio** web interface allowing users to enter any news headline or paragraph and immediately view the predicted topic, Softmax confidence score, and probability breakdown across all four classes. Fine-tuning DistilBERT proved highly effective, achieving nearly 90% accuracy with minimal training time.
