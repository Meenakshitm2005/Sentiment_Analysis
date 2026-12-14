# Sentiment Analysis Using Machine Learning

## 📌 Project Overview

This project implements a complete Natural Language Processing (NLP) pipeline for sentiment analysis using machine learning.

The main objective is to classify text into positive and negative sentiments by implementing a custom Byte Pair Encoding (BPE) tokenizer, training custom word embeddings, and comparing the results with pre-trained GloVe embeddings.

## 🎯 Objectives

- Implement a custom subword tokenizer using Byte Pair Encoding (BPE) from scratch.
- Train the tokenizer using a sentiment analysis dataset.
- Generate custom word embeddings using Word2Vec.
- Build a machine learning model for sentiment classification.
- Compare custom embeddings with pre-trained GloVe embeddings.
- Evaluate model performance using standard classification metrics.

## 📂 Dataset

**Dataset:** Sentiment Analysis Dataset

- Total records: 80,000
- Input feature: Text
- Target variable: Sentiment

| Label | Meaning |
|---|---|
| 0 | Negative |
| 1 | Positive |

The dataset contains text samples labeled according to their sentiment.

## 🛠️ Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Regular Expressions
- Gensim
- spaCy
- Scikit-learn
- Matplotlib
- Seaborn

## ⚙️ Project Workflow

### 1. Data Preprocessing

- Loaded the sentiment analysis dataset.
- Checked missing values and class distribution.
- Converted text to lowercase.
- Removed URLs, HTML tags and special characters.
- Prepared cleaned text for tokenization.

### 2. Custom BPE Tokenizer

Implemented Byte Pair Encoding from scratch without using external tokenizer libraries.

The tokenizer:
- Identifies frequent adjacent character pairs.
- Merges the most frequent pairs iteratively.
- Builds a subword vocabulary.
- Converts sentences into subword tokens.

The learned vocabulary is saved in `subword_vocab.json`.

### 3. Custom Word Embeddings

Used the BPE-tokenized corpus to train Word2Vec embeddings.

Configuration:
- Embedding dimension: 100
- Context window: 5
- Minimum word frequency: 2
- Training epochs: 10
- Architecture: Skip-gram

The trained embeddings are saved in `custom_embeddings.vec`.

### 4. Sentiment Classification

- Converted each sentence into a numerical vector by averaging its token embeddings.
- Split the dataset into training and testing sets (80:20).
- Trained a Logistic Regression classifier.
- Predicted positive and negative sentiments.

### 5. Pre-trained Embedding Comparison

Used spaCy for tokenization and pre-trained GloVe 100-dimensional embeddings.

A second Logistic Regression classifier was trained using these embeddings to compare the two approaches.

### 6. Model Evaluation

Both models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The results are compared to understand the effectiveness of custom-trained and pre-trained embeddings.

## 📊 Performance Comparison

The project compares the following approaches:

| Approach | Tokenizer | Embeddings | Classifier |
|---|---|---|---|
| Custom Pipeline | Custom BPE | Custom Word2Vec | Logistic Regression |
| Pre-trained Pipeline | spaCy | GloVe | Logistic Regression |

Actual evaluation scores are available in `evaluation_results.json` and `model_comparison.csv`.

## 📁 Project Structure

```text
sentiment-analysis-ml/
│
├── sentiment_analysis.ipynb
├── subword_vocab.json
├── custom_embeddings.vec
├── custom_word2vec.model
├── bpe_tokenizer.pkl
├── custom_classifier.pkl
├── pretrained_classifier.pkl
├── evaluation_results.json
├── model_comparison.csv
├── README.md
└── requirements.txt
```

## 🚀 How to Run

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Open the notebook

Open `sentiment_analysis.ipynb` using Google Colab or Jupyter Notebook.

### Step 4: Upload the dataset

Upload `Sentiment_Analysis.csv` to the notebook environment.

### Step 5: Execute the notebook

Run all cells sequentially to:
- Train the BPE tokenizer.
- Generate custom embeddings.
- Train classification models.
- Evaluate and compare performance.

**Note:** Internet access is required to download the pre-trained GloVe embeddings.

## 📌 Key Learning Outcomes

- Understanding subword tokenization.
- Implementing BPE from scratch.
- Learning word representation using Word2Vec.
- Applying NLP techniques to sentiment classification.
- Working with pre-trained word embeddings.
- Evaluating and comparing machine learning models.

## 👩‍💻 Author

**Meenakshi TM**

B.Tech – Computer Science and Engineering (Artificial Intelligence)

## ⭐ Acknowledgement

This project was completed as part of the **µLearn – NLP in Practice, Task 13: Sentiment Analysis Using Machine Learning**.

**Task Hashtag:** `#cl-ai-sentiment`

---

*Built with Python and Machine Learning.*
