# 📧 Spam Email/SMS Classifier

A machine learning project that classifies messages as **Spam** or **Ham** (not spam) using NLP text preprocessing and a Naive Bayes classifier.

## 🔍 Overview
This project uses the classic SMS Spam Collection dataset to build a text classification model. It covers data cleaning, text preprocessing (tokenization, stopword removal, stemming), feature extraction (Bag of Words + TF-IDF), and model training/evaluation.

## 📊 Dataset
- Source: `spam.csv`
- Columns used: message text and label (spam/ham)
- Duplicates removed, labels encoded (0 = Ham, 1 = Spam)

## ⚙️ Tech Stack
- Python, Pandas, NumPy
- NLTK (tokenization, stopwords, stemming)
- Scikit-learn (CountVectorizer, TF-IDF, Naive Bayes, Logistic Regression)
- Matplotlib, Seaborn, WordCloud

## 🧹 Text Preprocessing
Each message is:
1. Lowercased
2. Tokenized
3. Filtered to keep only alphanumeric tokens
4. Stripped of stopwords and punctuation
5. Stemmed using Porter Stemmer

## 📈 Exploratory Data Analysis

**Class Distribution**
![Pie Chart](Images/Pie_Chart.png)

**Spam Word Cloud**
![Spam WordCloud](Images/Spam_.png)

**Ham Word Cloud**
![Ham WordCloud](Images/Ham_.png)

## 🤖 Model
- **Multinomial Naive Bayes** (final model)
- Logistic Regression tested for comparison
- Features: TF-IDF vectors from Bag-of-Words

## ✅ Results

**Confusion Matrix**
![Confusion Matrix](Images/confusion_matrix.png)

**Performance Metrics**
![Final Metrics](Images/final_metrics_graph.png)

| Metric | Score |
|--------|-------|
| Accuracy | 0.954 |
| Precision | 1.000 |
| Recall | 0.636 |
| F1 Score | 0.778 |

## 📁 Project Structure
```
Machine Learning/
├── Dataset/
│   └── spam.csv
├── Images/
├── Model/
│   ├── spam_model.pkl
│   ├── vectorizer.pkl
│   └── tfidf.pkl
├── Notebook/
│   └── Spam_Email_Classifier.ipynb
└── README.md
```

## 🚀 How to Use
```python
message = "Congratulations! You have won ₹1 lakh. Click here to claim."
transformed = transform_text(message)
vector_input = vectorizer.transform([transformed])
tfidf_input = tfidf.transform(vector_input)
prediction = model.predict(tfidf_input)
print("Spam" if prediction[0] == 1 else "Ham")
```

## 🙏 Acknowledgements
Built as part of a college ML subject project, with guidance from my subject teacher and ChatGPT.
