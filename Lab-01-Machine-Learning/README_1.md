\# Laboratory Session 01 - Sentiment Analysis Using Traditional Machine Learning



\*\*Module:\*\* PUSL3205 - Large Language Models and Generative AI



\## Objective



The objective of this laboratory session was to practise basic Natural Language Processing (NLP) techniques by preprocessing text, converting reviews into numerical representations, training traditional machine learning models and evaluating their ability to classify positive and negative sentiment.



\## Tasks and Implementation



\### 1. Environment Setup



The practical was implemented using Python in a Jupyter notebook environment.



| Library | Purpose |

|---|---|

| Pandas | Dataset loading and manipulation |

| NumPy | Numerical operations |

| NLTK | Tokenization, stemming and lemmatization |

| Scikit-learn | Feature extraction, model training and evaluation |

| Matplotlib | Data visualization |

| Seaborn | Visualization styling |

| Joblib | Saving the trained model |



For local execution, the dependencies can be installed using:



```bash

python -m pip install pandas numpy nltk scikit-learn matplotlib seaborn joblib jupyter

```



Open `Lab\_01\_Sentiment\_Analysis.ipynb` in Google Colab or Jupyter Notebook and execute the cells in order.



\### 2. Dataset Loading



The \[UCI Sentiment Labelled Sentences dataset](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences) was used for this practical.



The original dataset contained 3,000 labelled reviews from three sources.



| Source | Negative | Positive | Total |

|---|---:|---:|---:|

| Amazon | 500 | 500 | 1,000 |

| IMDb | 500 | 500 | 1,000 |

| Yelp | 500 | 500 | 1,000 |

| Total | 1,500 | 1,500 | 3,000 |



Sentiment labels:



\- `0` – Negative

\- `1` – Positive



The dataset was downloaded and validated automatically within the notebook.



\### 3. Text Preprocessing



Following the Week 1 lecture, the following preprocessing techniques were applied or demonstrated:



\- Lowercase conversion.

\- Removal of punctuation, URLs, HTML tags and unnecessary characters.

\- Contraction expansion.

\- Whitespace normalization.

\- Tokenization.

\- Stop-word filtering.

\- Porter stemming.

\- WordNet lemmatization with part-of-speech tagging.



A `clean\_text` column was created to compare the original reviews with their preprocessed versions.



Negation words such as `not`, `no` and `never` were preserved during stop-word filtering to reduce the risk of changing the intended sentiment.



After removing unnecessary records and duplicates, 2,969 reviews remained.



\### 4. Exploratory Data Analysis



Positive and negative review examples were examined. Frequently occurring words were identified and visualized using bar charts.



Word frequency comparisons helped identify terms commonly associated with positive and negative sentiment.



\### 5. Dataset Splitting



The dataset was divided using a stratified 80:20 training and testing split.



| Partition | Records |

|---|---:|

| Training | 2,375 |

| Testing | 594 |

| Total | 2,969 |



A random seed of 42 was used for reproducibility. Duplicate cleaned reviews were prevented from appearing in both partitions.



\### 6. Text Representation



The text was converted into numerical features using:



\- Bag-of-Words (BoW).

\- Word unigrams and bigrams.

\- Term Frequency–Inverse Document Frequency (TF-IDF).

\- Character N-grams.



Bag-of-Words was implemented using `CountVectorizer`, following the Week 1 lecture.



The resulting training matrix contained 2,375 documents and 4,480 features.



\### 7. Model Training and Optimization



Logistic Regression was initially trained using Bag-of-Words as the traditional machine learning baseline.



Additional experiments compared Logistic Regression and Linear Support Vector Machine (SVM) using different text representations.



Five-fold stratified cross-validation and `GridSearchCV` were used to compare configurations and select model hyperparameters.



The selected model was a Linear SVM using combined word and character TF-IDF features, with a regularization parameter of `C = 0.5`.



\## Results and Evidence



\### Model Performance



The following results were obtained from the held-out test dataset.



| Model | Accuracy | Precision | Recall | F1 Score | Macro F1 |

|---|---:|---:|---:|---:|---:|

| Majority baseline | 50.00% | 0.5000 | 1.0000 | 0.6667 | 0.3333 |

| BoW + Logistic Regression | 80.98% | 0.8108 | 0.8081 | 0.8094 | 0.8098 |

| Word + Character TF-IDF + Linear SVM | 83.16% | 0.8316 | 0.8316 | 0.8316 | 0.8316 |



Precision, recall and F1 Score refer to the positive sentiment class.



The selected model achieved a cross-validation macro F1 score of 0.8366.



Among the lecture-based preprocessing comparisons, Stemmed BoW achieved the highest cross-validation macro F1 score of 0.8193.



\### Testing New Sentences



| Input Sentence | Predicted Sentiment |

|---|---|

| The staff were friendly and the experience was wonderful. | Positive |

| The product stopped working and was a complete waste of money. | Negative |

| I wasn't impressed with the service. | Negative |

| The movie was not bad at all. | Negative |

| Great, another broken product. | Positive |

| The room was clean but the service was awful. | Negative |



The predictions demonstrate successful classification of straightforward reviews alongside difficulties with negation, sarcasm and contextual meaning.



\### Supporting Evidence



The notebook contains the following experimental evidence:



\- Original and preprocessed text comparisons.

\- Positive and negative word frequency charts.

\- Bag-of-Words representation.

\- Cross-validation results.

\- Model performance comparison.

\- Classification report and confusion matrix.

\- Predictions on unseen sentences.

\- Misclassified review analysis.



Running the notebook also generates the `lab01\_evidence/` folder containing CSV results, visualizations and the trained sentiment analysis pipeline.



\[View Laboratory Notebook](Lab\_01\_Sentiment\_Analysis.ipynb)



\## Observations



The selected TF-IDF and Linear SVM configuration improved classification accuracy from 80.98% to 83.16% compared with the Bag-of-Words baseline.



However, the selected model still misclassified 100 out of 594 test reviews.



The practical demonstrated that traditional machine learning models can perform effectively on short reviews, although they struggle to understand sarcasm, complex negation and mixed sentiment.



Preserving important words during preprocessing and preventing duplicate records from appearing across training and testing partitions were important considerations.



The dataset only contained positive and negative labels, which limited the model's ability to represent neutral sentiment.



The additional TF-IDF and SVM experiments extended the laboratory requirements while maintaining the traditional machine learning approach introduced in Week 1.



\## Learning Outcomes



\- Understood basic Natural Language Processing techniques.

\- Applied text cleaning, tokenization, stemming and lemmatization.

\- Converted text into numerical representations using BoW, N-grams and TF-IDF.

\- Trained Logistic Regression and Linear SVM classifiers.

\- Applied stratified dataset splitting and cross-validation.

\- Evaluated models using accuracy, precision, recall, F1 and confusion matrices.

\- Tested sentiment classification on previously unseen sentences.

\- Identified limitations of traditional NLP techniques when interpreting contextual meaning.



