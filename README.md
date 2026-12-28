# ML Notebooks

Two machine learning projects from 2021, each as a single Jupyter notebook: one NLP model and one tabular recommender. Numbers below are copied from the saved notebook outputs.

## 1. COVID-19 news sentiment analysis

[`Covid_19 Sentiment Analysis.ipynb`](Covid_19%20Sentiment%20Analysis.ipynb)

Classifies the sentiment of 3,245 COVID-19 news texts.

- Text cleaning and tokenizing with Keras, then an embedding layer initialised from pre-trained **GloVe** vectors.
- Two models trained and compared on the same split:

| Model | Test accuracy |
|---|---|
| 1D convolutional network (CNN) | 75.5% |
| LSTM | 76.4% |

- Ends with predictions on new text using the LSTM model.

**Stack:** TensorFlow / Keras, GloVe, pandas, scikit-learn, matplotlib, seaborn.

## 2. College recommender

[`CollegeRecommender_System.ipynb`](CollegeRecommender_System.ipynb)

Takes a student's GRE, TOEFL, CGPA, SOP, LOR and research experience and suggests universities that fit.

1. **Admission chance:** a Random Forest regressor predicts the chance of admission from 500 student records (R² 0.79 on the test set, mean absolute percentage error 6.4%).
2. **College tier:** a Gaussian Naive Bayes classifier predicts which tier of college (A to I) the profile matches, at 87.2% test accuracy.
3. **Recommendation:** lists universities from that tier, or says so when the predicted chance is too low.

**Stack:** scikit-learn, pandas, NumPy, seaborn, matplotlib.

## Running the notebooks

```sh
pip install jupyter pandas numpy scikit-learn matplotlib seaborn tensorflow
jupyter notebook
```

The datasets (`raw_data.csv`, `student_dataset.csv`, `colleges.csv`) and the GloVe vectors are not stored in this repository, so the notebooks show their saved outputs but need those files to run again.

---

These are early projects. My current work is in Kubernetes infrastructure for databases and storage: **[harshsaple.dev](https://harshsaple.dev)**
