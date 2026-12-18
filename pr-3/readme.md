# 🚨 Risk Alert Classifier

## 📌 Project Overview

The **Risk Alert Classifier** is a Machine Learning project designed to identify customers who may have a high level of risk in digital banking. It uses customer-related information and transaction details to predict whether a customer belongs to the **Low Risk or High Risk** category.

In real-world banking, identifying high-risk customers is important because it helps banks pay attention to potentially risky activities and make better decisions. However, most banking datasets contain more low-risk customers than high-risk customers. This makes prediction difficult because a model may perform well overall but still fail to identify many high-risk customers.

To solve this problem, this project uses different data preprocessing methods, sampling techniques, classification algorithms, and hyperparameter tuning. Different models are compared to find the one that can identify high-risk customers more effectively.

## 🎯 Project Objectives

- Identify high-risk customers using Machine Learning.
- Understand and handle imbalanced datasets.
- Apply different sampling techniques to balance the data.
- Train and compare multiple classification algorithms.
- Improve model performance through hyperparameter tuning.
- Reduce false negative predictions.
- Select the most suitable model for risk classification.
- Deploy the final model using Streamlit.

## 🛠️ Technologies & Libraries Used

- **Python:** Used to develop the complete Machine Learning project.
- **Pandas & NumPy:** Used for data manipulation and numerical calculations.
- **Matplotlib & Seaborn:** Used to create graphs and understand patterns in the data.
- **Scikit-learn:** Used for preprocessing, model training, hyperparameter tuning, and evaluation.
- **Imbalanced-learn:** Used to apply sampling techniques for handling imbalanced data.
- **Pickle:** Used to save the trained model and preprocessing objects.
- **Streamlit:** Used to create an interactive web application for making predictions.

---

# ⚙️ Detailed Project Working

## 1. Data Loading and Understanding 🔍

First, the banking customer dataset is loaded into Python using Pandas. Before building a Machine Learning model, it is important to understand what information is available in the dataset.

The dataset is explored to check the number of rows and columns, understand the data types, identify missing values, and examine the target variable.

We also check how many customers belong to the Low Risk and High Risk categories. This helps us understand whether the dataset is balanced or imbalanced.

**What happens in this step?**

- Load the CSV dataset.
- Understand customer information and available features.
- Check missing values and duplicate records.
- Study numerical and categorical columns.
- Visualize the distribution of Low Risk and High Risk customers.

## 2. Data Preprocessing 🧹

After understanding the dataset, the next step is to prepare it for Machine Learning.

Real-world data is not always clean. Some columns may contain missing values, unnecessary information, or different types of data. Machine Learning algorithms need properly prepared input data to produce useful predictions.

In this project, a new feature is created using transaction dates to extract useful information. Unnecessary columns are removed because they do not contribute meaningfully to the prediction.

Missing numerical values are handled using KNN Imputer and Simple Imputer. Numerical features are scaled using StandardScaler so that their values are on a comparable scale.

Categorical features are converted into numerical form using One-Hot Encoding because most Machine Learning algorithms cannot directly process text categories.

Finally, the dataset is divided into training and testing sets. The training data is used to teach the model, while the testing data is used to check how well it performs on unseen records.

**Main preprocessing operations:**

- Feature creation and unnecessary column removal.
- Missing value treatment.
- Numerical feature scaling.
- Categorical feature encoding.
- Train-test splitting.

## 3. Handling Imbalanced Data ⚖️

One of the main challenges in this project is class imbalance.

For example, imagine a dataset containing 90% Low Risk customers and only 10% High Risk customers. A model may predict most customers as Low Risk and still achieve high accuracy. However, it may fail to identify many actual high-risk customers.

To overcome this problem, different sampling techniques are applied to the training data.

**Sampling techniques used:**

- **Random Under Sampling:** Reduces the number of majority-class records.
- **Random Over Sampling:** Increases the number of minority-class records by repeating existing samples.
- **SMOTE:** Creates synthetic samples for the minority class.
- **ADASYN:** Generates synthetic minority samples with more focus on difficult-to-learn examples.

After applying these techniques, their results are compared using Recall, F1 Score, and AUC.

The purpose is to find which sampling technique helps the model identify high-risk customers more effectively.

## 4. Model Training 🤖

Once the data is prepared, different classification algorithms are trained.

Each algorithm learns patterns from the training data and uses those patterns to classify customers into Low Risk or High Risk categories.

This project uses three classification algorithms:

**Logistic Regression:** A basic classification algorithm that estimates the probability of a customer belonging to a particular risk category.

**Decision Tree Classifier:** Makes predictions by following a sequence of decision rules based on customer features.

**Random Forest Classifier:** Combines multiple decision trees to make predictions. It can capture more complex patterns and often provides better stability than a single decision tree.

All three models are trained and evaluated so that their performance can be compared.

## 5. Hyperparameter Tuning 🎯

After training the models, the next step is to improve their performance.

Every Machine Learning algorithm has certain settings called hyperparameters. These settings control how the model learns from the data.

Instead of selecting these values randomly, this project uses hyperparameter tuning to find better combinations.

- **RandomizedSearchCV** is used for Logistic Regression.
- **GridSearchCV** is used for Decision Tree.
- **RandomizedSearchCV** is used for Random Forest.

Five-fold cross-validation is used during tuning. In this process, the training data is divided into five parts. The model is trained and validated multiple times using different combinations of these parts.

Recall is used as the scoring metric because identifying actual high-risk customers is an important objective of this project.

The best parameter combinations are selected based on their cross-validation performance.

## 6. Model Evaluation and Comparison 📊

After training and tuning, the models are evaluated to understand how accurately they classify customers.

Different evaluation metrics are used because accuracy alone cannot explain the complete performance of a model, especially when the dataset is imbalanced.

**Evaluation metrics:**

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many customers predicted as High Risk are actually High Risk.
- **Recall:** Measures how many actual High Risk customers are correctly identified.
- **F1 Score:** Balances Precision and Recall.
- **AUC:** Measures how well the model separates the two risk categories.
- **Confusion Matrix:** Shows correct and incorrect predictions for both classes.

Special attention is given to False Negatives. A False Negative occurs when an actual High Risk customer is incorrectly predicted as Low Risk.

In banking risk detection, missing such customers can be a serious concern. Therefore, Recall and False Negative values are considered important while selecting the final model.

ROC curves and confusion matrices are also used to understand and compare model performance.

## 7. Model Saving and Deployment 🚀

Once the best-performing model is selected, it is saved using Pickle so that it can be reused without training the model again.

The preprocessing pipeline and feature column information are also saved. This is important because new customer data must go through the same preprocessing steps used during model training.

A Streamlit application is developed to make the model easier to use.

The user can upload customer data through the application. The application processes the uploaded data, passes it to the trained model, and displays the predicted risk category.

The final output shows whether a customer is classified as Low Risk or High Risk.

This makes the project more practical because users can interact with the trained model through a simple web interface instead of running the complete Python code every time.

---

## 📁 Project Files

- `Risk Alert.csv` – Original customer dataset.
- `preprocessor.pkl` – Saved preprocessing pipeline.
- `risk_model.pkl` – Best-trained classification model.
- `feature_columns.pkl` – Saved input feature names.
- `app.py` – Streamlit web application.
- `README.md` – Project documentation.

## ▶️ How to Run the Project

**Step 1: Install the required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn streamlit
```

**Step 2: Run the Streamlit application**

```bash
streamlit run app.py
```

**Step 3: Use the application**

- Open the Streamlit application in your browser.
- Upload the customer dataset.
- The application processes the input data.
- The trained model predicts the risk category.
- View the Low Risk and High Risk predictions.

## 🏆 Conclusion

The Risk Alert Classifier demonstrates how Machine Learning can be used to identify potentially high-risk customers in digital banking.

The project starts with understanding and preprocessing customer data, followed by handling class imbalance using different sampling techniques. Multiple classification algorithms are trained, tuned, and compared using different evaluation metrics.

Finally, the best-performing model is saved and integrated into a Streamlit application for making predictions on new customer data.

Through this project, I learned how to work with imbalanced datasets, train classification models, perform hyperparameter tuning, evaluate model performance, and deploy a Machine Learning application.

**Developed using Python, Machine Learning & Streamlit ❤️**