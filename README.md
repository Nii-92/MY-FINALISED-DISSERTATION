# MY-FINALISED-DISSERTATION

# Explainable Machine Learning for Predicting Hospital Appointment No-Shows

## Project Overview

This project investigates the use of machine learning to predict patient appointment non-attendance (no-shows) using historical healthcare appointment data from Brazil.

Missed medical appointments can lead to inefficient use of healthcare resources, longer waiting times and reduced access to care. Predictive modelling can help healthcare administrators identify appointments with a higher likelihood of non-attendance and consider appropriate, supportive interventions.

The study develops and evaluates six machine learning algorithms, examines different class-imbalance handling strategies, and applies Explainable Artificial Intelligence (XAI) techniques to interpret the predictions of the selected model.

**The primary aim is to evaluate how effectively machine learning can identify potential appointment no-shows while maintaining a patient-grouped evaluation design.**

## Research Objectives

1. Prepare and preprocess the healthcare appointment dataset.
2. Engineer relevant patient and appointment-related predictors.
3. Address class imbalance using different training-data strategies.
4. Develop and compare six machine learning classifiers.
5. Evaluate model performance using multiple classification metrics.
6. Optimise selected models through cross-validation.
7. Interpret the final model using feature importance and SHAP.
8. Discuss the practical and ethical implications of predictive modelling in healthcare.

## Dataset

The project uses the publicly available **Medical Appointment No Shows** dataset, accessed through Kaggle.

- **Dataset:** Medical Appointment No Shows
- **Original records:** 110,527 appointments
- **Final cleaned records:** 110,521 appointments
- **Original context:** Brazilian healthcare appointments
- **Target variable:** No-show
- **Prediction task:** Binary classification

The target variable distinguishes between patients who attended their scheduled appointments and those who did not.

### Final Predictors

Fourteen predictors were used:

| Category | Variables |
|---|---|
| Demographic | Age, Gender, Neighbourhood |
| Socioeconomic | Scholarship |
| Health-related | Hypertension, Diabetes, Alcoholism, HasHandicap |
| Reminder | SMS_received |
| Appointment scheduling | WaitingDays, ScheduledWeekday, AppointmentWeekday, ScheduledHour, SameDayAppointment |

PatientId was used only for patient grouping during data splitting and was excluded from the predictive features. AppointmentID was also excluded.

## Methodology

The research follows a quantitative, experimental machine learning approach.

### 1. Data Cleaning and Preparation

The dataset was examined for invalid values, missing observations, duplicate records and inconsistencies. Appointment scheduling features were engineered from the original date and time information.

### 2. Exploratory Data Analysis

Exploratory analysis was conducted to investigate:

- Class distribution and no-show prevalence.
- Appointment waiting times.
- Patient and appointment characteristics.
- Relationships between selected predictors and non-attendance.

### 3. Patient-Grouped Data Splitting

A stratified patient-grouped hold-out approach was used to prevent records belonging to the same patient from appearing in both the training and test datasets.

| Dataset | Appointments |
|---|---:|
| Training | 88,299 |
| Testing | 22,222 |
| Total cleaned data | 110,521 |

Five-fold StratifiedGroupKFold cross-validation was used within the training data for the primary model comparison.

### 4. Machine Learning Algorithms

Six classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbours (KNN)
5. Gradient Boosting
6. XGBoost

### 5. Class-Imbalance Strategies

The following approaches were investigated:

- No resampling.
- Random Oversampling.
- Synthetic Minority Over-sampling Technique for Nominal and Continuous features (SMOTENC).
- Class weighting, where supported by the selected algorithm.

Resampling was restricted to model-development data and incorporated into the relevant modelling pipelines.

### 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)

Average Precision was used as the primary model-selection metric because the no-show class represents the minority outcome.

### 7. Hyperparameter Optimisation

RandomizedSearchCV was used for secondary hyperparameter optimisation of the selected configurations. The search used five parameter combinations and five-fold cross-validation, with Average Precision as the scoring metric.

### 8. Explainable AI

SHAP (SHapley Additive exPlanations) was applied to interpret the final selected XGBoost model.

The analysis examined the contribution of individual predictors to model predictions and provided a global view of feature importance.

A reproducible sample of 2,000 held-out test observations was used for the SHAP analysis.

## Key Experimental Results

The selected final configuration was **XGBoost with Random Oversampling**.

### Final Test Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 0.6192 |
| Precision | 0.3169 |
| Recall | 0.7593 |
| F1-score | 0.4472 |
| ROC-AUC | 0.7340 |
| Average Precision | 0.3783 |

### Confusion Matrix

| Actual Class | Predicted Attended | Predicted No-show |
|---|---:|---:|
| Attended | 10,336 | 7,378 |
| No-show | 1,085 | 3,423 |

The final model achieved a recall of approximately 75.93%, indicating that it identified a substantial proportion of actual no-show appointments.

However, its precision of approximately 31.69% indicates that many appointments flagged as potential no-shows were ultimately attended. This trade-off is important when considering how predictions might be used in practice.

## Explainability Findings

The SHAP analysis identified several influential predictors, including:

- Neighbourhood
- ScheduledWeekday
- HasHandicap
- Age
- AppointmentWeekday
- WaitingDays
- ScheduledHour

These findings describe how the fitted model uses the available variables when generating predictions. They should not be interpreted as evidence that the variables cause patients to miss appointments.

## Technology Stack

The project uses the following tools and technologies:

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- SHAP

## Repository Structure

A suggested repository structure is:

```text
hospital-appointment-no-show-prediction/
│
├── README.md
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── My_New_experiment_for_dissertation.ipynb
│
├── figures/
│   ├── exploratory_analysis/
│   ├── model_evaluation/
│   └── shap_analysis/
│
├── results/
│   ├── model_comparison/
│   └── final_evaluation/
│
├── dissertation/
│   └── Revised_Dissertation_Final.docx
│
└── requirements.txt
```

The structure above is a suggested organisation. Include only folders and files that are actually present in the published repository.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the Project

```bash
cd YOUR-REPOSITORY
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux/macOS**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap jupyter
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the experiment notebook and execute the cells in their intended order.

**Note:** The full cross-validation and hyperparameter optimisation workflow may require substantial computational resources and time. The reported results correspond to the saved experiment outputs.

## Limitations

This research has several limitations:

1. The dataset represents a specific Brazilian healthcare context, so the results may not generalise to other healthcare systems.
2. The available predictors are limited to information contained in the dataset.
3. The dataset does not provide complete information about all patient circumstances that may influence attendance.
4. The model's precision indicates that false-positive predictions remain substantial.
5. SHAP explains model behaviour but does not establish causal relationships.
6. The study does not implement a live hospital appointment management system or experimentally test interventions designed to reduce no-shows.
7. SMS delivery timing and availability at the exact prediction point require further operational validation.

## Ethical Considerations

The model is intended as a decision-support research tool rather than an automated decision-maker.

Potential applications should prioritise supportive interventions, such as appointment reminders and confirmation requests. Predictions should not be used independently to cancel appointments, penalise patients or restrict access to healthcare.

Responsible implementation requires attention to privacy, fairness, transparency and human oversight.

## Conclusion

This project demonstrates the application of explainable machine learning to hospital appointment no-show prediction.

By comparing six algorithms, investigating class-imbalance strategies, using patient-grouped testing and applying SHAP explanations, the study provides an experimental assessment of predictive modelling for appointment management.

The findings suggest that XGBoost with Random Oversampling can identify a substantial proportion of missed appointments, although the precision-recall trade-off must be considered before any operational use.

## Dataset Citation

JoniHoppen (2017). *Medical Appointment No Shows*. Kaggle.

https://www.kaggle.com/datasets/joniarroba/noshowappointments


colab: https://github.com/Nii-92/MY-FINALISED-DISSERTATION

## Author

**Enoch Nii Dodoo**  
BSc Data Science, AI and Digital Business  
GISMA University of Applied Sciences

## Academic Project

This repository supports a bachelor's dissertation on explainable machine learning for predicting patient appointment non-attendance.
