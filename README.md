# ☄️ Planetary Defense Analytics: Classifying and Predicting Asteroid Properties

## Project Overview

Planetary Defense Analytics is an end-to-end machine learning project designed to classify Potentially Hazardous Asteroids (PHAs) and predict asteroid diameters using physical and orbital properties.

The project includes data preprocessing, exploratory data analysis, feature engineering, machine learning, hyperparameter tuning, model evaluation, and an interactive Streamlit application.

## Project Objectives

- Classify potentially hazardous and non-hazardous asteroids.
- Predict asteroid diameters in kilometres.
- Handle imbalanced classification data using SMOTE.
- Compare multiple machine learning algorithms.
- Optimize model performance using hyperparameter tuning.
- Develop an interactive Streamlit application.

## Dataset

The project uses an asteroid dataset based on the NASA Small-Body Database.

- Dataset: `pha_dataset.csv`
- Classification records after removing missing target values: 938,603
- Potentially hazardous asteroids: 2,066
- Non-hazardous asteroids: 936,537
- Classification target: `pha`
- Regression target: `diameter`

The original dataset is excluded from this repository due to its large file size. To reproduce model training, obtain the original project dataset and place it in the project directory.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Plotly
- Streamlit
- GitHub

## Data Preprocessing

- Missing value analysis
- Duplicate record analysis
- Removal of unnecessary columns
- Removal of missing target values
- Median imputation
- Feature selection
- Target encoding
- Feature scaling where required
- Train-test splitting
- Cyclical feature engineering
- Class imbalance handling using SMOTE

## Exploratory Data Analysis

The following visualizations were developed to understand asteroid properties and model performance:

- Absolute magnitude distribution
- Diameter distribution
- Albedo distribution
- Orbital inclination distribution
- Eccentricity distribution
- PHA class distribution
- Correlation heatmaps
- Feature importance
- Actual versus predicted diameter
- Residual analysis
- Model performance comparison

## Case 1: PHA Classification

The classification model predicts whether an asteroid is potentially hazardous based on its orbital properties and absolute magnitude.

### Input Features

- Absolute Magnitude (H)
- Orbital Eccentricity (e)
- Semi-major Axis (a)
- Orbital Inclination (i)
- Longitude of Ascending Node (om)
- Argument of Perihelion (w)

Orbital angles are transformed into sine and cosine features.

### Machine Learning Models

- Logistic Regression
- Random Forest Classifier
- AdaBoost Classifier
- Class-weighted Logistic Regression
- Class-weighted Random Forest
- SMOTE Logistic Regression
- SMOTE Random Forest
- SMOTE AdaBoost

### Final Classification Model

SMOTE Random Forest Classifier

| Evaluation Metric | Result |
|---|---:|
| Recall | 87.42% |
| ROC-AUC | 0.9991 |
| Hazardous Asteroids Correctly Identified | 271 out of 310 |
| False Negatives | 39 |

The final model was selected based on its balance between precision, recall and F1 score. Recall is particularly important because failing to identify potentially hazardous asteroids can have significant consequences.

## Case 2: Asteroid Diameter Prediction

The regression model estimates asteroid diameters using physical properties.

### Input Features

- Absolute Magnitude (H)
- Albedo (Surface Reflectivity)

### Machine Learning Models

- Linear Regression
- Random Forest Regressor
- AdaBoost Regressor

### Model Comparison

| Model | R² Score | MAE (km) | RMSE (km) |
|---|---:|---:|---:|
| Linear Regression | 0.3219 | 2.7164 | 8.8104 |
| AdaBoost Regressor | 0.7712 | 3.5411 | 5.1179 |
| Random Forest Regressor | 0.9302 | 0.5330 | 2.8264 |
| Tuned Random Forest | 0.9313 | 0.5143 | 2.8046 |

### Final Regression Model

Tuned Random Forest Regressor

Best hyperparameters:

- n_estimators: 100
- max_depth: 10
- min_samples_leaf: 1

The tuned Random Forest model achieved the highest R² score and lowest MAE and RMSE among the evaluated regression models.

## Model Persistence

The final trained machine learning pipelines are saved using Joblib.

- `pha_model.pkl` — PHA Classification
- `diameter_model.pkl` — Diameter Prediction

Both saved models were reloaded and verified.

## Streamlit Application

The interactive Streamlit application contains four pages.

### Home

- Project overview
- Project objectives
- Final model performance metrics

### PHA Classification

- Orbital parameter inputs
- Hazard status prediction
- Estimated classification probabilities
- Interactive probability chart
- Input validation

### Diameter Prediction

- Absolute magnitude and albedo inputs
- Estimated diameter in kilometres and metres
- Interactive diameter prediction line chart

### Exit

- Session completion message

The absolute magnitude input is synchronized between the classification and regression pages using Streamlit session state.

## Project Structure

```text
Planetary-Defense-Analytics/
├── Asteroid.py
├── pha_classification.py
├── app.py
├── diameter_model.pkl
├── pha_model.pkl
├── requirements.txt
├── README.md
├── .gitignore
└── PNG visualization files
```

## Installation and Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

To reproduce model training using the original dataset:

```bash
python Asteroid.py
python pha_classification.py
```

## Live Application

[Launch Planetary Defense Analytics](https://planetary-defense-analytics-ks.streamlit.app/)

## Limitations

- Model predictions are estimates based on the available training data.
- The classification dataset is highly imbalanced.
- Diameter predictions may be less accurate for unusually large asteroids.
- Classification probabilities are not calibrated collision probabilities.
- The application is intended for educational and analytical purposes, not official planetary defense decisions.

## Future Enhancements

- Integration with live NASA asteroid data.
- Improved model calibration.
- Additional asteroid features.
- Interactive orbital visualizations.

## Conclusion

This project demonstrates the application of machine learning techniques to asteroid classification and diameter prediction. It combines data analysis, classification, regression, model optimization and interactive application development into an end-to-end machine learning solution.