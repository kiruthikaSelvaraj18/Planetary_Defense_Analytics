
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
df=pd.read_csv('pha_dataset.csv')
print (df)
print(df.head())
print(df.info())
print (df.describe())
print (df.columns)
print (df.shape)
print (df.dtypes)
print (df.isnull().sum())
print (df['name'].value_counts())
print (df.duplicated().sum())
print (df.dtypes)
print (df["pha"].value_counts(dropna=False))
pha_df=df.dropna(subset=["pha"]).copy()
print(pha_df["pha"].value_counts(dropna=False))
print(pha_df.isnull().sum())
diameter_df=df.dropna(subset=["diameter"]).copy()
print (diameter_df["diameter"].value_counts(dropna=False))
print (diameter_df.isnull().sum())
diameter_df=diameter_df.drop(columns=["prefix"])
print (diameter_df.columns)
diameter_df=diameter_df.drop(columns=["name"])
print (diameter_df.columns)
diameter_df=diameter_df.drop(columns=["spkid","id","full_name","pdes","orbit_id"])
print (diameter_df.columns)
diameter_df=diameter_df.drop(columns=["diameter_sigma","sigma_e","sigma_a","sigma_q","sigma_i","sigma_om","sigma_w","sigma_ma","sigma_ad","sigma_n","sigma_tp","sigma_per"])
print (diameter_df.columns)
print (diameter_df["equinox"].value_counts(dropna=False))
diameter_df=diameter_df.drop(columns=["equinox"])
print (diameter_df.columns)
print (diameter_df["diameter"].min())
print (diameter_df["diameter"].max())
print (diameter_df["albedo"].min())
print (diameter_df["albedo"].max())
print (diameter_df["albedo"].isnull().sum())
print (diameter_df["H"].isnull().sum())
print (diameter_df.duplicated().sum())
print (diameter_df.nunique())
print (diameter_df["H"].describe())
diameter_df["H"].hist(bins=30)
plt.title("H Chart")
plt.xlabel("Absolute magnitude (H)")  
plt.ylabel("Number of asteroids")
plt.savefig("H_chart.png")
plt.show()
plt.figure()
diameter_df["diameter"].hist(bins=30, log=True)
plt.title("Asteroid Diameter")
plt.xlabel("Diameter (km)")  
plt.ylabel("Number of asteroids (log scale)")
plt.savefig("diameter_chart.png")
plt.show()
plt.figure()
diameter_df["albedo"].hist(bins=30)
plt.title("Asteroid Reflectivity")
plt.xlabel("Albedo")  
plt.ylabel("Number of asteroids")
plt.savefig("albedo_chart.png")
plt.show()
diameter_df.plot.scatter(x="H", y="diameter")
plt.title("Brightness and Diameter")
plt.savefig("brightness_diameter.png")
plt.show()
diameter_df.plot.scatter(x="H", y="diameter")
plt.title("Brightness and Diameter")
plt.yscale("log")
plt.ylabel("Diameter (km, log scale)")
plt.savefig("brightness_diameter.png")
plt.show()
diameter_df.plot.scatter(x="albedo", y="diameter")
plt.title("Reflectivity and Diameter")
plt.yscale("log")
plt.ylabel("Diameter (km, log scale)")
plt.savefig("albedo_diameter.png")
plt.show()
x=diameter_df[["H","albedo"]]
y=diameter_df["diameter"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split (x,y,test_size=0.15, random_state=42)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)
print (x_train.isnull().sum())
print (x_test.isnull().sum())
print (y_train.isnull().sum())
print (y_test.isnull().sum())
from sklearn.impute import SimpleImputer
imputer=SimpleImputer(strategy="median")
x_train_filled=imputer.fit_transform(x_train)
x_test_filled=imputer.transform(x_test)
from sklearn.linear_model import LinearRegression
lr_model=LinearRegression()
lr_model.fit(x_train_filled, y_train)
lr_pred=lr_model.predict(x_test_filled)
print (lr_pred[:5])
print (y_test.iloc[:5])
from sklearn.metrics import mean_absolute_error, mean_squared_error
lr_mae=mean_absolute_error(y_test, lr_pred)
print (lr_mae)
from sklearn.metrics import r2_score
lr_r2=r2_score(y_test,lr_pred)
print (lr_r2)
from sklearn.metrics import root_mean_squared_error
lr_rmse=root_mean_squared_error(y_test, lr_pred)
print (lr_rmse)
from sklearn.ensemble import RandomForestRegressor
rf_model=RandomForestRegressor(random_state=42)
rf_model.fit(x_train_filled, y_train)
rf_pred=rf_model.predict(x_test_filled)
print (rf_pred[:5])
print (y_test.iloc[:5])
from sklearn.metrics import mean_absolute_error
rf_mae=mean_absolute_error(y_test, rf_pred)
print (rf_mae)
from sklearn.metrics import r2_score
rf_r2=r2_score(y_test,rf_pred)
print (rf_r2)
from sklearn.metrics import root_mean_squared_error
rf_rmse=root_mean_squared_error(y_test, rf_pred)
print (rf_rmse)
from sklearn.ensemble import AdaBoostRegressor
ada_model=AdaBoostRegressor(random_state=42)
ada_model.fit(x_train_filled, y_train)
ada_pred=ada_model.predict(x_test_filled)
print (ada_pred[:5])
print (y_test.iloc[:5])
from sklearn.metrics import mean_absolute_error
ada_mae=mean_absolute_error(y_test, ada_pred)
print (ada_mae)
from sklearn.metrics import r2_score
ada_r2=r2_score(y_test, ada_pred)
print (ada_r2)
from sklearn.metrics import root_mean_squared_error
ada_rmse=root_mean_squared_error(y_test, ada_pred)
print (ada_rmse)

results={"Model":[ "Linear Regression", "Random Forest", "AdaBoost"],
         "MAE": [lr_mae,rf_mae,ada_mae],
          "R2":[lr_r2,rf_r2,ada_r2],
          "RMSE":[lr_rmse,rf_rmse,ada_rmse]}
comparison_df=pd.DataFrame(results)
print (comparison_df)

sorted_df=comparison_df.sort_values(by="R2",ascending=False)
print (sorted_df)

plt.figure()
plt.bar(sorted_df["Model"],sorted_df["R2"])
plt.title("Regression Model Comparison Chart")
plt.xlabel("Model")  
plt.ylabel("R2")
plt.savefig("model_comparison_chart.png")
plt.show()

min_val = y_test.min()
max_val = y_test.max()
print(min_val)
print(max_val)

plt.figure()
plt.scatter(y_test,rf_pred)
plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--")
plt.title("Actual vs Predicted Chart")
plt.xlabel("Actual Asteroid Diameters")  
plt.ylabel("Random Forest Predictions")
plt.savefig("prediction_chart.png")
plt.show()

residuals=y_test-rf_pred
print(residuals)

plt.figure()
plt.scatter(rf_pred,residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Asteroid Diameters (km)")
plt.ylabel("Residuals (km)")
plt.title("Residuals vs Predicted Asteroid Diameters")
plt.savefig("residual_plot.png")
plt.show()

absolute_residuals = residuals.abs()
print(absolute_residuals)

max_error = absolute_residuals.max()
print(max_error)

max_error_index = absolute_residuals.idxmax()
print(max_error_index)

actual_diameter = y_test.loc[max_error_index]
print(actual_diameter)

predicted_diameter = actual_diameter - residuals.loc[max_error_index]
print(predicted_diameter)

correlation = diameter_df[["H", "albedo", "diameter"]].corr()
print(correlation)

plt.figure()
sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f")
plt.title("Correlation Matrix")
plt.savefig("correlation_heatmap.png")
plt.show()

feature_importance = rf_model.feature_importances_
print(feature_importance)

importance_data = {
    "Feature": ["H", "albedo"],
    "Importance": feature_importance
}
importance_df = pd.DataFrame(importance_data)
print(importance_df)

plt.figure()
plt.bar(importance_df["Feature"], importance_df["Importance"])
plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.savefig("feature_importance.png")
plt.show()

from sklearn.pipeline import Pipeline
rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(random_state=42))
])
rf_pipeline.fit(x_train,y_train)
pipeline_pred = rf_pipeline.predict(x_test)
print(pipeline_pred)

pipeline_mae = mean_absolute_error(y_test,pipeline_pred)
print(pipeline_mae)

pipeline_rmse = mean_squared_error(y_test, pipeline_pred) ** 0.5
print(pipeline_rmse)

pipeline_r2 = r2_score(y_test,pipeline_pred)
print(pipeline_r2)

from sklearn.model_selection import GridSearchCV
param_grid = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [10, 20, None],
    "model__min_samples_leaf": [1, 2]
}
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="r2",
    n_jobs=1
)
grid_search.fit(x_train, y_train)
print(grid_search.best_params_)
print(grid_search.best_score_)

best_rf_pipeline = grid_search.best_estimator_
best_rf_pred = best_rf_pipeline.predict(x_test)
print(best_rf_pred)

best_rf_mae = mean_absolute_error(y_test, best_rf_pred)
print(best_rf_mae)
best_rf_rmse = mean_squared_error(y_test, best_rf_pred) ** 0.5
print(best_rf_rmse)
best_rf_r2 = r2_score(y_test, best_rf_pred)
print(best_rf_r2)

joblib.dump(best_rf_pipeline, "diameter_model.pkl")
loaded_diameter_model = joblib.load("diameter_model.pkl")
loaded_pred = loaded_diameter_model.predict(x_test)
print(loaded_pred)


