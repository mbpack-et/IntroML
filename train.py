"""Trains the final model from our report (SVR) once and saves it to model.joblib."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from features import NUMERIC, prepare

df = pd.read_csv("student-por.csv", sep=";")
X = prepare(df.drop(columns=["absences"]))
y = df["absences"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ("scale", ColumnTransformer([("num", StandardScaler(), NUMERIC)], remainder="passthrough")),
    ("svr", SVR(kernel="rbf", C=300, epsilon=4, gamma=0.001)),
])

cv = cross_validate(model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=42),
                    scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
print("CV   RMSE %.3f  MAE %.3f  R2 %.3f" % (-cv["test_neg_root_mean_squared_error"].mean(),
      -cv["test_neg_mean_absolute_error"].mean(), cv["test_r2"].mean()))

model.fit(X_train, y_train)
p = model.predict(X_test)
print("Test RMSE %.3f  MAE %.3f  R2 %.3f" % (root_mean_squared_error(y_test, p),
      mean_absolute_error(y_test, p), r2_score(y_test, p)))
print("prediction range: %.2f to %.2f" % (p.min(), p.max()))

joblib.dump(model, "model.joblib")
