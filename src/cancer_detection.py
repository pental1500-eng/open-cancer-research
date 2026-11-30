"""
Open Cancer Research
Initial cancer research classification utilities.

Research and educational use only.
"""

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def train_cancer_classifier(X, y, random_state=42):
"""
Train and evaluate a baseline cancer classification model.

X: numerical research features
y: binary labels (0 or 1)
"""

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.2,
random_state=random_state,
stratify=y
)

model = make_pipeline(
StandardScaler(),
LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))

return model


if __name__ == "__main__":
print("Open Cancer Research")
print("Cancer classification research module initialized.")
