# src/train_models.py
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def train_classical_models(X_train, y_train, X_val=None, y_val=None, save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)
    models = {}
    # Logistic
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    joblib.dump(lr, f"{save_dir}/logistic.pkl")
    models['logistic'] = lr

    # SVM (with probability=True for ROC)
    svm = SVC(kernel='rbf', probability=True, random_state=7)
    svm.fit(X_train, y_train)
    joblib.dump(svm, f"{save_dir}/svm.pkl")
    models['svm'] = svm

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=7)
    dt.fit(X_train, y_train)
    joblib.dump(dt, f"{save_dir}/decision_tree.pkl")
    models['decision_tree'] = dt

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, f"{save_dir}/random_forest.pkl")
    models['random_forest'] = rf

    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    joblib.dump(nb, f"{save_dir}/naive_bayes.pkl")
    models['naive_bayes'] = nb

    return models

def train_ann(X_train, y_train, X_val=None, y_val=None, save_path="models/ann.h5"):
    # simple ANN for binary classification
    model = Sequential()
    model.add(Dense(16, input_dim=X_train.shape[1], activation='relu'))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=30, batch_size=16, validation_data=(X_val,y_val) if X_val is not None else None, verbose=1)
    model.save(save_path)
    return model
