import streamlit as st
import pandas as pd
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    precision_score,
    recall_score,
)
import matplotlib.pyplot as plt


# Loading and Preparing Data

@st.cache_data
def load_data():
    data = pd.read_csv("mushrooms.csv")
    labelencoder = LabelEncoder()
    for col in data.columns:
        data[col] = labelencoder.fit_transform(data[col])
    return data


@st.cache_data
def split_data(df):
    y = df["type"].values.copy()   # ensures writeable array
    X = df.drop(columns=["type"]).values.copy()
    return train_test_split(X, y, test_size=0.3, random_state=0)


# Plotting Utilities

def plot_metrics(model, metrics_list, X_test, y_test, class_names):
    if "Confusion Matrix" in metrics_list:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=class_names, ax=ax)
        st.pyplot(fig)

    if "ROC Curve" in metrics_list:
        st.subheader("ROC Curve")
        fig, ax = plt.subplots()
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
        st.pyplot(fig)

    if "Precision-Recall Curve" in metrics_list:
        st.subheader("Precision-Recall Curve")
        fig, ax = plt.subplots()
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax)
        st.pyplot(fig)



# Main

def main():
    st.title("Binary Classification Web App")
    st.markdown("Are your mushrooms **edible or poisonous**?🍄")

    st.sidebar.title("Binary Classification Web App")
    st.sidebar.markdown("Are your mushrooms **edible or poisonous**?🍄")
    st.sidebar.markdown("Choose Classifier")

    # Load data
    df = load_data()
    class_names = ["edible", "poisonous"]
    X_train, X_test, y_train, y_test = split_data(df)

    # Sidebar - Classifier selection
    classifier = st.sidebar.selectbox(
        "Select Classifier",
        ("Support Vector Machine (SVM)", "Logistic Regression", "Random Forest"),
    )

    metrics = st.sidebar.multiselect(
        "Metrics to plot",
        ("Confusion Matrix", "ROC Curve", "Precision-Recall Curve"),
    )

 
    # Support Vector Machine

    if classifier == "Support Vector Machine (SVM)":
        st.sidebar.subheader("🛠️ Hyperparameters")
        C = st.sidebar.number_input("C (Regularization)", 0.01, 10.0, step=0.01, value=1.0)
        kernel = st.sidebar.radio("Kernel", ("rbf", "linear"))
        gamma = st.sidebar.radio("Gamma (Kernel Coefficient)", ("scale", "auto"))

        if st.sidebar.button("Run Classification"):
            model = SVC(C=C, kernel=kernel, gamma=gamma, probability=True)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            st.subheader("💡 Support Vector Machine (SVM) Results")
            st.write("Accuracy:", round(model.score(X_test, y_test), 2))
            st.write("Precision:", round(precision_score(y_test, y_pred), 2))
            st.write("Recall:", round(recall_score(y_test, y_pred), 2))


            plot_metrics(model, metrics, X_test, y_test, class_names)


    # Logistic Regression

    elif classifier == "Logistic Regression":
        st.sidebar.subheader("🛠️ Hyperparameters")
        C = st.sidebar.number_input("C (Regularization)", 0.01, 10.0, step=0.01, value=1.0)
        max_iter = st.sidebar.slider("Max Iterations", 100, 500, value=200)

        if st.sidebar.button("Run Classification"):
            model = LogisticRegression(C=C, penalty="l2", max_iter=max_iter)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            st.subheader("💡 Logistic Regression Results")
            st.write("Accuracy:", round(model.score(X_test, y_test), 2))
            st.write("Precision:", round(precision_score(y_test, y_pred), 2))
            st.write("Recall:", round(recall_score(y_test, y_pred), 2))


            plot_metrics(model, metrics, X_test, y_test, class_names)


    # Random Forest

    elif classifier == "Random Forest":
        st.sidebar.subheader("🛠️ Hyperparameters")
        n_estimators = st.sidebar.slider("Number of Trees", 100, 1000, step=50, value=200)
        max_depth = st.sidebar.slider("Max Depth", 1, 20, value=10)
        bootstrap = st.sidebar.radio("Bootstrap Samples", (True, False))

        if st.sidebar.button("Run Classification"):
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                bootstrap=bootstrap,
                n_jobs=-1,
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            st.subheader("💡 Random Forest Results")
            st.write("Accuracy:", round(model.score(X_test, y_test), 2))
            st.write("Precision:", round(precision_score(y_test, y_pred), 2))
            st.write("Recall:", round(recall_score(y_test, y_pred), 2))


            plot_metrics(model, metrics, X_test, y_test, class_names)


    # Raw Data

    if st.sidebar.checkbox("Show Raw Data"):
        st.subheader("🍄 Mushroom Dataset")
        st.write(df)
        st.markdown(
            "Source: [UCI Mushroom Dataset]"
            "(https://archive.ics.uci.edu/ml/datasets/Mushroom)"
        )


if __name__ == "__main__":
    main()
