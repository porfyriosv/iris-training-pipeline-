import argparse
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train(C=1.0, model_type="logreg"):
    """
    Trains an Iris classification pipeline based on the selected model type.
    
    Args:
        C (float): Regularization strength (only for LogisticRegression).
        model_type (str): 'logreg' for Logistic Regression or 'rf' for Random Forest.
    """
    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame
    y = df["target"]
    X = df[iris.feature_names]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Select the classifier based on user input
    if model_type == "logreg":
        print(f"Training Logistic Regression with C={C}...")
        classifier = LogisticRegression(max_iter=1000, C=C)
    elif model_type == "rf":
        print("Training Random Forest...")
        # C parameter is ignored for Random Forest
        classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Define the pipeline
    model_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", classifier)
        ]
    )

    # Train
    model_pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = model_pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Model: {model_type} | Test accuracy: {acc:.3f}")

    joblib.dump(model_pipeline, "iris_model.pkl")
    
    return acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Argument for Regularization (LogReg only)
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Regularization strength for LogisticRegression (ignored for RF)",
    )
    
    # New Argument for Model Selection
    parser.add_argument(
        "--model",
        type=str,
        default="logreg",
        choices=["logreg", "rf"],
        help="Model to use: 'logreg' (Logistic Regression) or 'rf' (Random Forest)",
    )

    args = parser.parse_args()

    train(C=args.C, model_type=args.model)