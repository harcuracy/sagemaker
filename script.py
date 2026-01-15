
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix, precision_score
import joblib
import os
import argparse
import logging
import sys
import numpy as np
import boto3
from io import StringIO


def model_fn(model_dir):
    """Load the model from the model_dir. This is the same model_dir
    as in the training job."""
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument(
        "--n-estimators", type=int, default=100, help="Number of trees in the random forest"
    )
    parser.add_argument(
        "--max-depth", type=int, default=None, help="Maximum depth of the tree"
    )

    #sagemarker arguments
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--train-file", type=str, default="train_v_1.csv")
    parser.add_argument("--test-file", type=str, default="test_v_1.csv")


    args, _ = parser.parse_known_args()
    
    print("sklearn version:", sklearn.__version__)
    print("joblib version:", joblib.__version__)

    print("[INFO] Reading data")
    print()


    # Read in the training data
    train_data = pd.read_csv(os.path.join(args.train, args.train_file))
    test_data = pd.read_csv(os.path.join(args.test, args.test_file))

    features = list(train_data.columns)
    label = features.pop(-1)

    print("Building training and testing datasets")
    print()
 
    x_train = train_data[features]
    x_test = test_data[features]

    y_train = train_data[label]
    y_test = test_data[label]
    

    print("Columns order......")
    print(features)
    print()


    print(f"Label column is:{label}")
    print()

    print("Data shape:")
    print()

    print("----Shape of training dataset(80%----")
    print(x_train.shape)
    print(y_train.shape)
    print()

    print("----Shape of testing dataset(80%----")
    print(x_test.shape)
    print(y_test.shape)
    print()



    print("---Training RandomForest Model---")
    print()
       
    # Create the model
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42
    )
    # Train the model
    model.fit(x_train, y_train)
    print()

    # Save the model
    model_path = os.path.join(args.model_dir,"model.joblib")
    joblib.dump(model,model_path)
    print(f"Model save at :{model_path}")
    print()


    # Evaluate the model
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    test_rep = classification_report(y_test,predictions)
    print()
    print("----METRICS RESULTS FOR TESTING DATA----")
    print()
    print("Total Rows are ",x_test.shape[0])
    print("[TESTING] Model Accuracy is ", accuracy)
    print()
    print(test_rep)
    




   
   


