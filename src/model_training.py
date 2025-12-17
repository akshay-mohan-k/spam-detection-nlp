import os
import logging
import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("model_training_logger")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
log_file_path = os.path.join(log_dir, "model_training.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from CSV file
    
    :param file_path: Description
    :type file_path: str
    :return: Description
    :rtype: DataFrame
    """
    try:
        df = pd.read_csv(file_path)
        logger.debug(f"Data loaded from {file_path} with shape {df.shape}")
        return df
    except pd.errors.ParserError as e:
        logger.error(f"Failed to parse CSV file : {e}")
        raise
    except FileNotFoundError as e:
        logger.error(f"File not found error {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error occured during loading data {e}")
        raise

def train_model(X_train: np.ndarray, y_train: np.ndarray, params: dict) -> RandomForestClassifier:
    """
    Train the RandomForest model.
    
    :param X_train: Description
    :type X_train: np.ndarray
    :param y_train: Description
    :type y_train: np.ndarray
    :param params: Description
    :type params: dict
    :return: Description
    :rtype: RandomForestClassifier
    """
    try:
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("The number of samples in X_train must match y_train")
        logger.debug(f"initializing RandomForest model with parameters {params}")
        clf = RandomForestClassifier(n_estimators=params['n_estimators'], random_state=params['random_state'])

        logger.debug(f"Model training started with samples {X_train.shape[0]}")
        clf.fit(X_train, y_train)
        logger.debug("Model training completed")

        return clf
    except ValueError as e:
        logger.error(f"Valueerror during model training {e}")
        raise
    except Exception as e:
        logger.error(f"Error during model training {e}")
        raise

def save_model(model, file_path: str) -> None:
    """
    Save the model to file
    
    :param model: Description
    :param file_path: Description
    :type file_path: str
    """
    try:
        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'wb') as file:
            pickle.dump(model, file)
        logger.debug(f"Model saved to {file_path}")
    except FileNotFoundError as e:
        logger.error(f"File path not found {e}")
        raise
    except Exception as e:
        logger.error(f"Error occured while saving the model {e}")
        raise

def main():
    try:
        params = {"n_estimators" : 25, "random_state" : 2}
        train_data = load_data('data\\processed\\train_tfidf.csv')
        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values

        clf = train_model(X_train, y_train, params)

        model_save_path = 'models/model.pkl'
        save_model(clf, model_save_path)

    except Exception as e:
        logger.error(f"Failed to complete the model training {e}")
        print(f"Error : {e}")

if __name__ == '__main__':
    main()