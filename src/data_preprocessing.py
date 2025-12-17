import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import logging
from wordcloud import WordCloud

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

from sklearn.preprocessing import LabelEncoder

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# Logs directory creation
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

# Configure logging
logger = logging.getLogger("data_preprocessing_logger")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
log_file_path = os.path.join(log_dir, "data_preprocessing.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def transform_text(text: str) -> str:
    """Transform text by lowering case, removing stopwords and punctuation."""
    ps = PorterStemmer()
    # Convert to lowercase
    text = text.lower()
    # Tokenize the text
    text = nltk.word_tokenize(text)
    # Remove non-alphanumeric tokens
    text = [word for word in text if word not in stopwords.words('english') and word not in string.punctuation]
    # Stem the words
    text = [ps.stem(word) for word in text]
    # Join token back to single string
    return " ".join(text)

def preprocess_df(df, text_column='text', target_column='target'):
    """Preprocess the dataframe by transforming text and encoding target labels."""
    try:
        logger.debug("Starting dataframe preprocessing")
        encoder = LabelEncoder()
        df[target_column] = encoder.fit_transform(df[target_column])
        logger.debug("Target encoding completed successfully")

        # Remove duplicate rows
        df = df.drop_duplicates(keep='first')
        logger.debug("Duplicate removal completed successfully")

        # Transform text data
        df.loc[:, text_column] = df[text_column].apply(transform_text)
        logger.debug("Text data transformation completed successfully")
        return df
    except KeyError as e:
        logger.error(f"Missing expected columns during dataframe preprocessing: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected Error during dataframe preprocessing: {e}")
        raise

def main(text_column='text', target_column='target'):
    """Main function to demonstrate preprocessing."""
    try:
        # Fetch Raw data
        train_data = pd.read_csv("data/raw/train.csv", encoding='latin-1')
        test_data = pd.read_csv("data/raw/test.csv", encoding='latin-1')
        logger.debug("Train and test data loaded successfully in main")

        # Preprocess data
        train_processed_data = preprocess_df(train_data, text_column, target_column)
        test_processed_data = preprocess_df(test_data, text_column, target_column)

        # Store data inside data/processed
        data_path = os.path.join("./data", "interim")
        os.makedirs(data_path, exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        test_processed_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)

        logger.debug(f"Processed data saved to : {data_path}")
    except FileNotFoundError as e:
        logger.error(f"File not found : {e}")
    except pd.errors.EmptyDataError as e:
        logger.error(f"No data : {e}")
    except Exception as e:
        logger.error("Failed to complete data transformation process : {e}")

if __name__ == '__main__':
    main()
