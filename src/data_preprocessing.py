import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    return df