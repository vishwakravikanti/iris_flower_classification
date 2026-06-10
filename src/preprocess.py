from sklearn.preprocessing import LabelEncoder


def preprocess_data(df):

    # Remove unnecessary column if present
    if 'Id' in df.columns:
        df = df.drop('Id', axis=1)

    # Encode Species column
    le = LabelEncoder()

    df['Species'] = le.fit_transform(df['Species'])

    return df