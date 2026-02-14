def clean_data(df):
    df = df.dropna()
    df = df.reset_index(drop=True)
    print("After cleaning:", df.shape)
    return df