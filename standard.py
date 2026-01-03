from sklearn.preprocessing import StandardScaler
import numpy as np
def scale_data(df):
    scaler = StandardScaler()
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df