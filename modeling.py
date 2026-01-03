from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score

def knn_model(df):
    df["Addiction_Level"] = df["Addicted_Score"].apply(
        lambda x: "Low" if x <= 4 else "Medium" if x <= 7 else "High"
    )

    X = df[["Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night", "Mental_Health_Score"]]
    y = df["Addiction_Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("k-NN Accuracy:", accuracy_score(y_test, predictions))


def kmeans_model(df):
    X = df.select_dtypes(include="number")
    kmeans = KMeans(n_clusters=3, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X)
    print(df["Cluster"].value_counts())
