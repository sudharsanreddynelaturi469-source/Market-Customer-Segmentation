from sklearn.cluster import KMeans

def elbow_method(data):

    wcss = []

    for i in range(1, 11):
        kmeans = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        kmeans.fit(data)

        wcss.append(kmeans.inertia_)

    return wcss


def perform_clustering(data, n_clusters=5):

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(data)

    return labels