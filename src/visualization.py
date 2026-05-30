import matplotlib.pyplot as plt
import pandas as pd


def plot_elbow(wcss):

    plt.figure(figsize=(8,5))

    plt.plot(range(1,11), wcss, marker='o')

    plt.title("Elbow Method")

    plt.xlabel("Clusters")

    plt.ylabel("WCSS")

    plt.savefig("outputs/elbow_method.png")

    plt.close()


def plot_clusters(data, labels):

    plt.figure(figsize=(8,5))

    plt.scatter(
        data[:,0],
        data[:,1],
        c=labels
    )

    plt.title("Customer Clusters")

    plt.savefig("outputs/customer_clusters.png")

    plt.close()


def save_cluster_report(df):

    report = df.groupby("Cluster").mean()

    report.to_csv("outputs/cluster_report.csv")