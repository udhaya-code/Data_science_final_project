import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

def basic_plots(df):
    plt.hist(df["Avg_Daily_Usage_Hours"])
    plt.title("Average Daily Usage Hours")
    plt.show()

    df["Gender"].value_counts().plot(kind="bar")
    plt.title("Gender Distribution")
    plt.show()


def advanced_plots(df):
    sns.heatmap(df.corr(numeric_only=True), annot=True)
    plt.title("Correlation Heatmap")
    plt.show()


def interactive_plot(df):
    fig = px.scatter(
        df,
        x="Avg_Daily_Usage_Hours",
        y="Addicted_Score",
        title="Usage vs Addiction"
    )
    fig.show()


def probability_plot(df):
    sns.kdeplot(df["Addicted_Score"], fill=True)
    plt.title("Addiction Score Distribution")
    plt.show()
