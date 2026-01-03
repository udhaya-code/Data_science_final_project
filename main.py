from data_loader import load_data
from cleaning import clean_data
from standard import scale_data
from visualization import (
    basic_plots, advanced_plots,
    interactive_plot, probability_plot
)
from modeling import knn_model, kmeans_model

# Load data
df = load_data()
print(df.head())
print(df.info())

# Clean data
df = clean_data(df)

# Save cleaned data
df.to_csv("smc.csv", index=False)

number=scale_data(df)
print(number.head(5))


# Visualizations
basic_plots(df)
advanced_plots(df)
interactive_plot(df)
probability_plot(df)

# Modeling
knn_model(df)
kmeans_model(df)
