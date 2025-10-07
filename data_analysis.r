# ============================================================
# 🧠 Objective:
# To load and analyze a dataset using pandas and visualize it using matplotlib and seaborn.
# ============================================================

# === Import Libraries ===
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set seaborn style for better visuals
sns.set(style="whitegrid")

# === Task 1: Load and Explore the Dataset ===
try:
    # Load the Iris dataset (or replace with your own CSV)
    df = sns.load_dataset("iris")
    # df = pd.read_csv("your_dataset.csv")  # Uncomment if using your own file

    print("✅ Dataset loaded successfully!\n")

except FileNotFoundError:
    print("❌ Error: File not found. Please check your file path.")
except Exception as e:
    print("❌ Unexpected error occurred:", e)

# Display first few rows
print("🔹 First 5 rows of the dataset:")
print(df.head(), "\n")

# Display dataset info
print("🔹 Dataset Info:")
print(df.info(), "\n")

# Check for missing values
print("🔹 Missing Values:")
print(df.isnull().sum(), "\n")

# Clean dataset (drop or fill missing values)
df = df.dropna()
print("✅ Missing values handled. Current dataset shape:", df.shape, "\n")

# === Task 2: Basic Data Analysis ===
print("🔹 Basic Statistical Summary:")
print(df.describe(), "\n")

# Group by species and compute mean petal length
group_mean = df.groupby("species")["petal_length"].mean()
print("🔹 Average Petal Length per Species:")
print(group_mean, "\n")

# Observations from analysis
print("🔹 Observations:")
print("""
1. The dataset contains 150 samples with 50 from each species.
2. Virginica species have longer petals than Versicolor and Setosa.
3. Data is clean and well-distributed across all classes.
""")

# === Task 3: Data Visualization ===

# 1️⃣ Line Chart – Trend of Sepal Length (over index)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df['sepal_length'], color='green', label='Sepal Length')
plt.title("Trend of Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2️⃣ Bar Chart – Average Petal Length per Species
plt.figure(figsize=(8, 5))
sns.barplot(x=group_mean.index, y=group_mean.values, palette="viridis")
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram – Distribution of Petal Length
plt.figure(figsize=(8, 5))
plt.hist(df["petal_length"], bins=20, color="skyblue", edgecolor="black")
plt.title("Distribution of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot – Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species", palette="deep")
plt.title("Relationship Between Sepal Length and Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# === Final Findings and Observations ===
print("""
✅ Final Findings:
1. The dataset is complete with no missing data.
2. Setosa species have the smallest sepal and petal sizes, while Virginica has the largest.
3. A clear positive correlation exists between petal length and sepal length.
4. The bar and scatter plots visually confirm the statistical analysis.
5. The dataset is balanced across all categories.
""")
