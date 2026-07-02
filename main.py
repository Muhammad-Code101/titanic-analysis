import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

df.to_csv("titanic.csv", index=False) # Save it locally

print(df.shape)
print(df.head())

print(df.columns.to_list())
print(df.info())
print(df.describe())

print(df.isnull().sum()) # Check missing values

df["Age"] = df["Age"].fillna(df["Age"].median())

df = df.drop("Cabin", axis=1)

df = df.dropna(subset=["Embarked"])

print("\nOverall Survival rate:")
print(df["Survived"].mean() * 100)
print("\nSurvival by sex:")
print(df.groupby("Sex")["Survived"].mean() * 100)
print("\nSurvival by class:")
print(df.groupby("Pclass")["Survived"].mean() * 100)
print("\nAverage age of survivors vs non survivors:")
print(df.groupby("Survived")["Age"].mean())
print("\nHow many male and female passengers:")
print(df["Sex"].value_counts())

print("\nSurvival by gender and class:")
print(df.groupby(["Sex", "Pclass"])["Survived"].mean() * 100)
print("\nAverage fare paid:")
print(df.groupby("Pclass")["Fare"].mean() * 100)

survivors = df[df["Survived"] == 1]
print(f"Youngest survivor: {survivors["Age"].min()} years old")
print(f"Oldest survivor: {survivors["Age"].max()} years old")
print(df["Pclass"].value_counts().sort_index())

# Survival by gender

gender_survival = df.groupby("Sex")["Survived"].mean() * 100

plt.figure(figsize=(8, 5))
plt.bar(gender_survival.index, gender_survival.values, color=["pink", "steelblue"])
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate (%)")
plt.show()

# Survival by class

class_survival = df.groupby("Pclass")["Survived"].mean() * 100

plt.figure(figsize=(8, 5))
plt.bar(["Class 1", "Class 2", "Class 3"], class_survival.values, color=["gold", "silver", "brown"])
plt.title("Survival Rate by class")
plt.xlabel("Class")
plt.ylabel("Survival Rate (%)")
plt.show()

# Age distribution of survivors vs non survivors

plt.figure(figsize=(8, 5))
plt.hist(df[df["Survived"] == 1]["Age"], bins=20, alpha=0.5, label="Survived", color="green")
plt.hist(df[df["Survived"] == 0]["Age"], bins=20, alpha=0.5, label="Died", color="red")
plt.title("Age Distribution: Survived vs Died")
plt.xlabel("Age")
plt.ylabel("Count")
plt.legend()
plt.show()