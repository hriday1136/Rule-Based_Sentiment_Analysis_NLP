import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the original dataset (imdb_expanded.csv)
df = pd.read_csv("imdb_expanded.csv")

# Clean the data (ensure there are no missing values)
df['review'] = df['review'].fillna('')

# 1. Frequency counts of sentiment labels (positive, negative, unsupervised)
sentiment_counts = df['sentiment'].value_counts()

# Plot 1: Frequency counts of sentiment labels
plt.figure(figsize=(8, 5))
sns.countplot(x='sentiment', data=df, palette='viridis')
plt.title('Frequency Counts of Sentiment Labels')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("sample_sentiment_counts.png")  # Save as PNG
plt.close()  # Close the plot to free up memory

# 2. Review length distribution (word count)
df['review_length'] = df['review'].apply(lambda x: len(x.split()))  # Word count per review

# Plot 2: Distribution of review lengths (word count)
plt.figure(figsize=(8, 5))
sns.histplot(df['review_length'], bins=30, kde=True, color='blue')
plt.title('Distribution of Review Lengths')
plt.xlabel('Review Length (Word Count)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("sample_review_length_distribution.png")  # Save as PNG
plt.close()  # Close the plot to free up memory

# 3. Z-Score Distribution of Review Lengths
review_length_mean = df['review_length'].mean()
review_length_std = df['review_length'].std()
z_scores = (df['review_length'] - review_length_mean) / review_length_std

# Plot 3: Z-Score Distribution of Review Lengths
plt.figure(figsize=(8, 5))
sns.histplot(z_scores, bins=30, kde=True, color='orange')
plt.title('Z-Score Distribution of Review Lengths')
plt.xlabel('Z-Score')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("sample_z_score_review_length_distribution.png")  # Save as PNG
plt.close()  # Close the plot to free up memory

sentiment_stats = df.groupby('sentiment')['review_length'].agg(['mean', 'std'])

# Display the result
print("Mean and Standard Deviation of Dataset Review Length Sample:\n", sentiment_stats)