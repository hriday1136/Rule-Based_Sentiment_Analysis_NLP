import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the dataset (update the path as needed)
df = pd.read_csv("imdb_rule_based_results.csv")

# Clean and prepare the data
df['review_length'] = df['review'].apply(lambda x: len(x.split()))  # Word count per review

# Summary statistics for review lengths
review_length_mean = df['review_length'].mean()
review_length_std = df['review_length'].std()

# Frequency counts of sentiment labels
sentiment_counts = df['sentiment'].value_counts()

# Plot 1: Frequency counts of sentiment labels
plt.figure(figsize=(8, 5))
sns.countplot(x='sentiment', data=df, palette='viridis')
plt.title('Frequency Counts of Sentiment Labels')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("sentiment_counts.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 2: Distribution of review lengths (word count)
plt.figure(figsize=(8, 5))
sns.histplot(df['review_length'], bins=30, kde=True, color='blue')
plt.title('Distribution of Review Lengths')
plt.xlabel('Review Length (Word Count)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("review_length_distribution.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 3: Distribution of TextBlob Sentiment Scores
plt.figure(figsize=(8, 5))
sns.histplot(df['tb_polarity'], bins=30, kde=True, color='green')
plt.title('Distribution of TextBlob Sentiment Scores')
plt.xlabel('Sentiment Score (TextBlob Polarity)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("textblob_sentiment_distribution.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 4: Distribution of SentiWordNet Sentiment Scores
plt.figure(figsize=(8, 5))
sns.histplot(df['swn_score'], bins=30, kde=True, color='purple')
plt.title('Distribution of SentiWordNet Sentiment Scores')
plt.xlabel('Sentiment Score (SentiWordNet)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("sentiwordnet_sentiment_distribution.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 5: Pair Plot for TextBlob and SentiWordNet Sentiment Scores
sns.pairplot(df[['tb_polarity', 'swn_score']], diag_kind='kde', palette='coolwarm')
plt.suptitle('Pair Plot of TextBlob and SentiWordNet Sentiment Scores', y=1.02)
plt.tight_layout()
plt.savefig("pair_plot_sentiment_scores.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 6: Z-Score Distribution of Review Lengths
z_scores = (df['review_length'] - review_length_mean) / review_length_std
plt.figure(figsize=(8, 5))
sns.histplot(z_scores, bins=30, kde=True, color='orange')
plt.title('Z-Score Distribution of Review Lengths')
plt.xlabel('Z-Score')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig("z_score_review_length_distribution.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory

# Plot 7: Sentiment Labels vs. Sentiment Scores (TextBlob vs SentiWordNet)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='tb_polarity', y='swn_score', hue='sentiment', data=df, palette='coolwarm')
plt.title('Sentiment Labels vs. Sentiment Scores')
plt.xlabel('TextBlob Polarity')
plt.ylabel('SentiWordNet Score')
plt.tight_layout()
plt.savefig("sentiment_labels_vs_scores.png")  # Save the plot as a PNG file
plt.close()  # Close the plot to free up memory