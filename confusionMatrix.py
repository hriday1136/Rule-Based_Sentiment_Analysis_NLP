import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load the results CSV (make sure the path to the file is correct)
df = pd.read_csv("imdb_rule_based_results.csv")

# Replace 'vader_pred', 'tb_pred', and 'swn_pred' with your actual prediction column names
y_true = df['sentiment']  # Actual sentiment labels (True Labels)
y_pred_vader = df['vader_pred']  # VADER sentiment predictions
y_pred_tb = df['tb_pred']  # TextBlob sentiment predictions
y_pred_swn = df['swn_pred']  # SentiWordNet sentiment predictions

# Generate confusion matrix for VADER
cm_vader = confusion_matrix(y_true, y_pred_vader, labels=['pos', 'neg'])
cm_tb = confusion_matrix(y_true, y_pred_tb, labels=['pos', 'neg'])
cm_swn = confusion_matrix(y_true, y_pred_swn, labels=['pos', 'neg'])

# Display and save confusion matrix for VADER
disp_vader = ConfusionMatrixDisplay(confusion_matrix=cm_vader, display_labels=['Positive', 'Negative'])
disp_vader.plot(cmap='Blues')
plt.title('Confusion Matrix for VADER Predictions')
plt.tight_layout()
plt.savefig("confusion_matrix_vader.png")  # Save as PNG
plt.close()  # Close the plot to free up memory

# Display and save confusion matrix for TextBlob
disp_tb = ConfusionMatrixDisplay(confusion_matrix=cm_tb, display_labels=['Positive', 'Negative'])
disp_tb.plot(cmap='Blues')
plt.title('Confusion Matrix for TextBlob Predictions')
plt.tight_layout()
plt.savefig("confusion_matrix_textblob.png")  # Save as PNG
plt.close()  # Close the plot to free up memory

# Display and save confusion matrix for SentiWordNet
disp_swn = ConfusionMatrixDisplay(confusion_matrix=cm_swn, display_labels=['Positive', 'Negative'])
disp_swn.plot(cmap='Blues')
plt.title('Confusion Matrix for SentiWordNet Predictions')
plt.tight_layout()
plt.savefig("confusion_matrix_sentiwordnet.png")  # Save as PNG
plt.close()  # Close the plot to free up memory