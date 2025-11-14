import pandas as pd
import matplotlib.pyplot as plt
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load CSV
df = pd.read_csv("data/compas-scores-two-years.csv")

# Use only the columns we care about
target_col = 'RawScore'  # placeholder for recidivism
protected_col = 'Ethnic_Code_Text'

# Keep only the necessary columns
df = df[[target_col, protected_col]].copy()

# Drop rows with missing values in these columns
df = df.dropna(subset=[target_col, protected_col])

# Convert protected attribute to binary: 1 = Black, 0 = White
df['race'] = df[protected_col].apply(lambda x: 1 if str(x).lower() == 'black' else 0)

# Convert target to binary
median_score = df[target_col].median()
df['label'] = df[target_col].apply(lambda x: 1 if x > median_score else 0)

# Keep only the final columns for AIF360
df = df[['label', 'race']]

# Create AIF360 dataset
dataset = BinaryLabelDataset(
    df=df,
    label_names=['label'],
    protected_attribute_names=['race'],
    favorable_label=0,
    unfavorable_label=1
)

# Split features and labels
X = dataset.features
y = dataset.labels.ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train logistic regression
model = LogisticRegression(solver='liblinear')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Wrap predictions in BinaryLabelDataset
dataset_test = dataset.split([0.7])[1]
dataset_pred = dataset_test.copy()
dataset_pred.labels = y_pred.reshape(-1, 1)

# Compute fairness metrics
metric = ClassificationMetric(
    dataset_test,
    dataset_pred,
    unprivileged_groups=[{'race': 1}],
    privileged_groups=[{'race': 0}]
)

print("=== Fairness Metrics ===")
print("Statistical parity difference:", metric.statistical_parity_difference())
print("Disparate impact:", metric.disparate_impact())
print("Average odds difference:", metric.average_odds_difference())
print("Equal opportunity difference:", metric.equal_opportunity_difference())

# Plot FPR
fpr_priv = metric.false_positive_rate(privileged=True)
fpr_unpriv = metric.false_positive_rate(privileged=False)

plt.bar(['Privileged', 'Unprivileged'], [fpr_priv, fpr_unpriv], color=['green','red'])
plt.ylabel('False Positive Rate')
plt.title('FPR by Race')
plt.show()
