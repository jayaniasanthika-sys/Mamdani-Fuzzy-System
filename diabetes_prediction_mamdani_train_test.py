# ============================================================
# DIABETES PREDICTION USING MAMDANI FUZZY LOGIC
# WITH TRAIN-TEST DATA SPLITTING
# ============================================================

# IMPORTANT:
# This is a manually designed, rule-based Mamdani Fuzzy Logic
# system. It does not learn or fit parameters from the training
# data. The train-test split is used to separate records for
# development-side assessment and independent test evaluation.
#
# The fuzzy membership functions and 16 rules remain predefined.


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import fuzzy logic libraries
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Import train-test splitting and model evaluation tools
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Set default plotting style
plt.style.use("default")


# ============================================================
# 2. LOAD DATASET
# ============================================================

# Load the diabetes dataset.
# Keep diabd.csv in the same directory as this Python file.
df = pd.read_csv("diabd.csv")

# Display the first five records
print("First five records:")
print(df.head())

# Display dataset dimensions
print("\nShape of dataset:", df.shape)

# Display column names and data types
print("\nColumns:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Examine the distribution of diabetic and non-diabetic records
print("\nOriginal target distribution:")
print(df["diabetic"].value_counts())


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

# Visualise the original class distribution
df["diabetic"].value_counts().plot(
    kind="bar",
    color=["steelblue", "salmon"]
)

plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetic")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# ============================================================
# 4. DATA PREPROCESSING
# ============================================================

# Select the variables required for the fuzzy prediction model
data = df[
    [
        "age",
        "bmi",
        "glucose",
        "family_diabetes",
        "diabetic"
    ]
].copy()

# Convert categorical target values into numerical values:
# No = 0 (Non-Diabetic)
# Yes = 1 (Diabetic)
data["diabetic"] = data["diabetic"].map({
    "No": 0,
    "Yes": 1
})

# Convert model input columns to numeric values.
# Invalid values become NaN and are removed in the next step.
input_columns = [
    "age",
    "bmi",
    "glucose",
    "family_diabetes"
]

for column in input_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")

# Examine descriptive statistics of numerical variables
print("\nDescriptive statistics:")
print(data[["age", "bmi", "glucose"]].describe())

# Identify records with BMI values above 60
print("\nRecords with BMI above 60:")
print(data[data["bmi"] > 60][["age", "bmi", "glucose"]])

# Remove records with BMI values above 60
data = data[data["bmi"] <= 60].copy()

# Remove records with missing values in required columns
data = data.dropna(
    subset=input_columns + ["diabetic"]
).copy()

# Ensure target labels are integers
data["diabetic"] = data["diabetic"].astype(int)

# Display updated dataset dimensions and class distribution
print("\nDataset shape after preprocessing:", data.shape)
print("\nTarget distribution after preprocessing:")
print(data["diabetic"].value_counts())

print("\nUpdated descriptive statistics:")
print(data[["age", "bmi", "glucose"]].describe())


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

# Split the dataset into:
# 80% training partition
# 20% independent testing partition
#
# stratify=y preserves approximately the same class distribution
# in both partitions.
#
# random_state=42 makes the split reproducible.

X = data[input_columns]
y = data["diabetic"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Keep the input variables and actual target labels together
# for convenient fuzzy prediction and evaluation.
train_data = X_train.copy()
train_data["diabetic"] = y_train

test_data = X_test.copy()
test_data["diabetic"] = y_test

print("\nTRAIN-TEST SPLIT")
print("----------------")
print("Total records:", len(data))
print("Training records:", len(train_data))
print("Testing records:", len(test_data))

print("\nTraining class distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting class distribution:")
print(y_test.value_counts(normalize=True))


# ============================================================
# 6. FUZZIFICATION LAYER
# MAMDANI LAYER 1: FUZZIFICATION
# ============================================================

# Fuzzification converts crisp numerical input values into
# fuzzy membership degrees using membership functions.
#
# Each input variable is represented by linguistic categories.
# Membership degrees range between 0 and 1.
#
# Input variables:
#   1. Age
#   2. BMI
#   3. Glucose
#   4. Family history of diabetes
#
# Membership functions:
#   - Triangular Membership Function (trimf)
#   - Trapezoidal Membership Function (trapmf)
#
# The overlapping membership functions allow an input value
# to partially belong to multiple linguistic categories.


# ---------------- AGE FUZZIFICATION ----------------

# Define age as a fuzzy input variable
age = ctrl.Antecedent(np.arange(20, 81, 1), "age")

# Triangular membership function for young individuals
age["young"] = fuzz.trimf(age.universe, [20, 20, 40])

# Triangular membership function for middle-aged individuals
age["middle"] = fuzz.trimf(age.universe, [35, 50, 65])

# Triangular membership function for older individuals
age["old"] = fuzz.trimf(age.universe, [55, 80, 80])

# Visualise age membership functions
age.view()
plt.show()


# ---------------- BMI FUZZIFICATION ----------------

# Define BMI as a fuzzy input variable
bmi = ctrl.Antecedent(np.arange(10, 61, 1), "bmi")

# Trapezoidal membership function for normal BMI
bmi["normal"] = fuzz.trapmf(
    bmi.universe, [10, 10, 18.5, 25]
)

# Triangular membership function for overweight BMI
bmi["overweight"] = fuzz.trimf(
    bmi.universe, [23, 28, 33]
)

# Trapezoidal membership function for obese BMI
bmi["obese"] = fuzz.trapmf(
    bmi.universe, [30, 35, 60, 60]
)

# Visualise BMI membership functions
bmi.view()
plt.show()


# ---------------- GLUCOSE FUZZIFICATION ----------------

# Define glucose as a fuzzy input variable
glucose = ctrl.Antecedent(np.arange(0, 41, 0.1), "glucose")

# Trapezoidal membership function for low glucose
glucose["low"] = fuzz.trapmf(
    glucose.universe, [0, 0, 5.5, 6.5]
)

# Trapezoidal membership function for normal glucose
glucose["normal"] = fuzz.trapmf(
    glucose.universe, [5.5, 6.5, 8.5, 9.5]
)

# Trapezoidal membership function for high glucose
glucose["high"] = fuzz.trapmf(
    glucose.universe, [8.5, 9.5, 40, 40]
)

# Visualise glucose membership functions
glucose.view()
plt.show()


# ---------------- FAMILY HISTORY FUZZIFICATION ----------------

# Define family history as a fuzzy input variable
family = ctrl.Antecedent(
    np.arange(0, 2, 1),
    "family_diabetes"
)

# Membership function for individuals without family history
family["no"] = fuzz.trimf(
    family.universe, [0, 0, 1]
)

# Membership function for individuals with family history
family["yes"] = fuzz.trimf(
    family.universe, [0, 1, 1]
)
# Visualise output membership functions
family.view()
plt.show()

# ---------------- FUZZY OUTPUT VARIABLE ----------------

# Define diabetes risk as the fuzzy output variable
# The output universe ranges from 0 to 100
risk = ctrl.Consequent(
    np.arange(0, 101, 1),
    "risk"
)

# Triangular membership function for low risk
risk["low"] = fuzz.trimf(
    risk.universe, [0, 0, 40]
)

# Triangular membership function for medium risk
risk["medium"] = fuzz.trimf(
    risk.universe, [30, 50, 70]
)

# Triangular membership function for high risk
risk["high"] = fuzz.trimf(
    risk.universe, [60, 100, 100]
)

# Visualise output membership functions
risk.view()
plt.show()


# ============================================================
# 7. FUZZY RULE BASE
# MAMDANI LAYER 2: RULE BASE
# ============================================================

# The fuzzy rule base contains IF-THEN statements that
# represent the relationships between input variables
# and diabetes risk.
#
# The logical AND operator (&) combines multiple conditions.
#
# The rules map the input conditions into three output classes:
#   - Low Risk
#   - Medium Risk
#   - High Risk


# ---------------- HIGH-RISK RULES ----------------

# Rule 1: High glucose indicates high diabetes risk
rule1 = ctrl.Rule(
    glucose["high"],
    risk["high"]
)

# Rule 2: High glucose combined with obesity indicates high risk
rule2 = ctrl.Rule(
    glucose["high"] & bmi["obese"],
    risk["high"]
)

# Rule 3: High glucose combined with family history indicates high risk
rule3 = ctrl.Rule(
    glucose["high"] & family["yes"],
    risk["high"]
)

# Rule 4: High glucose combined with older age indicates high risk
rule4 = ctrl.Rule(
    glucose["high"] & age["old"],
    risk["high"]
)

# Rule 5: Obesity combined with family history indicates high risk
rule5 = ctrl.Rule(
    bmi["obese"] & family["yes"],
    risk["high"]
)

# Rule 6: Older age combined with obesity indicates high risk
rule6 = ctrl.Rule(
    age["old"] & bmi["obese"],
    risk["high"]
)


# ---------------- MEDIUM-RISK RULES ----------------

# Rule 7: Normal glucose combined with overweight BMI indicates medium risk
rule7 = ctrl.Rule(
    glucose["normal"] & bmi["overweight"],
    risk["medium"]
)

# Rule 8: Middle age combined with overweight BMI indicates medium risk
rule8 = ctrl.Rule(
    age["middle"] & bmi["overweight"],
    risk["medium"]
)

# Rule 9: Family history combined with normal glucose indicates medium risk
rule9 = ctrl.Rule(
    family["yes"] & glucose["normal"],
    risk["medium"]
)

# Rule 10: Older age combined with normal glucose indicates medium risk
rule10 = ctrl.Rule(
    age["old"] & glucose["normal"],
    risk["medium"]
)


# ---------------- LOW-RISK RULES ----------------

# Rule 11: Low glucose combined with normal BMI indicates low risk
rule11 = ctrl.Rule(
    glucose["low"] & bmi["normal"],
    risk["low"]
)

# Rule 12: Young age, normal BMI and normal glucose indicate low risk
rule12 = ctrl.Rule(
    age["young"] & bmi["normal"] & glucose["normal"],
    risk["low"]
)

# Rule 13: No family history, normal BMI and low glucose indicate low risk
rule13 = ctrl.Rule(
    family["no"] & bmi["normal"] & glucose["low"],
    risk["low"]
)

# Rule 14: Normal glucose indicates medium risk
rule14 = ctrl.Rule(
    glucose["normal"],
    risk["medium"]
)

# Rule 15: Overweight BMI indicates medium risk
rule15 = ctrl.Rule(
    bmi["overweight"],
    risk["medium"]
)

# Rule 16: Low glucose indicates low risk
rule16 = ctrl.Rule(
    glucose["low"],
    risk["low"]
)


# ============================================================
# 8. MAMDANI INFERENCE ENGINE
# MAMDANI LAYER 3: INFERENCE ENGINE
# ============================================================

# The inference engine evaluates the fuzzy rules using
# the input membership degrees generated during fuzzification.
#
# The Mamdani inference process involves:
# 1. Rule evaluation.
# 2. Minimum operator for logical AND.
# 3. Minimum implication to clip output membership functions.
# 4. Maximum aggregation to combine activated rule outputs.
#
# The scikit-fuzzy library performs these operations
# automatically when compute() is executed.

# Combine all 16 fuzzy rules into one control system
diabetes_ctrl = ctrl.ControlSystem([
    rule1, rule2, rule3,
    rule4, rule5, rule6,
    rule7, rule8, rule9,
    rule10, rule11, rule12,
    rule13, rule14, rule15, rule16
])


# ============================================================
# 9. TEST THE FUZZY MODEL WITH EXAMPLE INPUTS
# ============================================================

# Test Case 1:
# Older age, obesity, high glucose and positive family history
test_sim = ctrl.ControlSystemSimulation(diabetes_ctrl)

test_sim.input["age"] = 60
test_sim.input["bmi"] = 32
test_sim.input["glucose"] = 10
test_sim.input["family_diabetes"] = 1

# Execute the complete Mamdani inference process
test_sim.compute()

# Display the calculated risk score
print("\nEXAMPLE TEST CASE 1")
print("Output:", test_sim.output)


# Test Case 2:
# Younger age, normal BMI, lower glucose and no family history
test_sim = ctrl.ControlSystemSimulation(diabetes_ctrl)

test_sim.input["age"] = 25
test_sim.input["bmi"] = 20
test_sim.input["glucose"] = 5.5
test_sim.input["family_diabetes"] = 0

test_sim.compute()

print("\nEXAMPLE TEST CASE 2")
print("Output:", test_sim.output)


# ============================================================
# 10. APPLY THE FUZZY SYSTEM TO DATA PARTITIONS
# ============================================================

def generate_risk_scores(input_data, control_system):
    """
    Apply the predefined Mamdani fuzzy system to each record.

    The function returns one crisp risk score per input record.
    It does not train or update the fuzzy system.
    """

    risk_scores = []

    for i, (_, row) in enumerate(input_data.iterrows()):

        # Display processing progress after every 100 records
        if i % 100 == 0:
            print("Processing record:", i)

        # Create a separate simulation for each record
        sim = ctrl.ControlSystemSimulation(control_system)

        # Pass crisp input values into the fuzzy system
        sim.input["age"] = float(row["age"])
        sim.input["bmi"] = float(row["bmi"])
        sim.input["glucose"] = float(row["glucose"])
        sim.input["family_diabetes"] = float(
            row["family_diabetes"]
        )

        # Execute fuzzification, inference, aggregation
        # and centroid defuzzification
        sim.compute()

        # Store the resulting crisp risk score
        if "risk" in sim.output:
            risk_scores.append(float(sim.output["risk"]))
        else:
            risk_scores.append(np.nan)

    return risk_scores


# Generate risk scores for the training partition
print("\nGenerating training partition risk scores...")
train_data["risk_score"] = generate_risk_scores(
    X_train,
    diabetes_ctrl
)

# Generate risk scores for the testing partition
print("\nGenerating testing partition risk scores...")
test_data["risk_score"] = generate_risk_scores(
    X_test,
    diabetes_ctrl
)

# Check for missing risk scores
print("\nMissing training risk scores:",
      train_data["risk_score"].isna().sum())

print("Missing testing risk scores:",
      test_data["risk_score"].isna().sum())

# Remove records for which the fuzzy system did not produce a score.
# This also ensures actual and predicted labels remain aligned.
train_data = train_data.dropna(subset=["risk_score"]).copy()
test_data = test_data.dropna(subset=["risk_score"]).copy()

# Convert continuous fuzzy risk scores into binary predictions:
# Risk score >= 50: Diabetic (1)
# Risk score < 50: Non-Diabetic (0)
train_data["prediction"] = np.where(
    train_data["risk_score"] >= 50,
    1,
    0
)

test_data["prediction"] = np.where(
    test_data["risk_score"] >= 50,
    1,
    0
)

print("\nPredictions generated successfully!")
print("Training predictions:")
print(train_data["prediction"].value_counts())

print("\nTesting predictions:")
print(test_data["prediction"].value_counts())

# ============================================================
# RISK SCORE DISTRIBUTION HISTOGRAM
# ============================================================

plt.figure(figsize=(8,5))

plt.hist(
    test_data["risk_score"],
    bins=20,
    color="steelblue",
    edgecolor="black"
)

plt.title("Distribution of Diabetes Risk Scores")
plt.xlabel("Risk Score")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ============================================================
# RISK SCORE DESCRIPTIVE STATISTICS
# ============================================================

print("\nRISK SCORE DESCRIPTIVE STATISTICS - TEST DATA")
print("---------------------------------------------")

print("Mean   :", round(test_data["risk_score"].mean(), 2))
print("Median :", round(test_data["risk_score"].median(), 2))
print("Minimum:", round(test_data["risk_score"].min(), 2))
print("Maximum:", round(test_data["risk_score"].max(), 2))

# ============================================================
# 11. MODEL EVALUATION
# ============================================================

def evaluate_model(actual, predicted, partition_name):
    """
    Calculate and display classification metrics for a partition.
    """

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    print("\n" + "=" * 55)
    print(f"{partition_name} EVALUATION")
    print("=" * 55)

    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1 Score:  {f1:.4f} ({f1 * 100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Non-Diabetic", "Diabetic"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(cm)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }, cm


# Evaluate the training partition.
# These results are descriptive and are not the final
# independent performance estimate.
train_metrics, train_cm = evaluate_model(
    train_data["diabetic"].astype(int),
    train_data["prediction"].astype(int),
    "TRAINING PARTITION"
)

# Evaluate the independent testing partition.
# Use these results as the main estimate of performance
# on records not used in the training partition.
test_metrics, test_cm = evaluate_model(
    test_data["diabetic"].astype(int),
    test_data["prediction"].astype(int),
    "TESTING PARTITION"
)


# ============================================================
# 12. TEST CONFUSION MATRIX VISUALIZATION
# ============================================================

# Create confusion matrix figure for the independent test partition
plt.figure(figsize=(7, 5))

# Display confusion matrix as a heatmap
plt.imshow(
    test_cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("Confusion Matrix - Test Dataset")
plt.colorbar()

# Define actual and predicted class labels
plt.xticks(
    [0, 1],
    ["Non-Diabetic", "Diabetic"]
)

plt.yticks(
    [0, 1],
    ["Non-Diabetic", "Diabetic"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

# Display numerical values inside each confusion matrix cell
for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(test_cm[i, j]),
            ha="center",
            va="center",
            color="black",
            fontsize=14
        )

plt.tight_layout()
plt.show()


# ============================================================
# 13. PERFORMANCE METRICS GRAPH
# ============================================================

# Store test partition evaluation metrics
metrics = test_metrics

# Create a bar chart comparing test performance
plt.figure(figsize=(8, 5))

plt.bar(
    metrics.keys(),
    metrics.values()
)

plt.title("Performance Evaluation - Test Dataset")
plt.ylabel("Score")
plt.ylim(0, 1)

# Display numerical values above each bar
for i, value in enumerate(metrics.values()):
    plt.text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.show()


# ============================================================
# 14. RESULTS SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("FINAL RESULTS SUMMARY")
print("=" * 55)

print("Training records evaluated:", len(train_data))
print("Testing records evaluated:", len(test_data))

print("\nMain performance results (independent test partition):")
for metric_name, metric_value in test_metrics.items():
    print(f"{metric_name}: {metric_value:.4f}")

print("\nThe Mamdani fuzzy system evaluation is complete.")

# Reminder:
# The fuzzy rules and membership functions were predefined.
# No parameters were learned from the training partition.
# The test partition was kept separate for independent evaluation.
