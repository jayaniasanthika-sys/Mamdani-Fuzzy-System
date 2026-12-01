# Mamdani-Fuzzy-System
Diabetes Prediction Using Mamdani Fuzzy Logic
Project Overview
This project implements a diabetes risk prediction system using a Mamdani Fuzzy Logic Inference System in Python.

The system uses four input variables:
- Age
- Body Mass Index (BMI)
- Glucose level
- Family history of diabetes
The fuzzy system applies predefined membership functions and IF–THEN rules to calculate a diabetes risk score between 0 and 100. The risk score is then converted into a binary prediction:
- Risk score below 50: Non-Diabetic (0)
- Risk score equal to or above 50: Diabetic (1)
The project also evaluates the system using a stratified 80:20 train-test data partition.
Important: The fuzzy membership functions and rules are manually defined. The system does not learn or fit its rules from the training partition. The partition is used to keep a separate subset of records for evaluation.

Project Objectives
- Implement a Mamdani Fuzzy Logic system for diabetes risk prediction.
- Represent input variables using fuzzy linguistic categories.
- Apply triangular and trapezoidal membership functions.
- Develop a rule base containing 16 IF–THEN rules.
- Apply Mamdani inference and centroid defuzzification.
- Evaluate predictions using classification metrics and a confusion matrix.
Dataset
The Python script expects a CSV file named diabd.csv in the project root directory.

The following columns are used:
Column	Description
age	Age of the individual
bmi	Body Mass Index
glucose	Glucose measurement
family_diabetes	Family history indicator
diabetic	Actual class label (Yes or No)


The target labels are mapped as follows:
- No → 0 (Non-Diabetic)
- Yes → 1 (Diabetic)
During preprocessing, records with BMI values above 60 are excluded. Records with missing or non-numeric values in the required columns are also removed.

Dataset note: Confirm the glucose measurement units and ensure that the glucose values are compatible with the membership-function universe and thresholds defined in the Python script. The current implementation defines glucose over approximately 0–40, with fuzzy thresholds around 5.5–9.5. These values must not be interpreted as mg/dL without verification.
Mamdani Fuzzy Logic Architecture
The implementation is organised into five conceptual layers.
1. Fuzzification
Crisp input values are converted into fuzzy membership degrees between 0 and 1.
Input variable	Linguistic categories
Age	Young, Middle, Old
BMI	Normal, Overweight, Obese
Glucose	Low, Normal, High
Family history	No, Yes


The implementation uses:
- Triangular membership functions (trimf)
- Trapezoidal membership functions (trapmf)

2. Fuzzy Rule Base
The system contains 16 predefined IF–THEN rules that map combinations of input conditions to diabetes risk categories.

The output categories are:
- Low risk
- Medium risk
- High risk
Examples of rules include:
- IF glucose is high THEN risk is high.
- IF glucose is high AND BMI is obese THEN risk is high.
- IF glucose is normal AND BMI is overweight THEN risk is medium.
- IF glucose is low AND BMI is normal THEN risk is low.

3. Mamdani Inference Engine
The inference engine evaluates the rules using the fuzzy membership degrees.

The implementation uses:
- Minimum (min) for logical AND and implication.
- Maximum (max) for aggregation.
These operations are handled by the scikit-fuzzy control system when the simulation is computed.

4. Aggregation
The outputs of the activated rules are combined into one aggregated fuzzy output using the maximum operator.

5. Defuzzification
The aggregated fuzzy output is converted into a crisp risk score using the centroid defuzzification method.

The output risk universe ranges from 0 to 100. The resulting score is converted into a binary prediction using a threshold of 50.
Train-Test Data Partition
The dataset is divided using train_test_split:
Partition	Proportion
Training partition	80%
Testing partition	20%


The split uses:
- random_state=42 for reproducibility.
- stratify=y to preserve approximately the same target-class proportions in both partitions.
The predefined fuzzy system is applied separately to the training and testing records. The testing partition is kept separate and its results are used as the main estimate of performance on records not included in the training partition.

Terminology: Because the membership functions and rules are manually specified, the training partition does not train the fuzzy system in the conventional machine-learning sense. It is a data partition used for the evaluation workflow.
Model Evaluation
The script calculates the following metrics for both partitions:
- Accuracy: Proportion of all predictions that are correct.
- Precision: Proportion of predicted diabetic cases that are actually diabetic.
- Recall: Proportion of actual diabetic cases correctly identified.
- F1-score: Harmonic mean of precision and recall.
- Confusion matrix: Shows true negatives, false positives, false negatives and true positives.
The script also displays:
- Diabetes class distribution.
- Membership-function plots.
- Test-partition confusion matrix.
- Test-partition performance metrics chart.
Technologies and Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- scikit-fuzzy
- scikit-learn
Repository Structure
Diabetes-Prediction-Fuzzy-Logic/
│
├── diabetes_prediction_mamdani_train_test.py
├── diabd.csv
├── README.md
├── requirements.txt
└── .gitignore
The dataset file diabd.csv must be supplied separately if it is not included in the repository.

# Artificial Neuro Fuzzy Inference System
Diabetes Prediction Using Artificial Neuro Fuzzy Inference System
Project Overview
This project implements a diabetes risk prediction system using a Artificial Neuro Fuzzy Inference System in Python. The model was implemented as a first-order Sugeno system, where the final output is a crisp value. It follows a five-layer architecure: 
1. Layer: Fuzzification using a Gaussian membership function
2. Layer: Rule evaluation
3. Layer: Normalisation
4. Layer: Consequent
5. Layer: Output aggregation


The system uses four input variables:
- Age
- Body Mass Index (BMI)
- Glucose level
- Family history of diabetes

The inputs were scaled to the range [0,1] using Mamdani universe of discourse. 

## Datasets
The data was split into traning and test sets using an 80/20 stratified split. An additional validation set of 846 records were used for model optimisation, early stopping and threshold selection.





# Installation and Execution
1. Clone the repository
Replace YOUR-USERNAME and YOUR-REPOSITORY with the GitHub account and repository details.
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
2. Open the project directory
cd YOUR-REPOSITORY
3. Create and activate a virtual environment (recommended)
On Windows:
python -m venv .venv
.venv\Scripts\activate
On macOS or Linux:
python3 -m venv .venv
source .venv/bin/activate
4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
5. Add the dataset
Place diabd.csv in the same directory as the Python script.

7. Run the script
## Mamdani FIS
1. python diabetes_prediction_mamdani_train_test.py
The script prints the training and testing evaluation results and displays the generated plots.
Important Considerations and Limitations
- The fuzzy membership functions, rules and classification threshold are predefined.
- The training partition does not estimate or optimise the fuzzy system's parameters.
- The evaluation results depend on the selected membership functions, rule base, dataset and classification threshold.
- The threshold of 50 is a predefined decision threshold and is not automatically optimised.
- The glucose scale and units must be checked against the dataset before interpreting the predictions.
- An independent test partition provides a more informative assessment than evaluating only on the records used during development. However, it does not by itself establish clinical validity.
- This project is intended for academic and educational purposes. It is not a medical diagnostic tool.

## ANFIS
1. Choose the virtual environment or the recent Python-based one
2. Click "run" on top of the notebook named "anfis_diabetes.ipynb"
The script prints the training and testing evaluation results and displays the generated plots.

Disclaimer
This project is developed for academic and educational purposes only. Its predictions must not be used as a substitute for professional medical advice, diagnosis or treatment.
