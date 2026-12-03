# Dataset and partition settings
dataset_names = ["adult", "ai4i"]
split_seed = 42
experiment_seeds = [42, 43, 44]

test_size = 0.2
validation_split = 0.25  # 25% of the remaining 80% gives a 60/20/20 split

# Model families
model_names = ["xgboost", "random_forest", "logistic_regression", "neural_network"]

# Corruption settings (0% is evaluated separately as the baseline)
corruption_rates = [0.1, 0.2, 0.3, 0.4]
corruption_types = ["mcar", "mcar_test", "mnar", "noise", "label_flip"]

# Additional XGBoost experiments comparing native missingness with imputation
xgboost_conditions = ["mcar_imputed", "mcar_imputed_test", "mnar_imputed"]

# Features selected for value-dependent missingness based on EDA
MNAR_COLUMNS = {
    "adult": ["education_num"],
    "ai4i": ["Tool_wear", "Torque"],
}

noise_scale = 1.0

# Shared hyperparameter optimization settings
cv_folds = 5
search_iterations = 12
search_scoring = "average_precision"
search_n_jobs = -1