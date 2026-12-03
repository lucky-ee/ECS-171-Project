# Dataset settings
dataset_names = ["adult", "ai4i"]
split_seed = 42
experiment_seeds = [42, 43, 44]
test_size = 0.2
validation_split = 0.25

# Corruption settings
corruption_rates = [0.1, 0.2, 0.3, 0.4]
corruption_types = ["mcar", "mcar_test", "mnar", "noise", "label_flip"]
noise_scale = 1.0

MNAR_COLUMNS = {
    "adult": ["education_num"],
    "ai4i": ["Tool_wear", "Torque"],
}

# Hyperparameter optimization
cv_folds = 5
search_iterations = 12
search_scoring = "average_precision"

# Early stopping
xgb_max_rounds = 1000
xgb_patience = 30

nn_max_epochs = 200
nn_patience = 10