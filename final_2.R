# Load necessary libraries
library(xgboost)
library(data.table)
library(caret)
library(Metrics)

# Define file paths
train_file_path <- './project/volume/data/raw/kaggle_train.csv'
train_emb_path <- './project/volume/data/raw/train_emb.csv'
test_emb_path <- './project/volume/data/raw/test_emb.csv'
example_sub_path <- './project/volume/data/raw/example_sub.csv'

# Load data
data <- fread(train_file_path)
train_embeddings <- fread(train_emb_path)
test_embeddings <- fread(test_emb_path)
example_sub <- fread(example_sub_path)

# Convert 'reddit' to factor and integers for labels
data$reddit <- as.factor(data$reddit)
train_labels <- as.integer(data$reddit) - 1

# Convert embeddings to matrices
train_matrix <- as.matrix(train_embeddings)
test_matrix <- as.matrix(test_embeddings)

# Define XGBoost model parameters
param <- list(
  objective = "multi:softprob",
  num_class = 11,
  eval_metric = "mlogloss",
  gamma = 0.1,
  booster = "gbtree",
  eta = 0.01,
  max_depth = 3,
  min_child_weight = 1,
  subsample = 0.5,
  colsample_bytree = 1.0,
  tree_method = 'hist'
)

# Train the XGBoost model
xgb_model <- xgboost(
  data = train_matrix,
  label = train_labels,
  params = param,
  nrounds = 10000,
  missing = NA,
  print_every_n = 1,
  early_stopping_rounds = 25
  )


# Predict on the test data
test_probs <- predict(xgb_model, test_matrix)

# Reshape the predicted probabilities
results <- matrix(test_probs, ncol = length(unique(train_labels)), byrow = TRUE)

# Convert results to a data frame
results_df <- as.data.frame(results)

# Define column names according to the subreddits
subreddit_names <- c(
  "redditcars", "redditCFB", "redditCooking", "redditMachineLearning",
  "redditmagicTCG", "redditpolitics", "redditRealEstate", "redditscience",
  "redditStockMarket", "reddittravel", "redditvideogames"
)

# Assign column names to results_df
colnames(results_df) <- subreddit_names

# Combine 'id' column from example_sub and predictions
final_data <- cbind(id = example_sub$id, results_df)
output_path <- './project/volume/data/processed/Submission7.csv'
# Write the final data to CSV file
fwrite(final_data, output_path)

# Output the path to the saved file
cat("Submission file saved to:", output_path, "\n")

