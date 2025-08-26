#load libraries
library(data.table)
library(caret)
library(Metrics)
library(xgboost)
library(dplyr)


#read in files
train <- fread("./project/volume/data/interim/train.csv")
test <- fread("./project/volume/data/interim/test.csv")

#keep train_y values
train_y <- train$reddit

#run dummies
dummies <- dummyVars(reddit~ ., data = train)
saveRDS(dummies, "./project/volume/models/dummies")
traindum <- predict(dummies, newdata = train)
testdum <- predict(dummies, newdata = test)

#prep for xgboost
dtrain <- xgb.DMatrix(traindum,label = train_y)
dtest <- xgb.DMatrix(testdum)

#param 
param <- list(
  objective = "multi:softprob",
  num_class = 11,
  gamma = 0.1,
  booster = "gbtree",
  eval_metric = "mlogloss",
  eta = 0.01,
  max_depth = 3,
  min_child_weight = 1,
  subsample = 0.5,
  colsample_bytree = 1.0,
  tree_method = 'hist'
)

#cross validate
XGBm <- xgb.cv(params = param, nfold = 7, nrounds = 10000, missing = NA, data = dtrain, print_every_n = 1, early_stopping_rounds = 25)

#save best iteration and train the actual model
best_ntrees <- unclass(XGBm)$best_iteration
watchlist <- list(train = dtrain)
XGBm <- xgb.train(params = param, nrounds = best_ntrees, missing = NA, data = dtrain, watchlist = watchlist, print_every_n = 1)
saveRDS(XGBm, "./project/volume/models/XGBm")

#predict test and save as data frame with correct names
pred <- predict(XGBm, newdata = dtest)
matrix <- matrix(data = pred, nrow = 25000, byrow = TRUE)
result <- data.frame(matrix)
names(result) <- c("redditcars", "redditCFB", "redditCooking", "redditMachineLearning", "redditmagicTCG", "redditpolitics", "redditRealEstate", "redditscience", "redditStockMarket", "reddittravel", "redditvideogames")

#use example to read id column
example <- fread("./project/volume/data/raw/example_sub.csv")
# Combine id column with prediction data frame
result$id <- example$id

# Reorder columns so that id is the first column
result <- result[, c("id", setdiff(names(result), "id"))]

# Remove any NA columns introduced during prediction
result <- result[, !is.na(names(result))]

# Write out submission
fwrite(result, "./project/volume/data/processed/Submisson6.csv")
