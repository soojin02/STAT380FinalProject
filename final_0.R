rm(list = ls())
library(data.table)
library(Rtsne)

# Read in data
train <- fread("./project/volume/data/raw/kaggle_train.csv")
test <- fread("./project/volume/data/raw/kaggle_test.csv")
train_emb <- fread("./project/volume/data/raw/train_emb.csv")
test_emb <- fread("./project/volume/data/raw/test_emb.csv")

# categories => numeric values
reddit_mapping <- c("cars" = 0, "CFB" = 1, "Cooking" = 2, "MachineLearning" = 3,
                    "magicTCG" = 4, "politics" = 5, "RealEstate" = 6, "science" = 7,
                    "StockMarket" = 8, "travel" = 9, "videogames" = 10)

# Change reddit => numeric values
train$reddit <- factor(train$reddit, levels = names(reddit_mapping))
train$reddit <- as.integer(train$reddit)

train_emb$reddit <- train$reddit
train_emb$id <- train$id
test_emb$reddit <- 11 
test_emb$id <- test$id

# Rbind train_emb + test_emb
master <- rbind(train_emb, test_emb)

# PCA
v_data <- as.data.frame(master[, 1:512])
pca <- prcomp(v_data)
pca_dt <- as.data.table(pca$x[, 1:10])

# t-SNE
tsne <- Rtsne(pca_dt, pca = FALSE, dims = 3, perplexity = 70, check_duplicates = FALSE, max_iter = 500)
tsne_dt <- as.data.table(tsne$Y)

master$tsne1 <- tsne_dt$V1
master$tsne2 <- tsne_dt$V2
master$tsne3 <- tsne_dt$V3

master1 <- master[,.(tsne1,tsne2,tsne3,reddit)]
master1 <- cbind(master1,pca_dt[,1:10])


# Separate back into train and test
train <- master[!(reddit %in% 11)]
test <- master[reddit %in% 11]

# Write out files
fwrite(train, "./project/volume/data/interim/train.csv")
fwrite(test, "./project/volume/data/interim/test.csv")
