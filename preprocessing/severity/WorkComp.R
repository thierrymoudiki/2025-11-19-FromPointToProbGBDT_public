#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for WorkComp - severity

library(fastDummies)
library(dplyr)

dataset_final <- read.csv("data_workcomp.csv")

seed <- 20231103
set.seed(seed)

# train-test: 85 %-15 %
nrow(dataset_final) * 0.15

test_id <- sample(1:nrow(dataset_final), size = 8100, replace = FALSE)
dat_train <- dataset_final[-test_id, ]
dat_test <- dataset_final[test_id, ]

# Remove line index
row.names(dat_train) <- NULL
row.names(dat_test) <- NULL

# Training data
train <- dat_train[, c(-1, -2, -3, -25)]
colnames(train)[22] <- "Total.Claim.Amount"

train <- train %>% filter(MaritalStatus != "U" & Gender != "U" &
                              Total.Claim.Amount < 1000000)

train$Gender <- as.factor(train$Gender)
train$MaritalStatus <- as.factor(train$MaritalStatus)
train$PartTimeFullTime <- as.factor(train$PartTimeFullTime)

# Test data
test <- dat_test[, c(-1, -2, -3, -25)]
colnames(test)[22] <- "Total.Claim.Amount"
test <- test %>% filter(MaritalStatus != "U" & Gender != "U" &
                            Total.Claim.Amount < 1000000)


test$Gender <- factor(test$Gender, levels = levels(train$Gender))
test$MaritalStatus <- factor(test$MaritalStatus, levels = levels(train$MaritalStatus))
test$PartTimeFullTime <- factor(test$PartTimeFullTime,
                                levels = levels(train$PartTimeFullTime))

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(2:3, 7)

tmp <- full_data[, categorielles]
tmp1 <- dummy_cols(tmp, remove_first_dummy = TRUE)
tmp1 <- tmp1[, -(1:length(categorielles))]
d <- data.frame(full_data[, -categorielles], tmp1)
m <- as.matrix(d)
variablereponse <- 19
train_y <- m[id_train, variablereponse]
train_x <- m[id_train, -variablereponse]

test_y <- m[-id_train, variablereponse]
test_x <- m[-id_train, -variablereponse]

noms_variables <- colnames(train_x)