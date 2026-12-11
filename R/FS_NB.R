##################################################.
## Project: Flood susceptibility mapping using machine learning
## Script purpose: Naive Bayes (NB) in CARET package
## Adapted by: Oinam Nivia
## Original landslide susceptibility workflow by: Omar AlThuwaynee
##################################################.

# Packages --------------------------------------------------------------------
# install.packages(c("raster", "sp", "caret", "ggplot2", "pROC", "klaR"))
# (run the line above once, without the #, if the packages are not installed)

library(raster)       # raster processing
library(sp)           # spatial data
library(caret)        # machine learning
library(ggplot2)      # plotting
library(pROC)         # ROC curve and AUC
library(klaR)

# 1 Data preparation ----------------------------------------------------------

setwd("D:/Folder")
dir.create("D:/Folder/resampled", showWarnings = FALSE)
dir.create("D:/Folder/outputs", showWarnings = FALSE)
# creates the folders for resampled rasters and results (if they do not exist yet)


# 1-1 Training data -----------------------------------------------------------

data_train <- read.csv("D:/Folder/Training.csv", header = T)
data_train <- na.omit(data_train)
# removes rows with missing values
data_train <- data.frame(data_train)

# Aspect: degrees -> 8 classes
ASPECTr <- cut(data_train$ASPECT, seq(0, 361, 45), right = FALSE,
               labels = c("a", "b", "c", "d", "e", "f", "g", "h"))
# groups aspect (0-360 degrees) into 8 classes of 45 degrees: a = 0-45, b = 45-90 ... h = 315-360
table(ASPECTr)
ASPECTr <- factor(ASPECTr)

flags = data.frame(Reduce(cbind, lapply(levels(ASPECTr), function(x){(ASPECTr == x)*1})))
# makes one 0/1 column per aspect class (1 = the point falls in that class, 0 = it does not)
names(flags) = levels(ASPECTr)
data_train = cbind(data_train, flags)
# adds the 8 aspect columns to the data
data_train$ASPECT <- NULL
# removes the original aspect column

# Land cover: class codes -> 0/1 columns
LANDCOVERTr <- cut(data_train$LANDCOVER, seq(0, 5, 1), right = FALSE,
                   labels = c("l0", "l1", "l2", "l3", "l4"))
# land cover codes 0, 1, 2, 3, 4 become classes l0 to l4
table(LANDCOVERTr)

flags = data.frame(Reduce(cbind, lapply(levels(LANDCOVERTr), function(x){(LANDCOVERTr == x)*1})))
names(flags) = levels(LANDCOVERTr)
data_train = cbind(data_train, flags)
data_train$LANDCOVER <- NULL
# removes the original land cover column
data_train$l4 <- NULL
# one class is dropped: when l0-l3 are all 0 the point must be l4, so the column adds nothing

as.data.frame(table(data_train$Training))
# number of flood (1) and non-flood (0) points

# Min-max scaling (0 to 1)
maxs <- apply(data_train, 2, max)
mins <- apply(data_train, 2, min)
# maximum and minimum of every column
scaled_train <- as.data.frame(scale(data_train, center = mins, scale = maxs - mins))
# rescales every column with (x - min) / (max - min)
scaled_t <- scaled_train
scaled_t$Training <- ifelse(scaled_t$Training == 1, "yes", "no")
# label written as "yes"/"no" so caret treats it as a classification problem


# 1-2 Testing data ------------------------------------------------------------

data_test <- read.csv("D:/Folder/Testing.csv", header = T)
data_test <- na.omit(data_test)
data_test <- data.frame(data_test)
as.data.frame(table(data_test$Testing))

ASPECTe <- cut(data_test$ASPECT, seq(0, 361, 45), right = FALSE,
               labels = c("a", "b", "c", "d", "e", "f", "g", "h"))
ASPECTe <- factor(ASPECTe)
flagse = data.frame(Reduce(cbind, lapply(levels(ASPECTe), function(x){(ASPECTe == x)*1})))
names(flagse) = levels(ASPECTe)
data_test = cbind(data_test, flagse)
data_test$ASPECT <- NULL

LANDCOVERTe <- cut(data_test$LANDCOVER, seq(0, 5, 1), right = FALSE,
                   labels = c("l0", "l1", "l2", "l3", "l4"))
flags = data.frame(Reduce(cbind, lapply(levels(LANDCOVERTe), function(x){(LANDCOVERTe == x)*1})))
names(flags) = levels(LANDCOVERTe)
data_test = cbind(data_test, flags)
data_test$LANDCOVER <- NULL
data_test$l4 <- NULL

maxs <- apply(data_test, 2, max)
mins <- apply(data_test, 2, min)
scaled_test <- as.data.frame(scale(data_test, center = mins, scale = maxs - mins))
scaled_tst <- scaled_test
scaled_tst$Testing <- ifelse(scaled_tst$Testing == 1, "yes", "no")


# 1-3 All points in one table -------------------------------------------------

scaled_tst$Flood = scaled_tst$Testing
scaled_t$Flood = scaled_t$Training
# common label column "Flood" for both tables

All_incidents <- merge(scaled_tst[, names(scaled_tst) != "Testing"],
                       scaled_t[, names(scaled_t) != "Training"], all = TRUE)
# joins training and testing points into one table (all = TRUE keeps every row)
All_incidents <- All_incidents[, c("Flood", setdiff(names(All_incidents), "Flood"))]
# moves the Flood column to the first position

scaled_tst$Flood = NULL
scaled_t$Flood = NULL


# Number of perfect splits per factor
number.perfect.splits <- apply(X = All_incidents[, -1], MARGIN = 2, FUN = function(col){
  t <- table(All_incidents$Flood, col)
  sum(t == 0)})
# for each factor, counts values that occur only in flood or only in non-flood points
order <- order(number.perfect.splits, decreasing = TRUE)
number.perfect.splits <- number.perfect.splits[order]

par(mar = c(10, 2, 2, 2))
barplot(number.perfect.splits, main = "Number of perfect splits vs feature",
        xlab = "", ylab = "Feature", las = 3, col = "wheat")


# 1-4 Data visualisation ------------------------------------------------------

data_train2 = data_train
data_train2$Training <- ifelse(data_train2$Training == 1, "yes", "no")
data_test2 = data_test
data_test2$Testing <- ifelse(data_test2$Testing == 1, "yes", "no")
data_test2$Flood = data_test2$Testing
data_train2$Flood = data_train2$Training

All_incidents_original <- merge(data_train2[, names(data_train2) != "Training"],
                                data_test2[, names(data_test2) != "Testing"], all = TRUE)
# all points with their original (unscaled) values, for plotting

ggplot(All_incidents_original, aes(ELEVATION, colour = Flood)) +
  geom_freqpoly(binwidth = 1) + labs(title = "Elevation distribution by flood occurrence")

ggplot(All_incidents_original, aes(SLOPE, colour = Flood)) +
  geom_freqpoly(binwidth = 1) + labs(title = "Slope distribution by flood occurrence")


# 2 Modelling -----------------------------------------------------------------

myControl <- trainControl(method = "repeatedcv", number = 20, repeats = 8)
# repeated 20-fold cross-validation, repeated 8 times

# Step 1: grid search
scaled_t$Training = factor(scaled_t$Training)
tune_gridNaive <- expand.grid(fL = c(0, 0.5, 1.0),       # Laplace correction
                              usekernel = T,             # kernel density instead of normal distribution
                              adjust = c(0, 0.5, 1.0))   # bandwidth adjustment of the kernel

set.seed(849)
# fixed random seed so results are the same every run
fit.nb_search <- train(Training ~ ., data = scaled_t, method = "nb", tuneGrid = tune_gridNaive,
                       metric = "Accuracy", preProc = c("center", "scale"), trControl = myControl)
# Training ~ . means: predict Training from all other columns
summaryRes = fit.nb_search$results
head(summaryRes[order(summaryRes$Accuracy, decreasing = TRUE), ], n = 6)
# shows the 6 best combinations, sorted by accuracy

# Step 2: final model (fL = 0, usekernel = TRUE, adjust = 1.0)
tune_gridNaive2 <- expand.grid(fL = 0, usekernel = T, adjust = 1.0)

set.seed(849)
fit.nb_final <- train(Training ~ ., data = scaled_t, method = "nb", tuneGrid = tune_gridNaive2,
                      metric = "Accuracy", preProc = c("center", "scale"), trControl = myControl)
fit.nb_final$results
plot(varImp(fit.nb_final), main = "NB final model")

p1 <- predict(fit.nb_final, scaled_tst[, names(scaled_tst) != "Testing"], type = "raw")
# predicted class of the testing points (label column removed)
confusionMatrix(p1, as.factor(scaled_tst$Testing))
# compares predicted and observed classes: accuracy, kappa, sensitivity, specificity


# 3 ROC curve and AUC (testing data) ------------------------------------------

predictions1 <- as.data.frame(predict(fit.nb_final, scaled_test, type = "prob"))
# predicted probability of "no" and "yes" (flood) for every testing point
predictions1$predict <- names(predictions1)[1:2][apply(predictions1[, 1:2], 1, which.max)]
# predicted class = the class with the higher probability
predictions1$observed <- as.factor(scaled_tst$Testing)
head(predictions1)

roc.yes <- roc(ifelse(predictions1$observed == "yes", "no-yes", "yes"), as.numeric(predictions1$yes))
roc.no <- roc(ifelse(predictions1$observed == "no", "no-no", "no"), as.numeric(predictions1$no))
# ROC curves: observed class vs predicted probability, for flood and non-flood

plot(roc.no, col = "green", main = "NB final model prediction ROC plot using testing data", xlim = c(0.44, 0.1))
lines(roc.yes, col = "red")

results = c("Yes AUC" = roc.yes$auc)
print(results)
legend("topleft", paste0("AUC = ", round(roc.yes$auc, 2)), fill = c("red"), inset = (0.42))
# AUC value is taken from the calculation, not typed in


# 4 Final model on all points -------------------------------------------------

All_incidents$Flood = factor(All_incidents$Flood)
set.seed(849)
fit.nbAll <- train(Flood ~ ., data = All_incidents, method = "nb", metric = "Accuracy",
                   tuneGrid = tune_gridNaive2, preProc = c("center", "scale"),
                   trControl = trainControl(method = "none"))
# same model trained on training + testing points together, used for the map
# method = "none": no cross-validation, the model is fitted once with the fixed settings
X.nbAll = varImp(fit.nbAll)
plot(X.nbAll, main = "Variable importance - NB (all points)")

jpeg("D:/Folder/outputs/varImportance_All_NB.jpg", width = 800, height = 700)
# opens an image file; the next plot is drawn into it
plot(X.nbAll, main = "Variable importance - NB (all points)")
dev.off()
# closes and saves the image file


# 5 Flood probability map -----------------------------------------------------

# 5-1 Load rasters
CURVATURE = raster("D:/Folder/CURVATURE.tif")
RIVER     = raster("D:/Folder/RIVER.tif")
ASPECT    = raster("D:/Folder/ASPECT.tif")
LANDCOVER = raster("D:/Folder/LANDCOVER.tif")
ELEVATION = raster("D:/Folder/ELEVATION.tif")
LITHOLOGY = raster("D:/Folder/LITHOLOGY.tif")
CI        = raster("D:/Folder/CI.tif")
NDVI      = raster("D:/Folder/NDVI.tif")
RAINFALL  = raster("D:/Folder/RAINFALL.tif")
SLOPE     = raster("D:/Folder/SLOPE.tif")
SPI       = raster("D:/Folder/SPI.tif")
TPI       = raster("D:/Folder/TPI.tif")
TWI       = raster("D:/Folder/TWI.tif")
ROAD      = raster("D:/Folder/ROAD.tif")

extent(LANDCOVER)
# check the extent of each raster; all must match before stacking

# 5-2 Resample all rasters to the land cover grid
CURVATURE_r <- resample(CURVATURE, LANDCOVER, method = "bilinear")
# gives the raster the same cell size, extent and alignment as LANDCOVER
RIVER_r     <- resample(RIVER, LANDCOVER, method = "bilinear")
ASPECT_r    <- resample(ASPECT, LANDCOVER, method = "bilinear")
ELEVATION_r <- resample(ELEVATION, LANDCOVER, method = "bilinear")
LITHOLOGY_r <- resample(LITHOLOGY, LANDCOVER, method = "bilinear")
CI_r        <- resample(CI, LANDCOVER, method = "bilinear")
NDVI_r      <- resample(NDVI, LANDCOVER, method = "bilinear")
RAINFALL_r  <- resample(RAINFALL, LANDCOVER, method = "bilinear")
SLOPE_r     <- resample(SLOPE, LANDCOVER, method = "bilinear")
SPI_r       <- resample(SPI, LANDCOVER, method = "bilinear")
TPI_r       <- resample(TPI, LANDCOVER, method = "bilinear")
TWI_r       <- resample(TWI, LANDCOVER, method = "bilinear")
ROAD_r      <- resample(ROAD, LANDCOVER, method = "bilinear")

writeRaster(CURVATURE_r, filename = "D:/Folder/resampled/CURVATURE.tif", format = "GTiff", overwrite = TRUE)
writeRaster(RIVER_r,     filename = "D:/Folder/resampled/RIVER.tif",     format = "GTiff", overwrite = TRUE)
writeRaster(ASPECT_r,    filename = "D:/Folder/resampled/ASPECT.tif",    format = "GTiff", overwrite = TRUE)
writeRaster(ELEVATION_r, filename = "D:/Folder/resampled/ELEVATION.tif", format = "GTiff", overwrite = TRUE)
writeRaster(LITHOLOGY_r, filename = "D:/Folder/resampled/LITHOLOGY.tif", format = "GTiff", overwrite = TRUE)
writeRaster(CI_r,        filename = "D:/Folder/resampled/CI.tif",        format = "GTiff", overwrite = TRUE)
writeRaster(NDVI_r,      filename = "D:/Folder/resampled/NDVI.tif",      format = "GTiff", overwrite = TRUE)
writeRaster(RAINFALL_r,  filename = "D:/Folder/resampled/RAINFALL.tif",  format = "GTiff", overwrite = TRUE)
writeRaster(SLOPE_r,     filename = "D:/Folder/resampled/SLOPE.tif",     format = "GTiff", overwrite = TRUE)
writeRaster(SPI_r,       filename = "D:/Folder/resampled/SPI.tif",       format = "GTiff", overwrite = TRUE)
writeRaster(TPI_r,       filename = "D:/Folder/resampled/TPI.tif",       format = "GTiff", overwrite = TRUE)
writeRaster(TWI_r,       filename = "D:/Folder/resampled/TWI.tif",       format = "GTiff", overwrite = TRUE)
writeRaster(LANDCOVER,   filename = "D:/Folder/resampled/LANDCOVER.tif", format = "GTiff", overwrite = TRUE)
writeRaster(ROAD_r,      filename = "D:/Folder/resampled/ROAD.tif",      format = "GTiff", overwrite = TRUE)

# 5-3 Stack rasters and convert to a table
Stack_List = list.files(path = "D:/Folder/resampled", pattern = "tif$", full.names = TRUE)
# list of all .tif files in the resampled folder
Rasters = stack(Stack_List)
# puts all rasters into one multi-layer object; layer names come from the file names
names(Rasters)

Rasters.df = as.data.frame(Rasters, xy = TRUE, na.rm = TRUE)
# one row per pixel: x, y and one column per factor; pixels with NoData are removed
head(Rasters.df, 1)

Rasters.df_N <- Rasters.df[, !(names(Rasters.df) %in% c("x", "y"))]
# removes the x and y coordinate columns (kept in Rasters.df to rebuild the map)

# 5-4 Same aspect and land cover classes as the training data
ASPECTras <- cut(Rasters.df_N$ASPECT, seq(0, 361, 45), right = FALSE,
                 labels = c("a", "b", "c", "d", "e", "f", "g", "h"))
ASPECTras <- factor(ASPECTras)
flagsras = data.frame(Reduce(cbind, lapply(levels(ASPECTras), function(x){(ASPECTras == x)*1})))
names(flagsras) = levels(ASPECTras)
Rasters.df_N = cbind(Rasters.df_N, flagsras)
Rasters.df_N$ASPECT <- NULL

LANDCOVERras <- cut(Rasters.df_N$LANDCOVER, seq(0, 5, 1), right = FALSE,
                    labels = c("l0", "l1", "l2", "l3", "l4"))
LANDCOVERras <- factor(LANDCOVERras)
flagsras = data.frame(Reduce(cbind, lapply(levels(LANDCOVERras), function(x){(LANDCOVERras == x)*1})))
names(flagsras) = levels(LANDCOVERras)
Rasters.df_N = cbind(Rasters.df_N, flagsras)
Rasters.df_N$LANDCOVER <- NULL
Rasters.df_N$l4 <- NULL
str(Rasters.df_N)

# 5-5 Min-max scaling
maxss <- apply(Rasters.df_N, 2, max)
minss <- apply(Rasters.df_N, 2, min)
Rasters.df_N_scaled <- as.data.frame(scale(Rasters.df_N, center = minss, scale = maxss - minss))

# 5-6 Flood probability map
p3 <- as.data.frame(predict(fit.nbAll, Rasters.df_N_scaled, type = "prob"))
# probability of flood ("yes") and non-flood ("no") for every pixel
summary(p3)
Rasters.df$Levels_yes <- p3$yes
Rasters.df$Levels_no <- p3$no

x <- SpatialPointsDataFrame(as.data.frame(Rasters.df)[, c("x", "y")], data = Rasters.df)
# turns the pixel table back into spatial points using the x, y columns
r_ave_yes <- rasterFromXYZ(as.data.frame(x)[, c("x", "y", "Levels_yes")])
# converts the points into a raster of flood probability
proj4string(r_ave_yes) = CRS(projection(ELEVATION))
# copies the projection from the elevation raster

r_ave_no <- rasterFromXYZ(as.data.frame(x)[, c("x", "y", "Levels_no")])
proj4string(r_ave_no) = CRS(projection(ELEVATION))

# Plot maps
spplot(r_ave_yes, main = "Flood susceptibility - NB")
writeRaster(r_ave_yes, filename = "D:/Folder/outputs/NB_Flood.tif", format = "GTiff", overwrite = TRUE)

spplot(r_ave_no, main = "Non-flood - NB")
writeRaster(r_ave_no, filename = "D:/Folder/outputs/NB_Non_Flood.tif", format = "GTiff", overwrite = TRUE)
