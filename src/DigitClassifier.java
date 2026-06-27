// CST 3170 Coursework - Digit Classifier
// Student: Yusuph Cassim Zacharia
// Student ID: M00850052

public class DigitClassifier {

    // ==================== CONSTANTS ====================
    private static final int NUM_FEATURES = 64;
    private static final int NUM_CLASSES = 10;
    private static final int MAX_SAMPLES = 2000;

    // MLP Constants
    private static final int INPUT_NEURONS = NUM_FEATURES;
    private static final int HIDDEN_NEURONS = 32;
    private static final int OUTPUT_NEURONS = NUM_CLASSES;
    private static final double LEARNING_RATE = 0.1;
    private static final int EPOCHS = 100;

    // ==================== DATA STRUCTURES ====================
    static class Dataset {
        int[][] features;
        int[] labels;
        int size;

        Dataset(int maxSamples) {
            features = new int[maxSamples][NUM_FEATURES];
            labels = new int[maxSamples];
            size = 0;
        }
    }

    // ==================== MLP IMPLEMENTATION ====================
    static class SimpleMLP {
        // Weights and biases
        double[][] weightsInputHidden;
        double[][] weightsHiddenOutput;
        double[] biasHidden;
        double[] biasOutput;

        java.util.Random random = new java.util.Random();

        public SimpleMLP() {
            // Initialize weights with random values between -0.5 and 0.5
            weightsInputHidden = new double[INPUT_NEURONS][HIDDEN_NEURONS];
            weightsHiddenOutput = new double[HIDDEN_NEURONS][OUTPUT_NEURONS];
            biasHidden = new double[HIDDEN_NEURONS];
            biasOutput = new double[OUTPUT_NEURONS];

            initializeWeights();
        }

        private void initializeWeights() {
            // Initialize input to hidden weights
            for (int i = 0; i < INPUT_NEURONS; i++) {
                for (int j = 0; j < HIDDEN_NEURONS; j++) {
                    weightsInputHidden[i][j] = random.nextDouble() - 0.5;
                }
            }

            // Initialize hidden to output weights
            for (int i = 0; i < HIDDEN_NEURONS; i++) {
                for (int j = 0; j < OUTPUT_NEURONS; j++) {
                    weightsHiddenOutput[i][j] = random.nextDouble() - 0.5;
                }
            }

            // Initialize biases
            for (int i = 0; i < HIDDEN_NEURONS; i++) {
                biasHidden[i] = random.nextDouble() - 0.5;
            }
            for (int i = 0; i < OUTPUT_NEURONS; i++) {
                biasOutput[i] = random.nextDouble() - 0.5;
            }
        }

        /**
         * Sigmoid activation function
         */
        private double sigmoid(double x) {
            return 1.0 / (1.0 + Math.exp(-x));
        }

        /**
         * Derivative of sigmoid function
         */
        private double sigmoidDerivative(double x) {
            return x * (1.0 - x);
        }

        /**
         * Softmax function for output layer
         */
        private double[] softmax(double[] x) {
            double[] result = new double[x.length];
            double sum = 0.0;

            // Subtract max for numerical stability
            double max = x[0];
            for (double value : x) {
                if (value > max) max = value;
            }

            for (int i = 0; i < x.length; i++) {
                result[i] = Math.exp(x[i] - max);
                sum += result[i];
            }

            for (int i = 0; i < x.length; i++) {
                result[i] /= sum;
            }

            return result;
        }

        /**
         * Forward pass through the network
         */
        private double[] forwardPass(int[] input) {
            // Convert input to double and normalize to [0, 1]
            double[] normalizedInput = new double[INPUT_NEURONS];
            for (int i = 0; i < INPUT_NEURONS; i++) {
                normalizedInput[i] = input[i] / 16.0; // Normalize from 0-16 to 0-1
            }

            // Input to hidden layer
            double[] hiddenInputs = new double[HIDDEN_NEURONS];
            double[] hiddenOutputs = new double[HIDDEN_NEURONS];

            for (int j = 0; j < HIDDEN_NEURONS; j++) {
                hiddenInputs[j] = biasHidden[j];
                for (int i = 0; i < INPUT_NEURONS; i++) {
                    hiddenInputs[j] += normalizedInput[i] * weightsInputHidden[i][j];
                }
                hiddenOutputs[j] = sigmoid(hiddenInputs[j]);
            }

            // Hidden to output layer
            double[] outputInputs = new double[OUTPUT_NEURONS];
            for (int j = 0; j < OUTPUT_NEURONS; j++) {
                outputInputs[j] = biasOutput[j];
                for (int i = 0; i < HIDDEN_NEURONS; i++) {
                    outputInputs[j] += hiddenOutputs[i] * weightsHiddenOutput[i][j];
                }
            }

            // Apply softmax to output
            return softmax(outputInputs);
        }

        /**
         * Train the MLP on a dataset
         */
        public void train(Dataset trainingData, int epochs) {
            System.out.printf("Training MLP for %d epochs...\n", epochs);

            for (int epoch = 0; epoch < epochs; epoch++) {
                double totalError = 0.0;

                for (int sample = 0; sample < trainingData.size; sample++) {
                    // Forward pass
                    double[] normalizedInput = new double[INPUT_NEURONS];
                    for (int i = 0; i < INPUT_NEURONS; i++) {
                        normalizedInput[i] = trainingData.features[sample][i] / 16.0;
                    }

                    double[] hiddenInputs = new double[HIDDEN_NEURONS];
                    double[] hiddenOutputs = new double[HIDDEN_NEURONS];

                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        hiddenInputs[j] = biasHidden[j];
                        for (int i = 0; i < INPUT_NEURONS; i++) {
                            hiddenInputs[j] += normalizedInput[i] * weightsInputHidden[i][j];
                        }
                        hiddenOutputs[j] = sigmoid(hiddenInputs[j]);
                    }

                    double[] outputInputs = new double[OUTPUT_NEURONS];
                    for (int j = 0; j < OUTPUT_NEURONS; j++) {
                        outputInputs[j] = biasOutput[j];
                        for (int i = 0; i < HIDDEN_NEURONS; i++) {
                            outputInputs[j] += hiddenOutputs[i] * weightsHiddenOutput[i][j];
                        }
                    }

                    double[] outputs = softmax(outputInputs);

                    // Calculate target (one-hot encoding)
                    double[] targets = new double[OUTPUT_NEURONS];
                    targets[trainingData.labels[sample]] = 1.0;

                    // Calculate output errors
                    double[] outputErrors = new double[OUTPUT_NEURONS];
                    for (int i = 0; i < OUTPUT_NEURONS; i++) {
                        outputErrors[i] = targets[i] - outputs[i];
                        totalError += Math.abs(outputErrors[i]);
                    }

                    // Backpropagate errors to hidden layer
                    double[] hiddenErrors = new double[HIDDEN_NEURONS];
                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        double error = 0.0;
                        for (int k = 0; k < OUTPUT_NEURONS; k++) {
                            error += outputErrors[k] * weightsHiddenOutput[j][k];
                        }
                        hiddenErrors[j] = error * sigmoidDerivative(hiddenOutputs[j]);
                    }

                    // Update weights and biases (output layer)
                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        for (int k = 0; k < OUTPUT_NEURONS; k++) {
                            weightsHiddenOutput[j][k] += LEARNING_RATE * outputErrors[k] * hiddenOutputs[j];
                        }
                    }

                    for (int k = 0; k < OUTPUT_NEURONS; k++) {
                        biasOutput[k] += LEARNING_RATE * outputErrors[k];
                    }

                    // Update weights and biases (hidden layer)
                    for (int i = 0; i < INPUT_NEURONS; i++) {
                        for (int j = 0; j < HIDDEN_NEURONS; j++) {
                            weightsInputHidden[i][j] += LEARNING_RATE * hiddenErrors[j] * normalizedInput[i];
                        }
                    }

                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        biasHidden[j] += LEARNING_RATE * hiddenErrors[j];
                    }
                }

                // Print progress every 10 epochs
                if ((epoch + 1) % 10 == 0) {
                    System.out.printf("Epoch %d, Average Error: %.4f\n", epoch + 1, totalError / trainingData.size);
                }
            }
        }

        /**
         * Predict class for a single instance
         */
        public int predict(int[] features) {
            double[] outputs = forwardPass(features);

            // Return index of highest output (predicted class)
            int predictedClass = 0;
            double maxOutput = outputs[0];
            for (int i = 1; i < outputs.length; i++) {
                if (outputs[i] > maxOutput) {
                    maxOutput = outputs[i];
                    predictedClass = i;
                }
            }

            return predictedClass;
        }
    }

    // ==================== MAIN METHOD ====================
    public static void main(String[] args) {
        System.out.println("Starting Digit Classification System...");

        String dataset1Path = "dataSet1.csv";
        String dataset2Path = "dataSet2.csv";

        try {
            // Load datasets
            Dataset dataset1 = loadDataset(dataset1Path);
            Dataset dataset2 = loadDataset(dataset2Path);

            System.out.printf("Dataset 1: %d samples%n", dataset1.size);
            System.out.printf("Dataset 2: %d samples%n", dataset2.size);

            if (dataset1.size > 0 && dataset2.size > 0) {
                // Run k-NN analysis
                runComprehensiveAnalysis(dataset1, dataset2);

                // Run MLP analysis
                runMLPAnalysis(dataset1, dataset2);

            } else {
                System.out.println("Error: One or both datasets are empty");
            }

        } catch (Exception e) {
            System.out.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }

    // ==================== MLP ANALYSIS METHODS ====================
    /**
     * Runs MLP two-fold test and analysis
     */
    static void runMLPAnalysis(Dataset dataset1, Dataset dataset2) {
        System.out.println("\n" + "=".repeat(60));
        System.out.println("MLP NEURAL NETWORK ANALYSIS");
        System.out.println("=".repeat(60));

        // Test different numbers of epochs
        int[] epochsList = {50, 100, 150};

        for (int epochs : epochsList) {
            System.out.printf("\n--- MLP with %d epochs ---%n", epochs);
            mlpTwoFoldTest(dataset1, dataset2, epochs);
        }

        // Detailed analysis with best parameters
        System.out.println("\n" + "=".repeat(50));
        System.out.println("DETAILED MLP ANALYSIS (100 epochs)");
        System.out.println("=".repeat(50));
        performDetailedMLPAnalysis(dataset1, dataset2, 100);
    }

    /**
     * Performs two-fold test for MLP
     */
    static void mlpTwoFoldTest(Dataset dataset1, Dataset dataset2, int epochs) {
        // Fold 1: Train on dataset1, Test on dataset2
        SimpleMLP mlp1 = new SimpleMLP();
        mlp1.train(dataset1, epochs);

        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions1[i] = mlp1.predict(dataset2.features[i]);
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2: Train on dataset2, Test on dataset1
        SimpleMLP mlp2 = new SimpleMLP();
        mlp2.train(dataset2, epochs);

        int[] predictions2 = new int[dataset1.size];
        for (int i = 0; i < dataset1.size; i++) {
            predictions2[i] = mlp2.predict(dataset1.features[i]);
        }
        double accuracy2 = calculateAccuracy(dataset1.labels, predictions2);

        double averageAccuracy = (accuracy1 + accuracy2) / 2.0;

        System.out.printf("Fold 1 Accuracy: %.4f (%.2f%%)%n", accuracy1, accuracy1 * 100);
        System.out.printf("Fold 2 Accuracy: %.4f (%.2f%%)%n", accuracy2, accuracy2 * 100);
        System.out.printf("Two-Fold Average Accuracy: %.4f (%.2f%%)%n", averageAccuracy, averageAccuracy * 100);
    }

    /**
     * Performs detailed MLP analysis with confusion matrix
     */
    static void performDetailedMLPAnalysis(Dataset dataset1, Dataset dataset2, int epochs) {
        SimpleMLP mlp = new SimpleMLP();
        mlp.train(dataset1, epochs);

        int[] predictions = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions[i] = mlp.predict(dataset2.features[i]);
        }

        int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
        printConfusionMatrix(confusionMatrix);
        analyzeConfusion(confusionMatrix);
        analyzeDigitDifficulty(confusionMatrix);
    }

    // ==================== COMPREHENSIVE ANALYSIS METHOD ====================
    /**
     * Runs all analyses: two-fold test, confusion matrices, and error analysis
     */
    static void runComprehensiveAnalysis(Dataset dataset1, Dataset dataset2) {
        System.out.println("\n" + "=".repeat(60));
        System.out.println("k-NN COMPREHENSIVE ANALYSIS");
        System.out.println("=".repeat(60));

        // Test different k values and distance metrics
        int[] kValues = {1, 3, 5, 7};
        String[] metrics = {"euclidean", "manhattan"};

        for (String metric : metrics) {
            System.out.println("\n" + "=".repeat(40));
            System.out.println("DISTANCE METRIC: " + metric.toUpperCase());
            System.out.println("=".repeat(40));

            for (int k : kValues) {
                twoFoldTest(dataset1, dataset2, k, metric);
            }
        }

        // Detailed confusion analysis for best parameters
        System.out.println("\n" + "=".repeat(60));
        System.out.println("DETAILED k-NN CONFUSION ANALYSIS (k=3, Euclidean)");
        System.out.println("=".repeat(60));
        performDetailedConfusionAnalysis(dataset1, dataset2, 3, "euclidean");
    }

    // ==================== DATA LOADING METHODS ====================
    /**
     * Loads a dataset from CSV file
     */
    static Dataset loadDataset(String filename) {
        Dataset dataset = new Dataset(MAX_SAMPLES);

        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.FileReader(filename));

            String line;
            int sampleCount = 0;

            while ((line = reader.readLine()) != null && sampleCount < MAX_SAMPLES) {
                if (line.trim().isEmpty()) continue;

                String[] values = line.split(",");

                if (values.length == NUM_FEATURES + 1) {
                    for (int i = 0; i < NUM_FEATURES; i++) {
                        dataset.features[sampleCount][i] = Integer.parseInt(values[i].trim());
                    }
                    dataset.labels[sampleCount] = Integer.parseInt(values[NUM_FEATURES].trim());
                    sampleCount++;
                }
            }

            dataset.size = sampleCount;
            reader.close();

        } catch (java.io.FileNotFoundException e) {
            System.out.println("File not found: " + filename);
            System.out.println("Please ensure dataSet1.csv and dataSet2.csv are in the project root directory");
        } catch (Exception e) {
            System.out.println("Error reading file " + filename + ": " + e.getMessage());
        }

        return dataset;
    }

    // ==================== DISTANCE CALCULATION METHODS ====================
    /**
     * Calculates Euclidean distance between two feature vectors
     */
    static double euclideanDistance(int[] a, int[] b) {
        double sum = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }

    /**
     * Calculates Manhattan distance between two feature vectors
     */
    static double manhattanDistance(int[] a, int[] b) {
        double sum = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    // ==================== K-NN CLASSIFICATION METHODS ====================
    /**
     * k-NN classification using specified distance metric
     */
    static int knnClassify(Dataset trainingData, int[] testInstance, int k, String distanceMetric) {
        // Array to store distances and labels: [distance, label]
        double[][] distances = new double[trainingData.size][2];

        // Calculate distances to all training instances
        for (int i = 0; i < trainingData.size; i++) {
            double distance;
            if ("manhattan".equals(distanceMetric)) {
                distance = manhattanDistance(trainingData.features[i], testInstance);
            } else {
                distance = euclideanDistance(trainingData.features[i], testInstance);
            }
            distances[i][0] = distance;
            distances[i][1] = trainingData.labels[i];
        }

        // Sort by distance (simple bubble sort)
        for (int i = 0; i < trainingData.size - 1; i++) {
            for (int j = 0; j < trainingData.size - i - 1; j++) {
                if (distances[j][0] > distances[j + 1][0]) {
                    double tempDist = distances[j][0];
                    double tempLabel = distances[j][1];
                    distances[j][0] = distances[j + 1][0];
                    distances[j][1] = distances[j + 1][1];
                    distances[j + 1][0] = tempDist;
                    distances[j + 1][1] = tempLabel;
                }
            }
        }

        // Count votes from k nearest neighbors
        int[] votes = new int[NUM_CLASSES];
        for (int i = 0; i < k; i++) {
            int label = (int) distances[i][1];
            if (label >= 0 && label < NUM_CLASSES) {
                votes[label]++;
            }
        }

        // Find label with most votes
        int predictedLabel = 0;
        int maxVotes = votes[0];
        for (int i = 1; i < NUM_CLASSES; i++) {
            if (votes[i] > maxVotes) {
                maxVotes = votes[i];
                predictedLabel = i;
            }
        }

        return predictedLabel;
    }

    // ==================== TWO-FOLD TEST METHODS ====================
    /**
     * Performs proper two-fold cross-validation and returns average accuracy
     */
    static double twoFoldTest(Dataset dataset1, Dataset dataset2, int k, String distanceMetric) {
        System.out.printf("\n--- k-NN with k=%d, %s distance ---%n", k, distanceMetric);

        // Fold 1: Train on dataset1, Test on dataset2
        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions1[i] = knnClassify(dataset1, dataset2.features[i], k, distanceMetric);
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2: Train on dataset2, Test on dataset1
        int[] predictions2 = new int[dataset1.size];
        for (int i = 0; i < dataset1.size; i++) {
            predictions2[i] = knnClassify(dataset2, dataset1.features[i], k, distanceMetric);
        }
        double accuracy2 = calculateAccuracy(dataset1.labels, predictions2);

        double averageAccuracy = (accuracy1 + accuracy2) / 2.0;

        System.out.printf("Fold 1 Accuracy: %.4f (%.2f%%)%n", accuracy1, accuracy1 * 100);
        System.out.printf("Fold 2 Accuracy: %.4f (%.2f%%)%n", accuracy2, accuracy2 * 100);
        System.out.printf("Two-Fold Average Accuracy: %.4f (%.2f%%)%n", averageAccuracy, averageAccuracy * 100);

        return averageAccuracy;
    }

    // ==================== CONFUSION MATRIX METHODS ====================
    /**
     * Generates a confusion matrix for detailed error analysis
     */
    static int[][] generateConfusionMatrix(int[] trueLabels, int[] predictedLabels) {
        int[][] matrix = new int[NUM_CLASSES][NUM_CLASSES];

        for (int i = 0; i < trueLabels.length; i++) {
            int trueLabel = trueLabels[i];
            int predictedLabel = predictedLabels[i];
            matrix[trueLabel][predictedLabel]++;
        }

        return matrix;
    }

    /**
     * Prints confusion matrix in a readable format
     */
    static void printConfusionMatrix(int[][] matrix) {
        System.out.println("\nConfusion Matrix:");
        System.out.println("Rows: True Labels, Columns: Predicted Labels");
        System.out.print("    ");
        for (int i = 0; i < NUM_CLASSES; i++) {
            System.out.printf("%4d", i);
        }
        System.out.println();

        for (int i = 0; i < NUM_CLASSES; i++) {
            System.out.printf("%2d: ", i);
            for (int j = 0; j < NUM_CLASSES; j++) {
                System.out.printf("%4d", matrix[i][j]);
            }
            System.out.println();
        }
    }

    /**
     * Analyzes confusion matrix to find common misclassifications
     */
    static void analyzeConfusion(int[][] matrix) {
        System.out.println("\nError Analysis:");

        for (int i = 0; i < NUM_CLASSES; i++) {
            int correct = matrix[i][i];
            int total = 0;
            for (int j = 0; j < NUM_CLASSES; j++) {
                total += matrix[i][j];
            }
            double accuracy = (double) correct / total * 100;
            System.out.printf("Digit %d: %d/%d correct (%.1f%%)", i, correct, total, accuracy);

            // Find most common confusion
            int maxConfusion = 0;
            int confusedWith = -1;
            for (int j = 0; j < NUM_CLASSES; j++) {
                if (j != i && matrix[i][j] > maxConfusion) {
                    maxConfusion = matrix[i][j];
                    confusedWith = j;
                }
            }
            if (maxConfusion > 0) {
                System.out.printf(" - Most confused with %d (%d times)%n", confusedWith, maxConfusion);
            } else {
                System.out.printf(" - Perfect classification%n");
            }
        }
    }

    // ==================== EVALUATION METHODS ====================
    /**
     * Calculates classification accuracy
     */
    static double calculateAccuracy(int[] trueLabels, int[] predictedLabels) {
        if (trueLabels.length != predictedLabels.length) {
            throw new IllegalArgumentException("Label arrays must have same length");
        }

        int correct = 0;
        for (int i = 0; i < trueLabels.length; i++) {
            if (trueLabels[i] == predictedLabels[i]) {
                correct++;
            }
        }

        return (double) correct / trueLabels.length;
    }

    /**
     * Performs detailed confusion analysis for report
     */
    static void performDetailedConfusionAnalysis(Dataset dataset1, Dataset dataset2, int k, String distanceMetric) {
        // Use fold 1 for detailed analysis
        int[] predictions = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions[i] = knnClassify(dataset1, dataset2.features[i], k, distanceMetric);
        }

        int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
        printConfusionMatrix(confusionMatrix);
        analyzeConfusion(confusionMatrix);

        // Additional analysis: find hardest and easiest digits
        analyzeDigitDifficulty(confusionMatrix);
    }

    /**
     * Analyzes which digits are hardest/easiest to classify
     */
    static void analyzeDigitDifficulty(int[][] matrix) {
        System.out.println("\nDigit Difficulty Analysis:");
        double[] accuracies = new double[NUM_CLASSES];

        for (int i = 0; i < NUM_CLASSES; i++) {
            int correct = matrix[i][i];
            int total = 0;
            for (int j = 0; j < NUM_CLASSES; j++) {
                total += matrix[i][j];
            }
            accuracies[i] = (double) correct / total * 100;
        }

        // Find easiest and hardest digits
        int easiest = 0, hardest = 0;
        for (int i = 1; i < NUM_CLASSES; i++) {
            if (accuracies[i] > accuracies[easiest]) easiest = i;
            if (accuracies[i] < accuracies[hardest]) hardest = i;
        }

        System.out.printf("Easiest digit: %d (%.1f%% accuracy)%n", easiest, accuracies[easiest]);
        System.out.printf("Hardest digit: %d (%.1f%% accuracy)%n", hardest, accuracies[hardest]);
    }
}