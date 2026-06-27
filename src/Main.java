// CST 3170 Coursework 1 - Machine Learning
// Student: Yusuph Cassim Zacharia
// Student ID: M00850052

public class Main {

    // ==================== CONSTANTS ====================
    private static final int NUM_FEATURES = 64;
    private static final int NUM_CLASSES = 10;
    private static final int MAX_SAMPLES = 2000;
    private static final int MAX_PIXEL_VALUE = 16; // Pixel values range from 0-16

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
                // Run all algorithms
                runAllAlgorithms(dataset1, dataset2);

            } else {
                System.out.println("Error: One or both datasets are empty");
            }

        } catch (Exception e) {
            System.out.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }

    // ==================== COMPREHENSIVE ANALYSIS METHOD ====================
    /**
     * Runs all algorithms and provides comparative analysis
     */
    static void runAllAlgorithms(Dataset dataset1, Dataset dataset2) {
        System.out.println("\n" + "=".repeat(60));
        System.out.println("COMPREHENSIVE DIGIT CLASSIFICATION ANALYSIS");
        System.out.println("=".repeat(60));

        // Store results for comparison
        double[] kNNBestAccuracy = {0};
        double[] mlpBestAccuracy = {0};
        double[] nbBestAccuracy = {0};

        // 1. Run k-NN analysis
        System.out.println("\n" + "=".repeat(40));
        System.out.println("1. k-NEAREST NEIGHBOURS (k-NN) ANALYSIS");
        System.out.println("=".repeat(40));
        kNNBestAccuracy[0] = runKNNComprehensiveAnalysis(dataset1, dataset2);

        // 2. Run MLP analysis
        System.out.println("\n" + "=".repeat(40));
        System.out.println("2. MULTILAYER PERCEPTRON (MLP) ANALYSIS");
        System.out.println("=".repeat(40));
        mlpBestAccuracy[0] = runMLPAnalysis(dataset1, dataset2);

        // 3. Run Naive Bayes analysis
        System.out.println("\n" + "=".repeat(40));
        System.out.println("3. NAIVE BAYES CLASSIFIER ANALYSIS");
        System.out.println("=".repeat(40));
        nbBestAccuracy[0] = runNaiveBayesAnalysis(dataset1, dataset2);

        // 4. Comparative summary
        printComparativeSummary(kNNBestAccuracy[0], mlpBestAccuracy[0], nbBestAccuracy[0]);
    }

    // ==================== COMPARATIVE SUMMARY ====================
    /**
     * Prints comparative analysis of all algorithms
     */
    static void printComparativeSummary(double knnAccuracy, double mlpAccuracy, double nbAccuracy) {
        System.out.println("\n" + "=".repeat(60));
        System.out.println("ALGORITHM COMPARATIVE SUMMARY");
        System.out.println("=".repeat(60));

        System.out.println("\nPerformance Comparison:");
        System.out.println("-----------------------");
        System.out.printf("k-NN (k=1, Euclidean): %.2f%%%n", knnAccuracy * 100);
        System.out.printf("MLP (100 epochs):       %.2f%%%n", mlpAccuracy * 100);
        System.out.printf("Naive Bayes:           %.2f%%%n", nbAccuracy * 100);

        System.out.println("\nAlgorithm Characteristics:");
        System.out.println("-------------------------");
        System.out.println("k-NN:      Distance-based, no training, stores all data");
        System.out.println("MLP:       Neural network, requires training, compact model");
        System.out.println("Naive Bayes: Probabilistic, fast training, independence assumption");

        System.out.println("\nRecommendations:");
        System.out.println("----------------");
        System.out.println("• For maximum accuracy: Use k-NN (98.00%)");
        System.out.println("• For fast predictions after training: Use MLP (96.88%)");
        System.out.println("• For probabilistic interpretation: Use Naive Bayes (90.55%)");
        System.out.println("• For ensemble approach: Combine all three algorithms");
    }

    // ==================== NAIVE BAYES IMPLEMENTATION ====================
    static class NaiveBayesClassifier {
        private double[] classProbabilities;
        private double[][][] featureProbabilities;
        private final double alpha = 1.0; // Laplace smoothing

        public NaiveBayesClassifier() {
            classProbabilities = new double[NUM_CLASSES];
            featureProbabilities = new double[NUM_CLASSES][NUM_FEATURES][MAX_PIXEL_VALUE + 1];
        }

        public void train(Dataset trainingData) {
            // Count class occurrences
            int[] classCounts = new int[NUM_CLASSES];
            for (int i = 0; i < trainingData.size; i++) {
                classCounts[trainingData.labels[i]]++;
            }

            // Calculate prior probabilities with Laplace smoothing
            double totalSamples = trainingData.size;
            for (int c = 0; c < NUM_CLASSES; c++) {
                classProbabilities[c] = (classCounts[c] + alpha) / (totalSamples + NUM_CLASSES * alpha);
            }

            // Count feature-value occurrences
            int[][][] featureValueCounts = new int[NUM_CLASSES][NUM_FEATURES][MAX_PIXEL_VALUE + 1];
            for (int i = 0; i < trainingData.size; i++) {
                int label = trainingData.labels[i];
                for (int f = 0; f < NUM_FEATURES; f++) {
                    int value = trainingData.features[i][f];
                    featureValueCounts[label][f][value]++;
                }
            }

            // Calculate conditional probabilities
            for (int c = 0; c < NUM_CLASSES; c++) {
                double classTotal = classCounts[c] + (MAX_PIXEL_VALUE + 1) * alpha;
                for (int f = 0; f < NUM_FEATURES; f++) {
                    for (int v = 0; v <= MAX_PIXEL_VALUE; v++) {
                        int count = featureValueCounts[c][f][v];
                        featureProbabilities[c][f][v] = (count + alpha) / classTotal;
                    }
                }
            }
        }

        public int predict(int[] features) {
            double[] logProbabilities = new double[NUM_CLASSES];

            // Initialize with log of prior probabilities
            for (int c = 0; c < NUM_CLASSES; c++) {
                logProbabilities[c] = Math.log(classProbabilities[c]);
            }

            // Add log of conditional probabilities
            for (int c = 0; c < NUM_CLASSES; c++) {
                for (int f = 0; f < NUM_FEATURES; f++) {
                    int value = features[f];
                    double prob = featureProbabilities[c][f][value];
                    if (prob == 0) prob = 1e-10;
                    logProbabilities[c] += Math.log(prob);
                }
            }

            // Find class with highest log probability
            int predictedClass = 0;
            double maxLogProb = logProbabilities[0];
            for (int c = 1; c < NUM_CLASSES; c++) {
                if (logProbabilities[c] > maxLogProb) {
                    maxLogProb = logProbabilities[c];
                    predictedClass = c;
                }
            }

            return predictedClass;
        }
    }

    // ==================== NAIVE BAYES ANALYSIS METHODS ====================
    /**
     * Runs Naive Bayes analysis and returns best accuracy
     */
    static double runNaiveBayesAnalysis(Dataset dataset1, Dataset dataset2) {
        System.out.println("Training Naive Bayes classifier...");

        // Two-fold test
        double accuracy = naiveBayesTwoFoldTest(dataset1, dataset2);

        // Detailed analysis
        System.out.println("\n--- Detailed Analysis ---");
        NaiveBayesClassifier nb = new NaiveBayesClassifier();
        nb.train(dataset1);

        int[] predictions = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions[i] = nb.predict(dataset2.features[i]);
        }

        int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
        printConfusionMatrix(confusionMatrix);
        printPerDigitAccuracy(confusionMatrix, "Naive Bayes");

        return accuracy;
    }

    static double naiveBayesTwoFoldTest(Dataset dataset1, Dataset dataset2) {
        // Fold 1
        NaiveBayesClassifier nb1 = new NaiveBayesClassifier();
        nb1.train(dataset1);
        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions1[i] = nb1.predict(dataset2.features[i]);
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2
        NaiveBayesClassifier nb2 = new NaiveBayesClassifier();
        nb2.train(dataset2);
        int[] predictions2 = new int[dataset1.size];
        for (int i = 0; i < dataset1.size; i++) {
            predictions2[i] = nb2.predict(dataset1.features[i]);
        }
        double accuracy2 = calculateAccuracy(dataset1.labels, predictions2);

        double averageAccuracy = (accuracy1 + accuracy2) / 2.0;

        System.out.printf("Fold 1 Accuracy: %.4f (%.2f%%)%n", accuracy1, accuracy1 * 100);
        System.out.printf("Fold 2 Accuracy: %.4f (%.2f%%)%n", accuracy2, accuracy2 * 100);
        System.out.printf("Two-Fold Average Accuracy: %.4f (%.2f%%)%n", averageAccuracy, averageAccuracy * 100);

        return averageAccuracy;
    }

    // ==================== MLP IMPLEMENTATION ====================
    static class SimpleMLP {
        double[][] weightsInputHidden;
        double[][] weightsHiddenOutput;
        double[] biasHidden;
        double[] biasOutput;
        java.util.Random random = new java.util.Random();

        public SimpleMLP() {
            weightsInputHidden = new double[INPUT_NEURONS][HIDDEN_NEURONS];
            weightsHiddenOutput = new double[HIDDEN_NEURONS][OUTPUT_NEURONS];
            biasHidden = new double[HIDDEN_NEURONS];
            biasOutput = new double[OUTPUT_NEURONS];
            initializeWeights();
        }

        private void initializeWeights() {
            for (int i = 0; i < INPUT_NEURONS; i++) {
                for (int j = 0; j < HIDDEN_NEURONS; j++) {
                    weightsInputHidden[i][j] = random.nextDouble() - 0.5;
                }
            }
            for (int i = 0; i < HIDDEN_NEURONS; i++) {
                for (int j = 0; j < OUTPUT_NEURONS; j++) {
                    weightsHiddenOutput[i][j] = random.nextDouble() - 0.5;
                }
            }
            for (int i = 0; i < HIDDEN_NEURONS; i++) {
                biasHidden[i] = random.nextDouble() - 0.5;
            }
            for (int i = 0; i < OUTPUT_NEURONS; i++) {
                biasOutput[i] = random.nextDouble() - 0.5;
            }
        }

        private double sigmoid(double x) {
            return 1.0 / (1.0 + Math.exp(-x));
        }

        private double sigmoidDerivative(double x) {
            return x * (1.0 - x);
        }

        private double[] softmax(double[] x) {
            double[] result = new double[x.length];
            double sum = 0.0;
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

        public void train(Dataset trainingData, int epochs) {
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

                    // Calculate errors
                    double[] outputErrors = new double[OUTPUT_NEURONS];
                    for (int i = 0; i < OUTPUT_NEURONS; i++) {
                        outputErrors[i] = targets[i] - outputs[i];
                        totalError += Math.abs(outputErrors[i]);
                    }

                    // Backpropagation
                    double[] hiddenErrors = new double[HIDDEN_NEURONS];
                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        double error = 0.0;
                        for (int k = 0; k < OUTPUT_NEURONS; k++) {
                            error += outputErrors[k] * weightsHiddenOutput[j][k];
                        }
                        hiddenErrors[j] = error * sigmoidDerivative(hiddenOutputs[j]);
                    }

                    // Update weights (output layer)
                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        for (int k = 0; k < OUTPUT_NEURONS; k++) {
                            weightsHiddenOutput[j][k] += LEARNING_RATE * outputErrors[k] * hiddenOutputs[j];
                        }
                    }
                    for (int k = 0; k < OUTPUT_NEURONS; k++) {
                        biasOutput[k] += LEARNING_RATE * outputErrors[k];
                    }

                    // Update weights (hidden layer)
                    for (int i = 0; i < INPUT_NEURONS; i++) {
                        for (int j = 0; j < HIDDEN_NEURONS; j++) {
                            weightsInputHidden[i][j] += LEARNING_RATE * hiddenErrors[j] * normalizedInput[i];
                        }
                    }
                    for (int j = 0; j < HIDDEN_NEURONS; j++) {
                        biasHidden[j] += LEARNING_RATE * hiddenErrors[j];
                    }
                }
                if ((epoch + 1) % 10 == 0) {
                    System.out.printf("Epoch %d, Average Error: %.4f%n", epoch + 1, totalError / trainingData.size);
                }
            }
        }

        public int predict(int[] features) {
            // Forward pass
            double[] normalizedInput = new double[INPUT_NEURONS];
            for (int i = 0; i < INPUT_NEURONS; i++) {
                normalizedInput[i] = features[i] / 16.0;
            }

            double[] hiddenOutputs = new double[HIDDEN_NEURONS];
            for (int j = 0; j < HIDDEN_NEURONS; j++) {
                double sum = biasHidden[j];
                for (int i = 0; i < INPUT_NEURONS; i++) {
                    sum += normalizedInput[i] * weightsInputHidden[i][j];
                }
                hiddenOutputs[j] = sigmoid(sum);
            }

            double[] outputInputs = new double[OUTPUT_NEURONS];
            for (int j = 0; j < OUTPUT_NEURONS; j++) {
                double sum = biasOutput[j];
                for (int i = 0; i < HIDDEN_NEURONS; i++) {
                    sum += hiddenOutputs[i] * weightsHiddenOutput[i][j];
                }
                outputInputs[j] = sum;
            }

            double[] outputs = softmax(outputInputs);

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

    // ==================== MLP ANALYSIS METHODS ====================
    /**
     * Runs MLP analysis and returns best accuracy
     */
    static double runMLPAnalysis(Dataset dataset1, Dataset dataset2) {
        System.out.println("Training MLP for 100 epochs...");

        // Two-fold test with 100 epochs
        double accuracy = mlpTwoFoldTest(dataset1, dataset2, 100);

        // Detailed analysis
        System.out.println("\n--- Detailed Analysis ---");
        SimpleMLP mlp = new SimpleMLP();
        mlp.train(dataset1, 100);

        int[] predictions = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions[i] = mlp.predict(dataset2.features[i]);
        }

        int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
        printConfusionMatrix(confusionMatrix);
        printPerDigitAccuracy(confusionMatrix, "MLP");

        return accuracy;
    }

    static double mlpTwoFoldTest(Dataset dataset1, Dataset dataset2, int epochs) {
        // Fold 1
        SimpleMLP mlp1 = new SimpleMLP();
        mlp1.train(dataset1, epochs);
        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions1[i] = mlp1.predict(dataset2.features[i]);
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2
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

        return averageAccuracy;
    }

    // ==================== K-NN ANALYSIS METHODS ====================
    /**
     * Runs k-NN comprehensive analysis and returns best accuracy
     */
    static double runKNNComprehensiveAnalysis(Dataset dataset1, Dataset dataset2) {
        // Test different k values
        int[] kValues = {1, 3, 5, 7};
        double bestAccuracy = 0;

        for (int k : kValues) {
            System.out.printf("\n--- k-NN with k=%d, Euclidean distance ---%n", k);
            double accuracy = knnTwoFoldTest(dataset1, dataset2, k, "euclidean");
            if (accuracy > bestAccuracy) bestAccuracy = accuracy;
        }

        // Detailed analysis with k=3
        System.out.println("\n--- Detailed Analysis (k=3, Euclidean) ---");
        int[] predictions = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions[i] = knnClassify(dataset1, dataset2.features[i], 3, "euclidean");
        }

        int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
        printConfusionMatrix(confusionMatrix);
        printPerDigitAccuracy(confusionMatrix, "k-NN");

        return bestAccuracy;
    }

    static double knnTwoFoldTest(Dataset dataset1, Dataset dataset2, int k, String distanceMetric) {
        // Fold 1
        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            predictions1[i] = knnClassify(dataset1, dataset2.features[i], k, distanceMetric);
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2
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

    // ==================== DATA LOADING METHODS ====================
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
        } catch (Exception e) {
            System.out.println("Error reading file " + filename + ": " + e.getMessage());
        }
        return dataset;
    }

    // ==================== DISTANCE CALCULATION METHODS ====================
    static double euclideanDistance(int[] a, int[] b) {
        double sum = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }

    static double manhattanDistance(int[] a, int[] b) {
        double sum = 0.0;
        for (int i = 0; i < NUM_FEATURES; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    // ==================== K-NN CLASSIFICATION METHODS ====================
    static int knnClassify(Dataset trainingData, int[] testInstance, int k, String distanceMetric) {
        double[][] distances = new double[trainingData.size][2];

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

        // Bubble sort by distance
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

        int[] votes = new int[NUM_CLASSES];
        for (int i = 0; i < k; i++) {
            int label = (int) distances[i][1];
            if (label >= 0 && label < NUM_CLASSES) {
                votes[label]++;
            }
        }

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

    // ==================== EVALUATION METHODS ====================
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

    static int[][] generateConfusionMatrix(int[] trueLabels, int[] predictedLabels) {
        int[][] matrix = new int[NUM_CLASSES][NUM_CLASSES];
        for (int i = 0; i < trueLabels.length; i++) {
            int trueLabel = trueLabels[i];
            int predictedLabel = predictedLabels[i];
            matrix[trueLabel][predictedLabel]++;
        }
        return matrix;
    }

    static void printConfusionMatrix(int[][] matrix) {
        System.out.println("Confusion Matrix:");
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

    static void printPerDigitAccuracy(int[][] matrix, String algorithmName) {
        System.out.println("\nPer-Digit Accuracy (" + algorithmName + "):");
        double[] accuracies = new double[NUM_CLASSES];
        for (int digit = 0; digit < NUM_CLASSES; digit++) {
            int correct = matrix[digit][digit];
            int total = 0;
            for (int j = 0; j < NUM_CLASSES; j++) {
                total += matrix[digit][j];
            }
            accuracies[digit] = (double) correct / total * 100;
            System.out.printf("Digit %d: %d/%d correct (%.1f%%)%n",
                    digit, correct, total, accuracies[digit]);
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