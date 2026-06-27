// NaiveBayesTest.java - Separate test file for Naive Bayes algorithm
public class NaiveBayesTest {

    // Constants
    private static final int NUM_FEATURES = 64;
    private static final int NUM_CLASSES = 10;
    private static final int MAX_SAMPLES = 2000;
    private static final int MAX_PIXEL_VALUE = 16; // Pixel values range from 0-16

    // Data structure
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

    // Naive Bayes Classifier
    static class NaiveBayesClassifier {
        // Probability tables
        private double[] classProbabilities;  // P(class) - prior probabilities
        private double[][][] featureProbabilities;  // P(feature_value | class) [class][feature][value]

        // Laplace smoothing parameter (add-1 smoothing)
        private final double alpha = 1.0;

        public NaiveBayesClassifier() {
            classProbabilities = new double[NUM_CLASSES];
            // featureProbabilities[class][feature][value] = P(value|class)
            featureProbabilities = new double[NUM_CLASSES][NUM_FEATURES][MAX_PIXEL_VALUE + 1];
        }

        /**
         * Train the Naive Bayes classifier
         */
        public void train(Dataset trainingData) {
            System.out.println("Training Naive Bayes classifier...");

            // Count occurrences of each class
            int[] classCounts = new int[NUM_CLASSES];
            for (int i = 0; i < trainingData.size; i++) {
                classCounts[trainingData.labels[i]]++;
            }

            // Calculate prior probabilities P(class) with Laplace smoothing
            double totalSamples = trainingData.size;
            for (int c = 0; c < NUM_CLASSES; c++) {
                classProbabilities[c] = (classCounts[c] + alpha) / (totalSamples + NUM_CLASSES * alpha);
            }

            // Count feature-value occurrences for each class
            int[][][] featureValueCounts = new int[NUM_CLASSES][NUM_FEATURES][MAX_PIXEL_VALUE + 1];

            for (int i = 0; i < trainingData.size; i++) {
                int label = trainingData.labels[i];
                for (int f = 0; f < NUM_FEATURES; f++) {
                    int value = trainingData.features[i][f];
                    featureValueCounts[label][f][value]++;
                }
            }

            // Calculate conditional probabilities P(feature_value | class)
            // Using Laplace smoothing: (count + alpha) / (classCount + (MAX_PIXEL_VALUE+1) * alpha)
            for (int c = 0; c < NUM_CLASSES; c++) {
                double classTotal = classCounts[c] + (MAX_PIXEL_VALUE + 1) * alpha;
                for (int f = 0; f < NUM_FEATURES; f++) {
                    for (int v = 0; v <= MAX_PIXEL_VALUE; v++) {
                        int count = featureValueCounts[c][f][v];
                        featureProbabilities[c][f][v] = (count + alpha) / classTotal;
                    }
                }
            }

            System.out.println("Training completed.");
        }

        /**
         * Predict class for a single instance using log probabilities to avoid underflow
         */
        public int predict(int[] features) {
            double[] logProbabilities = new double[NUM_CLASSES];

            // Initialize with log of prior probabilities
            for (int c = 0; c < NUM_CLASSES; c++) {
                logProbabilities[c] = Math.log(classProbabilities[c]);
            }

            // Add log of conditional probabilities for each feature
            for (int c = 0; c < NUM_CLASSES; c++) {
                for (int f = 0; f < NUM_FEATURES; f++) {
                    int value = features[f];
                    double prob = featureProbabilities[c][f][value];
                    // Use small epsilon to avoid log(0)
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

        /**
         * Alternative: Use feature binning to reduce sparsity
         */
        public int predictWithBinning(int[] features, int bins) {
            double[] logProbabilities = new double[NUM_CLASSES];

            // Initialize with log of prior probabilities
            for (int c = 0; c < NUM_CLASSES; c++) {
                logProbabilities[c] = Math.log(classProbabilities[c]);
            }

            // Bin the feature values (0-16 -> 0 to bins-1)
            for (int c = 0; c < NUM_CLASSES; c++) {
                for (int f = 0; f < NUM_FEATURES; f++) {
                    int value = features[f];
                    int bin = (value * bins) / (MAX_PIXEL_VALUE + 1);
                    bin = Math.min(bin, bins - 1); // Ensure within bounds

                    // For binning, we need to map back to original probability
                    // Simplified: use average probability of values in this bin range
                    int binStart = (bin * (MAX_PIXEL_VALUE + 1)) / bins;
                    int binEnd = ((bin + 1) * (MAX_PIXEL_VALUE + 1)) / bins - 1;

                    double avgProb = 0;
                    for (int v = binStart; v <= binEnd; v++) {
                        avgProb += featureProbabilities[c][f][v];
                    }
                    avgProb /= (binEnd - binStart + 1);

                    if (avgProb == 0) avgProb = 1e-10;
                    logProbabilities[c] += Math.log(avgProb);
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

    // ==================== DATA LOADING ====================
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
     * Performs two-fold test for Naive Bayes
     */
    static void naiveBayesTwoFoldTest(Dataset dataset1, Dataset dataset2, boolean useBinning) {
        System.out.println("\n" + "=".repeat(50));
        System.out.println("NAIVE BAYES TWO-FOLD TEST" +
                          (useBinning ? " (WITH BINNING)" : ""));
        System.out.println("=".repeat(50));

        // Fold 1: Train on dataset1, Test on dataset2
        NaiveBayesClassifier nb1 = new NaiveBayesClassifier();
        nb1.train(dataset1);

        int[] predictions1 = new int[dataset2.size];
        for (int i = 0; i < dataset2.size; i++) {
            if (useBinning) {
                predictions1[i] = nb1.predictWithBinning(dataset2.features[i], 4); // 4 bins
            } else {
                predictions1[i] = nb1.predict(dataset2.features[i]);
            }
        }
        double accuracy1 = calculateAccuracy(dataset2.labels, predictions1);

        // Fold 2: Train on dataset2, Test on dataset1
        NaiveBayesClassifier nb2 = new NaiveBayesClassifier();
        nb2.train(dataset2);

        int[] predictions2 = new int[dataset1.size];
        for (int i = 0; i < dataset1.size; i++) {
            if (useBinning) {
                predictions2[i] = nb2.predictWithBinning(dataset1.features[i], 4);
            } else {
                predictions2[i] = nb2.predict(dataset1.features[i]);
            }
        }
        double accuracy2 = calculateAccuracy(dataset1.labels, predictions2);

        double averageAccuracy = (accuracy1 + accuracy2) / 2.0;

        System.out.printf("Fold 1 Accuracy: %.4f (%.2f%%)%n", accuracy1, accuracy1 * 100);
        System.out.printf("Fold 2 Accuracy: %.4f (%.2f%%)%n", accuracy2, accuracy2 * 100);
        System.out.printf("Two-Fold Average Accuracy: %.4f (%.2f%%)%n", averageAccuracy, averageAccuracy * 100);
    }

    /**
     * Generate confusion matrix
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
     * Print confusion matrix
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

    // ==================== MAIN METHOD ====================
    public static void main(String[] args) {
        System.out.println("Naive Bayes Classifier Test");
        System.out.println("===========================");

        String dataset1Path = "dataSet1.csv";
        String dataset2Path = "dataSet2.csv";

        try {
            // Load datasets
            Dataset dataset1 = loadDataset(dataset1Path);
            Dataset dataset2 = loadDataset(dataset2Path);

            System.out.printf("Dataset 1: %d samples%n", dataset1.size);
            System.out.printf("Dataset 2: %d samples%n", dataset2.size);

            if (dataset1.size > 0 && dataset2.size > 0) {
                // Test 1: Standard Naive Bayes
                naiveBayesTwoFoldTest(dataset1, dataset2, false);

                // Test 2: Naive Bayes with feature binning (reduces sparsity)
                naiveBayesTwoFoldTest(dataset1, dataset2, true);

                // Detailed analysis of standard version
                System.out.println("\n" + "=".repeat(50));
                System.out.println("DETAILED NAIVE BAYES ANALYSIS");
                System.out.println("=".repeat(50));

                NaiveBayesClassifier nb = new NaiveBayesClassifier();
                nb.train(dataset1);

                int[] predictions = new int[dataset2.size];
                for (int i = 0; i < dataset2.size; i++) {
                    predictions[i] = nb.predict(dataset2.features[i]);
                }

                int[][] confusionMatrix = generateConfusionMatrix(dataset2.labels, predictions);
                printConfusionMatrix(confusionMatrix);

                // Calculate per-digit accuracy
                System.out.println("\nPer-Digit Accuracy:");
                for (int digit = 0; digit < NUM_CLASSES; digit++) {
                    int correct = confusionMatrix[digit][digit];
                    int total = 0;
                    for (int j = 0; j < NUM_CLASSES; j++) {
                        total += confusionMatrix[digit][j];
                    }
                    double accuracy = (double) correct / total * 100;
                    System.out.printf("Digit %d: %d/%d correct (%.1f%%)%n",
                            digit, correct, total, accuracy);
                }

            } else {
                System.out.println("Error: One or both datasets are empty");
            }

        } catch (Exception e) {
            System.out.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }
}