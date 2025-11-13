#include "NeuralNetwork.h"
#include "DataGenerator.h"
#include "DataExport.h"
#include <iostream>
#include <chrono>
#include <algorithm>

static int ArgMax(const std::vector<double>& arr) {
    int idx = 0;
    double best = arr[0];
    for (size_t i = 1; i < arr.size(); ++i)
        if (arr[i] > best) { best = arr[i]; idx = i; }
    return idx;
}

int main() {
    std::vector<int> layers = { 49, 25, 10, 3 };
    double learningRate = 0.2;
    std::vector<std::tuple<int, double, double>> trainingLog;

    NeuralNetwork network(layers, learningRate);

    int perClassTrain = 200;
    int perClassTest = 50;

    auto trainData = DataGenerator::GenerateDataset(perClassTrain, 0.0, 0.2, 1);
    auto testData = DataGenerator::GenerateDataset(perClassTest, 0.0, 0.2, 1);

    std::cout << "Train: " << trainData.size() << ", Test: " << testData.size() << "\n";

    int maxEpochs = 200;
    double targetError = 0.01;
    auto start = std::chrono::steady_clock::now();
    int finishedEpochs = 0;

    for (int epoch = 1; epoch <= maxEpochs; ++epoch) {
        std::shuffle(trainData.begin(), trainData.end(), std::mt19937(std::random_device{}()));

        for (auto& sample : trainData) {
            network.Predict(sample.Inputs);
            network.BackPropagate(sample.ExpectedOutputs);
        }

        double totalError = network.ComputeTotalError(trainData);
        finishedEpochs = epoch;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        trainingLog.emplace_back(epoch, totalError, elapsed);

        if (epoch % 10 == 0 || totalError < targetError)
            std::cout << "Epoch " << epoch << ", Error = " << totalError << "\n";

        if (totalError < targetError) {
            std::cout << "Target error reached. Training stopped.\n";
            break;
        }
    }

    auto end = std::chrono::steady_clock::now();
    double trainTime = std::chrono::duration<double>(end - start).count();

    DataExport::SaveTrainingLog("training_log.csv", trainingLog);
    DataExport::SaveAsCsv(trainData, "train_data.csv");
    DataExport::SaveAsCsv(testData, "test_data.csv");

    std::cout << "\n=== Training complete ===\n";
    std::cout << "Epochs: " << finishedEpochs << "\n";
    std::cout << "Training time: " << trainTime << " s\n";

    int correct = 0;
    for (auto& s : testData) {
        auto o = network.Predict(s.Inputs);
        if (ArgMax(o) == ArgMax(s.ExpectedOutputs)) correct++;
    }
    double acc = double(correct) / testData.size() * 100.0;
    std::cout << "Accuracy: " << acc << "%\n";

    auto testSample = testData.front();
    auto t0 = std::chrono::steady_clock::now();
    network.Predict(testSample.Inputs);
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "Predict time: "
        << std::chrono::duration<double, std::milli>(t1 - t0).count()
        << " ms\n";

    std::cout << "\n=== Classification examples ===\n";
    for (int i = 0; i < 5; ++i) {
        auto& s = testData[i];
        auto o = network.Predict(s.Inputs);
        int predicted = ArgMax(o);
        int expected = ArgMax(s.ExpectedOutputs);
        std::cout << "Sample " << i << ": expected=" << expected
            << ", predicted=" << predicted << ", outputs=[";
        for (size_t j = 0; j < o.size(); ++j) {
            std::cout << std::fixed << std::setprecision(2) << o[j];
            if (j + 1 < o.size()) std::cout << ",";
        }
        std::cout << "]\n";
        DataGenerator::PrintGrid(s.Inputs);
        std::cout << "\n";
    }

    auto hardData = DataGenerator::GenerateDataset(perClassTest, 0.0, 0.4, 3);
    int correctHard = 0;
    for (auto& s : hardData) {
        auto o = network.Predict(s.Inputs);
        if (ArgMax(o) == ArgMax(s.ExpectedOutputs)) correctHard++;
    }
    double hardAcc = double(correctHard) / hardData.size() * 100.0;
    std::cout << "\n=== Hard test ===\nAccuracy: " << hardAcc << "%\n";

    std::cout << "\nPress Enter to exit...\n";
    std::cin.get();
    return 0;
}
