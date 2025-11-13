#pragma once
#include "Layer.h"
#include "TrainingData.h"
#include <vector>

class NeuralNetwork {
private:
    std::vector<Layer> layers;
    double learningRate;
    std::vector<double> lastInput;

public:
    NeuralNetwork(const std::vector<int>& layerSizes, double learningRate = 0.1);
    std::vector<double> Predict(const std::vector<double>& inputs);
    void BackPropagate(const std::vector<double>& expected);
    double ComputeTotalError(const std::vector<TrainingData>& dataset);
};
