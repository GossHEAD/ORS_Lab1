#pragma once
#include <vector>

class TrainingData {
public:
    std::vector<double> Inputs;
    std::vector<double> ExpectedOutputs;

    TrainingData(const std::vector<double>& inputs, const std::vector<double>& expectedOutputs);
};
