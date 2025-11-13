#pragma once
#include "TrainingData.h"
#include <vector>
#include <string>

class DataGenerator {
public:
    static std::vector<TrainingData> GenerateDataset(int perClass, double noiseProbMin, double noiseProbMax, int maxShift);
    static void PrintGrid(const std::vector<double>& inputs);
    static std::vector<double> MaskToArray(const std::vector<std::string>& mask);
private:
    static std::vector<double> ApplyTransform(const std::vector<double>& baseForm, double noiseProbMin, double noiseProbMax, int maxShift);
};
