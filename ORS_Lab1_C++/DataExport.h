#pragma once
#include "TrainingData.h"
#include <vector>
#include <string>
#include <tuple>

class DataExport {
public:
    static void SaveAsCsv(const std::vector<TrainingData>& dataset, const std::string& filePath);
    static void SaveTrainingLog(const std::string& filePath, const std::vector<std::tuple<int, double, double>>& log);

private:
    static int ArgMax(const std::vector<double>& arr);
};
