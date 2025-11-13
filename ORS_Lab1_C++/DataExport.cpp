#include "DataExport.h"
#include <fstream>
#include <iomanip>

int DataExport::ArgMax(const std::vector<double>& arr) {
    int idx = 0;
    double best = arr[0];
    for (size_t i = 1; i < arr.size(); ++i)
        if (arr[i] > best) { best = arr[i]; idx = i; }
    return idx;
}

void DataExport::SaveAsCsv(const std::vector<TrainingData>& dataset, const std::string& filePath) {
    std::ofstream file(filePath);
    for (int i = 0; i < 49; ++i) file << "p" << i << ",";
    file << "label\n";
    for (const auto& sample : dataset) {
        for (double v : sample.Inputs)
            file << ((v > 0.5) ? "1" : "0") << ";";
        file << ArgMax(sample.ExpectedOutputs) << "\n";
    }
}

void DataExport::SaveTrainingLog(const std::string& filePath, const std::vector<std::tuple<int, double, double>>& log) {
    std::ofstream file(filePath);
    file << "epoch;error;elapsedSec\n";
    for (const auto& [epoch, error, elapsed] : log)
        file << epoch << ";" << std::fixed << std::setprecision(6) << error << ";" << elapsed << "\n";
}
