#include "TrainingData.h"
#include <stdexcept>

TrainingData::TrainingData(const std::vector<double>& inputs, const std::vector<double>& expectedOutputs)
    : Inputs(inputs), ExpectedOutputs(expectedOutputs) {
    if (inputs.empty()) throw std::invalid_argument("inputs cannot be empty");
    if (expectedOutputs.empty()) throw std::invalid_argument("expectedOutputs cannot be empty");
}
