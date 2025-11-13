#include "Neuron.h"
#include <cmath>
#include <random>

std::mt19937 Neuron::gen(std::random_device{}());
std::uniform_real_distribution<double> Neuron::dist(0.0, 1.0);

Neuron::Neuron(int numInputs, int numOutputsForLayer) {
    Weights.resize(numInputs);
    double limit = std::sqrt(6.0 / (numInputs + numOutputsForLayer));
    std::uniform_real_distribution<double> d(-limit, limit);
    for (auto& w : Weights) w = d(gen);
    Bias = 0.0;
}

double Neuron::Sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double Neuron::SigmoidDerivative(double output) {
    return output * (1.0 - output);
}

double Neuron::CalculateOutput(const std::vector<double>& input) {
    double sum = Bias;
    for (size_t i = 0; i < Weights.size(); ++i)
        sum += Weights[i] * input[i];
    Output = Sigmoid(sum);
    return Output;
}
