#pragma once
#include <vector>
#include <random>

class Neuron {
public:
    std::vector<double> Weights;
    double Bias;
    double Output;
    double Delta;

    Neuron(int numInputs, int numOutputsForLayer);

    double CalculateOutput(const std::vector<double>& input);
    double SigmoidDerivative(double output);

private:
    static std::mt19937 gen;
    static std::uniform_real_distribution<double> dist;
    double Sigmoid(double x);
};
