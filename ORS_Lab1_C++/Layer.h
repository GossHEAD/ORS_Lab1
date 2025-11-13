#pragma once
#include "Neuron.h"
#include <vector>

class Layer {
public:
    std::vector<Neuron> Neurons;
    std::vector<double> Outputs;

    Layer(int numNeurons, int numInputsPerNeuron, int numOutputsForLayer);
    std::vector<double> FeedForward(const std::vector<double>& inputs);
};
