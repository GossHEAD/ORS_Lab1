#include "Layer.h"

Layer::Layer(int numNeurons, int numInputsPerNeuron, int numOutputsForLayer) {
    for (int i = 0; i < numNeurons; ++i)
        Neurons.emplace_back(numInputsPerNeuron, numOutputsForLayer);
    Outputs.resize(numNeurons);
}

std::vector<double> Layer::FeedForward(const std::vector<double>& inputs) {
    for (size_t i = 0; i < Neurons.size(); ++i)
        Outputs[i] = Neurons[i].CalculateOutput(inputs);
    return Outputs;
}
