#include "NeuralNetwork.h"
#include <cmath>

NeuralNetwork::NeuralNetwork(const std::vector<int>& layerSizes, double lr)
    : learningRate(lr) {
    for (size_t i = 0; i < layerSizes.size() - 1; ++i) {
        int numInputs = layerSizes[i];
        int numNeurons = layerSizes[i + 1];
        int numOutputsForLayer = (i < layerSizes.size() - 2) ? layerSizes[i + 2] : 1;
        layers.emplace_back(numNeurons, numInputs, numOutputsForLayer);
    }
}

std::vector<double> NeuralNetwork::Predict(const std::vector<double>& inputs) {
    lastInput = inputs;
    std::vector<double> outputs = inputs;
    for (auto& layer : layers)
        outputs = layer.FeedForward(outputs);
    return outputs;
}

void NeuralNetwork::BackPropagate(const std::vector<double>& expected) {
    auto& outputLayer = layers.back();
    for (size_t i = 0; i < outputLayer.Neurons.size(); ++i) {
        auto& neuron = outputLayer.Neurons[i];
        double output = neuron.Output;
        double error = expected[i] - output;
        neuron.Delta = error * neuron.SigmoidDerivative(output);
    }

    for (int l = layers.size() - 2; l >= 0; --l) {
        auto& layer = layers[l];
        auto& next = layers[l + 1];
        for (size_t i = 0; i < layer.Neurons.size(); ++i) {
            double sum = 0.0;
            for (auto& n : next.Neurons)
                sum += n.Weights[i] * n.Delta;
            layer.Neurons[i].Delta = layer.Neurons[i].SigmoidDerivative(layer.Neurons[i].Output) * sum;
        }
    }

    for (size_t l = 0; l < layers.size(); ++l) {
        const auto& inputs = (l == 0) ? lastInput : layers[l - 1].Outputs;
        for (auto& n : layers[l].Neurons) {
            for (size_t w = 0; w < n.Weights.size(); ++w)
                n.Weights[w] += learningRate * n.Delta * inputs[w];
            n.Bias += learningRate * n.Delta;
        }
    }
}

double NeuralNetwork::ComputeTotalError(const std::vector<TrainingData>& dataset) {
    double total = 0.0;
    for (const auto& sample : dataset) {
        auto outputs = Predict(sample.Inputs);
        for (size_t i = 0; i < outputs.size(); ++i)
            total += 0.5 * std::sqrt(std::pow(sample.ExpectedOutputs[i] - outputs[i], 2));
    }
    return total / dataset.size();
}
