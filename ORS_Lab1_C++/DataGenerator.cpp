#include "DataGenerator.h"
#include <random>
#include <iostream>
#include <algorithm>

static std::mt19937 gen(std::random_device{}());

static const std::vector<std::string> CircleMask = {
    ".......",
    "..xxx..",
    ".x...x.",
    ".x...x.",
    ".x...x.",
    "..xxx..",
    "......."
};

static const std::vector<std::string> SquareMask = {
    ".......",
    ".xxxxx.",
    ".x...x.",
    ".x...x.",
    ".x...x.",
    ".xxxxx.",
    "......."
};

static const std::vector<std::string> TriangleMask = {
    ".......",
    "...x...",
    "..x.x..",
    ".x...x.",
    "x.....x",
    "xxxxxxx",
    "......."
};

std::vector<double> DataGenerator::MaskToArray(const std::vector<std::string>& mask) {
    std::vector<double> arr(49);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 7; ++x)
            arr[y * 7 + x] = (mask[y][x] == 'x') ? 1.0 : 0.0;
    return arr;
}

static const std::vector<double> CircleBase = DataGenerator::MaskToArray(CircleMask);
static const std::vector<double> SquareBase = DataGenerator::MaskToArray(SquareMask);
static const std::vector<double> TriangleBase = DataGenerator::MaskToArray(TriangleMask);

std::vector<double> DataGenerator::ApplyTransform(const std::vector<double>& baseForm, double noiseProbMin, double noiseProbMax, int maxShift) {
    std::uniform_real_distribution<double> prob(noiseProbMin, noiseProbMax);
    std::uniform_int_distribution<int> shift(-maxShift, maxShift);
    std::uniform_real_distribution<double> noise(0.0, 1.0);

    std::vector<double> arr = baseForm;
    int dx = shift(gen), dy = shift(gen);
    std::vector<double> shifted(49, 0.0);

    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 7; ++x) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < 7 && ny >= 0 && ny < 7)
                shifted[ny * 7 + nx] = arr[y * 7 + x];
        }

    double noiseProb = prob(gen);
    for (double& v : shifted)
        if (noise(gen) < noiseProb)
            v = v > 0.5 ? 0.0 : 1.0;

    return shifted;
}

std::vector<TrainingData> DataGenerator::GenerateDataset(int perClass, double noiseProbMin, double noiseProbMax, int maxShift) {
    std::vector<TrainingData> dataset;
    dataset.reserve(perClass * 3);
    for (int i = 0; i < perClass; ++i) {
        dataset.emplace_back(ApplyTransform(CircleBase, noiseProbMin, noiseProbMax, maxShift), std::vector<double>{1, 0, 0});
        dataset.emplace_back(ApplyTransform(SquareBase, noiseProbMin, noiseProbMax, maxShift), std::vector<double>{0, 1, 0});
        dataset.emplace_back(ApplyTransform(TriangleBase, noiseProbMin, noiseProbMax, maxShift), std::vector<double>{0, 0, 1});
    }
    return dataset;
}

void DataGenerator::PrintGrid(const std::vector<double>& inputs) {
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 7; ++x)
            std::cout << (inputs[y * 7 + x] > 0.5 ? 'X' : '.');
        std::cout << '\n';
    }
}
