#ifdef _WIN32
#include <windows.h>
#endif

int main() {
    #ifdef _WIN32
        SetConsoleOutputCP(CP_UTF8);  // вывод в UTF-8
        SetConsoleCP(CP_UTF8);        // ввод в UTF-8
    #endif

    std::vector<int> layers = { 49, 25, 10, 3 };
    double learningRate = 0.2;
    NeuralNetwork network(layers, learningRate);

    int perClassTrain = 200;
    int perClassTest = 50;

    auto trainData = DataGenerator::generateDataset(perClassTrain, 0.0, 0.2, 1);
    auto testData = DataGenerator::generateDataset(perClassTest, 0.0, 0.2, 1);

    std::cout << "Обучающих образцов: " << trainData.size()
        << ", Тестовых образцов: " << testData.size() << "\n";

    int maxEpochs = 200;
    double targetError = 0.01;

    auto startTime = std::chrono::high_resolution_clock::now();
    int finishedEpochs = 0;

    for (int epoch = 1; epoch <= maxEpochs; epoch++) {
        std::shuffle(trainData.begin(), trainData.end(), std::mt19937(std::random_device{}()));
        for (auto& sample : trainData)
            network.backPropagate(sample.expectedOutputs);

        double totalError = network.computeTotalError(trainData);
        finishedEpochs = epoch;

        if (epoch % 10 == 0 || totalError < targetError)
            std::cout << "Эпоха " << epoch << ", Ошибка обучения = " << totalError << "\n";

        if (totalError < targetError) {
            std::cout << "Целевая ошибка достигнута. Обучение остановлено.\n";
            break;
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    double trainingTimeSec = std::chrono::duration<double>(endTime - startTime).count();
    std::cout << "Время обучения: " << trainingTimeSec << " сек\n";

    int correct = 0;
    for (auto& sample : testData) {
        auto output = network.predict(sample.inputs);
        if (argMax(output) == argMax(sample.expectedOutputs)) correct++;
    }
    double accuracy = (double)correct / testData.size() * 100.0;
    std::cout << "Точность на тесте: " << accuracy << "%\n";

    std::cout << "\nПримеры классификации:\n";
    for (int i = 0; i < 5; i++) {
        auto sample = testData[i];
        auto output = network.predict(sample.inputs);
        std::cout << "Пример " << i
            << ", ожидаемый=" << argMax(sample.expectedOutputs)
            << ", предсказанный=" << argMax(output) << "\n";
        DataGenerator::printGrid(sample.inputs);
        std::cout << "\n";
    }

    return 0;
}
