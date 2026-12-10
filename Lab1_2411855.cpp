#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <omp.h>
#include <cstring>

#define N 4000
#define N_INPUT N
#define N_OUTPUT N
#define N_KERNEL 3
#define PADDING_VALUE 30.0
#define STRIDE 1

const double kernel[N_KERNEL][N_KERNEL] = {
    {0.05, 0.1, 0.05},
    {0.1,  0.4, 0.1 },
    {0.05, 0.1, 0.05}
};

int readMatrixFile(double** matrix) {
    FILE* file = fopen("heat_matrix.csv", "r");
    if (file == nullptr) {
        std::cerr << "Cannot open heat_matrix.csv\n";
        return 0;
    }

    char* line = nullptr;
    size_t len = 0;
    int row = 0;
    int ok = 1;
    ssize_t read;

    while (ok && (read = getline(&line, &len, file)) != -1) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') {
            continue;
        }

        if (row >= N_INPUT) {
            std::cerr << "CSV contains more than " << N_INPUT << " rows\n";
            ok = 0;
            break;
        }

        char* token = strtok(line, ",");
        for (int col = 0; col < N_INPUT; ++col) {
            if (token == nullptr) {
                std::cerr << "Too few values on CSV row " << row + 1 << '\n';
                ok = 0;
                break;
            }

            matrix[row][col] = atof(token);
            token = strtok(nullptr, ",");
        }

        if (ok && token != nullptr) {
            std::cerr << "Too many values on CSV row " << row + 1 << '\n';
            ok = 0;
        }

        if (ok) {
            ++row;
        }
    }

    if (ok && row != N_INPUT) {
        std::cerr << "Expected " << N_INPUT << " rows, got " << row << '\n';
        ok = 0;
    }

    free(line);  // getline allocates this buffer
    fclose(file);
    return ok;
}

double compute_cell(double** A, int row, int col) {
    double sum = 0.0;
    for (int i = 0; i < N_KERNEL; i++) {
        for (int j = 0; j < N_KERNEL; j++){
            double matrixValue = 0.0;
            if((row + i - 1 < 0) || (row + i - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
            if((col + j - 1 < 0) || (col + j - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
            if(matrixValue == 0.0) matrixValue = A[row+i-1][col+j-1];
            sum += kernel[i][j] * matrixValue;
        }
    }
    return sum;
}

double sequential(double** matrix, double** result) {
    double base = omp_get_wtime();
    for (int i = 0; i < N_OUTPUT; i+=STRIDE)
        for (int j = 0; j < N_OUTPUT; j+=STRIDE)
            result[i][j] = compute_cell(matrix, i, j);
    return omp_get_wtime() - base;
}

double parallel_1(double** matrix, double** result) {
    double base = omp_get_wtime();
    #pragma omp parallel for schedule(static) collapse(2)
    for (int i = 0; i < N_OUTPUT; i+=STRIDE)
        for (int j = 0; j < N_OUTPUT; j+=STRIDE)
            result[i][j] = compute_cell(matrix, i, j);
    return omp_get_wtime() - base;
}

double parallel_2(double** matrix, double** result) {
    double base = omp_get_wtime();
    #pragma omp parallel for schedule(static) collapse(3)
    for (int i = 0; i < N_OUTPUT; i+=STRIDE)
        for (int j = 0; j < N_OUTPUT; j+=STRIDE)
            for (int k = 0; k < N_KERNEL; k++)
                for (int l = 0; l < N_KERNEL; l++){
                    double matrixValue = 0.0;
                    if((i + k - 1 < 0) || (i + k - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
                    if((j + l - 1 < 0) || (j + l - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
                    if(matrixValue == 0.0) matrixValue = matrix[i+k-1][j+l-1];
                    result[i][j] += kernel[k][l] * matrixValue;
                }
    return omp_get_wtime() - base;
}

double parallel_3(double** matrix, double** result) {
    double base = omp_get_wtime();
    #pragma omp parallel for schedule(static) collapse(4)
    for (int i = 0; i < N_OUTPUT; i+=STRIDE)
        for (int j = 0; j < N_OUTPUT; j+=STRIDE)
            for (int k = 0; k < N_KERNEL; k++)
                for (int l = 0; l < N_KERNEL; l++){
                    double matrixValue = 0.0;
                    if((i + k - 1 < 0) || (i + k - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
                    if((j + l - 1 < 0) || (j + l - 1 >= N_INPUT)) matrixValue = PADDING_VALUE;
                    if(matrixValue == 0.0) matrixValue = matrix[i+k-1][j+l-1];
                    result[i][j] += kernel[k][l] * matrixValue;
                }
    return omp_get_wtime() - base;
}

int main(void) {
    double **matrix = new double*[N];
    double **result = new double*[N];
    for (int i = 0; i < N; i++) {
        matrix[i] = new double[N];
        result[i] = new double[N];
        for (int j = 0; j < N; j++){
            result[i][j] = 0.0; 
        }
    }
    if(readMatrixFile(matrix) == 0) return 0;
    else std::cout << "Collected data from heat_matrix.csv\n";

    std::cout << "sequential time: " << sequential(matrix, result) << "\n";

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++){
            result[i][j] = 0.0; 
        }
    }
    std::cout << "parallel time for scheduler static collapse 2: " << parallel_1(matrix, result) << "\n";

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++){
            result[i][j] = 0.0; 
        }
    }
    std::cout << "parallel time for scheduler static collapse 3: " << parallel_2(matrix, result) << "\n";

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++){
            result[i][j] = 0.0; 
        }
    }
    std::cout << "parallel time for scheduler static collapse 4: " << parallel_3(matrix, result) << "\n";

    for (int i = 0; i < N; ++i) {
        delete[] matrix[i];
        delete[] result[i];
    }
    return 0;
}