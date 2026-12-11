#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <cmath>
#include <chrono>

#define X_BLAST 2000
#define Y_BLAST 2000
#define TIME_SECOND 100
#define W 5000000000
#define MATRIX_SIZE 4000

double C[9] = {
    2.611369,
    -1.690128,
    0.00805,
    0.336743,
    -0.005162,
    -0.080923,
    -0.004785,
    0.007930,
    0.000768
};

double distance(int x, int y){
    return sqrt(pow(x-X_BLAST, 2) + pow(y-Y_BLAST, 2));
}

double overpressure(int x, int y){
    double R = distance(x, y);
    double timeTravel = R * 10.0 / 343.0; /* 1 block = 10m x 10m*/
    if(timeTravel > TIME_SECOND) return 0.0; /* Remove far distance */

    double Z = R * 10.0 * pow(W, -1/3);
    double U = -0.21436 + 1.35034 * log10(Z);

    double sumU = 0.0;
    for (int i = 0; i <= 8; i++)
    {
        sumU += C[i]*pow(U, i);
    }
    
    return pow(10, sumU);
}

int main(){
    double** matrix = new double*[MATRIX_SIZE];
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        matrix[i] = new double[MATRIX_SIZE];
        for (int j = 0; j < MATRIX_SIZE; j++)
        {
            matrix[i][j] = 0.0;
        }
    }

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        for (int j = 0; j < MATRIX_SIZE; j++)
        {
            matrix[i][j] = overpressure(i, j);
        }
    }
    auto end = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Sequential Running time: " << ms << " ms\n";

    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        delete[] matrix[i];
    }
    
    return 0;
}