#include <mpi.h>
#include <iostream>
#include <vector>
#include <numeric>
#include <cstdlib>
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <cstring>
#include <cmath>

#define MATRIX_SIZE 4000
#define PADDING_VALUE 0.0
#define TIME 200
#define D 1000
#define k 0.0001
#define LAMBDA 0.00003
#define U_X 3.3
#define U_Y 1.4
#define D_X sqrt(10) /* Each cell corresponds to a 10 square km area */
#define D_Y sqrt(10)
#define D_T 1

int readMatrixFile(double** matrix) {
    FILE* file = fopen("radioactive_matrix.csv", "r");
    if (file == nullptr) {
        std::cerr << "Cannot open radioactive_matrix.csv\n";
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

        if (row >= MATRIX_SIZE) {
            std::cerr << "CSV contains more than " << MATRIX_SIZE << " rows\n";
            ok = 0;
            break;
        }

        char* token = strtok(line, ",");
        for (int col = 0; col < MATRIX_SIZE; ++col) {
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

    if (ok && row != MATRIX_SIZE) {
        std::cerr << "Expected " << MATRIX_SIZE << " rows, got " << row << '\n';
        ok = 0;
    }

    free(line);  // getline allocates this buffer
    fclose(file);
    return ok;
}

double gradient_1(double** A, int row, int col, int range){
    double CRowLast;
    double CColLast;

    if(row - 1 < 0) CRowLast = PADDING_VALUE;
    else CRowLast = A[row-1][col];

    if(col - 1 < 0) CColLast = PADDING_VALUE;
    else CColLast = A[row][col-1];

    double reVal = U_X * (A[row][col] - CRowLast) / D_X + U_Y * (A[row][col] - CColLast) / D_Y;
    return reVal;
}

double gradient_2(double** A, int row, int col, int range){
    double CRowLast;
    double CRowNext;
    double CColLast;
    double CColNext;

    if(row - 1 < 0) CRowLast = PADDING_VALUE;
    else CRowLast = A[row-1][col];
    if(row + 1 >= range) CRowNext = PADDING_VALUE;
    else CRowNext = A[row+1][col];

    if(col - 1 < 0) CColLast = PADDING_VALUE;
    else CColLast = A[row][col-1];
    if(col + 1 >= MATRIX_SIZE) CColNext = PADDING_VALUE;
    else CColNext = A[row][col+1];

    double reVal = (CRowNext - 2 * A[row][col] + CRowLast) / pow(D_X, 2) + (CColNext - 2 * A[row][col] + CColLast) / pow(D_Y, 2);
    return reVal;
}

double derivative(double** A, int row, int col, int range){
    return D * gradient_2(A, row, col, range) - (LAMBDA + k) * A[row][col] - gradient_1(A, row, col, range);
}

double compute_cell(double** A, int row, int col, int range) {
    double Cnew = A[row][col] + D_T * derivative(A, row, col, range);

    return Cnew;
}

int main(int argc, char** argv) {
    int world_rank = 0, world_size = 1;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if(world_size < 2){
        std::cout << "Not enough Process!!!\n";
        MPI_Finalize();
        return 0;
    }

    int chunk = (MATRIX_SIZE + (world_size - 1) - 1) / (world_size - 1); // ceil(MATRIX_SIZE / world_size)
    int range = chunk + 2;
    int start = 1;
    int end = range - 1;
    if (world_rank == 1)
    {
        range--;
        start--;
        end--;
    }
    if (world_rank == world_size - 1)
    {
        if (world_rank == 1) range = MATRIX_SIZE;
        else range = MATRIX_SIZE - (world_size - 2) * chunk + 1;
        end = range;
    }
    
    double** matrix = nullptr;
    double** result = nullptr;
    if(world_rank == 0){
        matrix = new double*[MATRIX_SIZE];
        for (int i = 0; i < MATRIX_SIZE; i++) {
            matrix[i] = new double[MATRIX_SIZE];
        }

        if(readMatrixFile(matrix) == 0) return 0;
        else std::cout << "Collected data from radioactive_matrix.csv\n";
    }
    else{
        matrix = new double*[range];
        for (int i = 0; i < range; i++) {
            matrix[i] = new double[MATRIX_SIZE];
        }

        result = new double*[range];
        for (int i = 0; i < range; i++) {
            result[i] = new double[MATRIX_SIZE];
            for (int j = 0; j < MATRIX_SIZE; j++){
                result[i][j] = 0.0; 
            }
        }
    }
    
    // ------------------ Barrier: synchronize before timing --------------
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int t = 0; t < TIME; t++)
    {
        if (world_rank == 0)
        {
            for (int i = 0; i < MATRIX_SIZE; i++)
            {
                int num = (i / chunk) + 1;
                if (i % chunk == 0 && num > 1) {
                    MPI_Send(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num - 1, 1, MPI_COMM_WORLD);
                    MPI_Send(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num, 1, MPI_COMM_WORLD);
                }
                else if (i % chunk == (chunk - 1) && num < world_size - 1) {
                    MPI_Send(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num, 1, MPI_COMM_WORLD);
                    MPI_Send(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num + 1, 1, MPI_COMM_WORLD);
                }
                else {
                    MPI_Send(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num, 1, MPI_COMM_WORLD);
                }
            }

            for (int i = 0; i < MATRIX_SIZE; i++)
            {
                int num = (i / chunk) + 1;
                MPI_Recv(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
        else
        {
            for (int i = 0; i < range; i++)
            {
                MPI_Recv(matrix[i], MATRIX_SIZE, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            
            for (int i = start; i < end; i++)
            {
                for (int j = 0; j < MATRIX_SIZE; j++)
                {
                    result[i][j] = compute_cell(matrix, i, j, range);
                }
            }

            for (int i = start; i < end; i++)
            {
                MPI_Send(result[i], MATRIX_SIZE, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ------------------ Barrier: synchronize end of the phase -----------
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    // ------------------ Report on root ----------------------------------
    if (world_rank == 0) {
        std::cout << "Elapsed (synchronized) time for 2nd Parallel Program = " << (t1 - t0) << " s\n";
    }

    /* Free memory */
    if(world_rank == 0){
        for (int i = 0; i < MATRIX_SIZE; i++) {
            delete[] matrix[i];
        }
    }
    else{
        for (int i = 0; i < range; i++) {
            delete[] matrix[i];
            delete[] result[i];
        }
    }

    MPI_Finalize();

    return 0;
}