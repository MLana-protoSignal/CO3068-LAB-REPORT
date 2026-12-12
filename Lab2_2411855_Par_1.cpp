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

double gradient_1(double** A, int row, int col){
    double CRowLast;
    double CColLast;

    if(row - 1 < 0) CRowLast = PADDING_VALUE;
    else CRowLast = A[row-1][col];

    if(col - 1 < 0) CColLast = PADDING_VALUE;
    else CColLast = A[row][col-1];

    double reVal = U_X * (A[row][col] - CRowLast) / D_X + U_Y * (A[row][col] - CColLast) / D_Y;
    return reVal;
}

double gradient_2(double** A, int row, int col){
    double CRowLast;
    double CRowNext;
    double CColLast;
    double CColNext;

    if(row - 1 < 0) CRowLast = PADDING_VALUE;
    else CRowLast = A[row-1][col];
    if(row + 1 >= MATRIX_SIZE) CRowNext = PADDING_VALUE;
    else CRowNext = A[row+1][col];

    if(col - 1 < 0) CColLast = PADDING_VALUE;
    else CColLast = A[row][col-1];
    if(col + 1 >= MATRIX_SIZE) CColNext = PADDING_VALUE;
    else CColNext = A[row][col+1];

    double reVal = (CRowNext - 2 * A[row][col] + CRowLast) / pow(D_X, 2) + (CColNext - 2 * A[row][col] + CColLast) / pow(D_Y, 2);
    return reVal;
}

double derivative(double** A, int row, int col){
    return D * gradient_2(A, row, col) - (LAMBDA + k) * A[row][col] - gradient_1(A, row, col);
}

double compute_cell(double** A, int row, int col) {
    double Cnew = A[row][col] + D_T * derivative(A, row, col);

    return Cnew;
}

int main(int argc, char** argv) {
    int world_rank = 0, world_size = 1;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    double** matrix = new double*[MATRIX_SIZE];
    for (int i = 0; i < MATRIX_SIZE; i++) {
        matrix[i] = new double[MATRIX_SIZE];
    }
    if(world_rank == 0){
        if(readMatrixFile(matrix) == 0) return 0;
        else std::cout << "Collected data from radioactive_matrix.csv\n";
    }

    int chunk = (MATRIX_SIZE + world_size - 1) / world_size; // ceil(MATRIX_SIZE / world_size)
    double** result = new double*[chunk];
    for (int i = 0; i < chunk; i++) {
        result[i] = new double[MATRIX_SIZE];
        for (int j = 0; j < MATRIX_SIZE; j++){
            result[i][j] = 0.0; 
        }
    }
    
    // ------------------ Barrier: synchronize before timing --------------
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int t = 0; t < TIME; t++)
    {
        for (int i = 0; i < MATRIX_SIZE; i++)
        {
            MPI_Bcast(matrix[i], MATRIX_SIZE, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        for (int i = 0; i < std::min(chunk * (world_rank + 1), MATRIX_SIZE) - chunk * world_rank; i++)
        {
            for (int j = 0; j < MATRIX_SIZE; j++)
            {
                result[i][j] = compute_cell(matrix, chunk * world_rank + i, j);
            }
        }
        
        if (world_rank == 0)
        {
            for (int i = 0; i < chunk; i++)
            {
                for (int j = 0; j < MATRIX_SIZE; j++)
                {
                    matrix[i][j] = result[i][j];
                }
            }

            for (int i = chunk; i < MATRIX_SIZE; i++)
            {
                int num = i / chunk;
                MPI_Recv(matrix[i], MATRIX_SIZE, MPI_DOUBLE, num, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
        else
        {
            for (int i = 0; i < std::min(chunk * (world_rank+1), MATRIX_SIZE) - chunk * world_rank; i++)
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
        std::cout << "Elapsed (synchronized) time for 1st Parallel Program = " << (t1 - t0) << " s\n";
    }

    /* Free memory */
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        delete[] matrix[i];
    }
    for (int i = 0; i < chunk; i++)
    {
        delete[] result[i];
    }
    
    MPI_Finalize();

    return 0;
}