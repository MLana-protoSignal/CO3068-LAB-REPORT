#include <vector>
#include <thread>
#include <queue>
#include <mutex>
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
#define NUM_THREAD 4
#define NUM_TASK MATRIX_SIZE*MATRIX_SIZE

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
double** matrix = nullptr;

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

struct Task {
    unsigned long long id;
    Task(unsigned long long id) : id(id) {}
};

class TaskQueue {
    private:
        std::mutex mtx;
        std::queue<Task*> queue;
        static TaskQueue* instance;

    public:
        void enqueue(Task* task) {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push(task);
        }

        Task* dequeue() {
            std::lock_guard<std::mutex> lock(mtx);

            if (!queue.empty()) {
                Task* task = queue.front();
                queue.pop();
                return task;
            }

            return nullptr;
        }

        bool isEmptyQueue(){
            return queue.empty();
        }

        static TaskQueue* get() {
            if (instance == nullptr) instance = new TaskQueue();

            return instance;
        }
};

class Worker {
    private:
        bool stop;
        std::thread t;
        int id;
        void run() {
            while (!stop) {
                Task* task = TaskQueue::get()->dequeue();
                if (task != nullptr) {
                    int row = (int)(task->id / MATRIX_SIZE);
                    int col = (int)(task->id % MATRIX_SIZE);
                    matrix[row][col] = overpressure(row, col);
                    delete task;
                } else {
                    // Sleep briefly to avoid busy-waiting (optional)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
        }

    public:
        Worker(int id) : id(id), stop(false) {
            t = std::thread(&Worker::run, this);
        }

        void exit() {
            stop = true;
            t.join();
        }
};

TaskQueue* TaskQueue::instance = nullptr;

int main() {
    /* Init */
    matrix = new double*[MATRIX_SIZE];
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        matrix[i] = new double[MATRIX_SIZE];
        for (int j = 0; j < MATRIX_SIZE; j++)
        {
            matrix[i][j] = 0.0;
        }
    }
    
    std::vector<Worker*> workers;
    for (int i = 0; i < NUM_THREAD; ++i) workers.push_back(new Worker(i));

    /* Start computation */
    auto start = std::chrono::steady_clock::now();
    for (unsigned long long i = 0; i < NUM_TASK; ++i) TaskQueue::get()->enqueue(new Task(i));
    while(!(TaskQueue::get()->isEmptyQueue())) {}
    auto end = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "Parallel Running time: " << ms << " ms\n";

    // Allow workers some time to process tasks
    std::this_thread::sleep_for(std::chrono::seconds(1));

    // Shutdown all workers
    for (Worker* worker : workers) {
        worker->exit();
        delete worker;
    }

    /* Free matrix array */
    for (int i = 0; i < MATRIX_SIZE; i++)
    {
        delete[] matrix[i];
    }
    
    return 0;
}
