NUM_THREADS=4 #Change to test with more threads 

g++ -fopenmp Lab1_2411855.cpp -o Lab1_2411855

echo "OMP_NUM_THREADS = $NUM_THREADS"
OMP_NUM_THREADS=$NUM_THREADS ./Lab1_2411855