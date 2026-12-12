NUM_PROCESS=2 # Change for more process

# Compile first
g++ Lab2_2411855_Seq.cpp -o Lab2_2411855_Seq
mpicxx Lab2_2411855_Par_1.cpp -o Lab2_2411855_Par_1
mpicxx Lab2_2411855_Par_2.cpp -o Lab2_2411855_Par_2

# Then run each program
echo "Running Sequential Computation ..."
./Lab2_2411855_Seq
echo "Running First Parallel Computation ..."
mpirun -np $NUM_PROCESS ./Lab2_2411855_Par_1
echo "Running Second Parallel Computation ..."
mpirun -np $NUM_PROCESS ./Lab2_2411855_Par_2