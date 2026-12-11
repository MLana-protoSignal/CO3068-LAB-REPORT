# Compile first
g++ -std=c++17 -pthread Lab3_2411855_Seq.cpp -o Lab3_2411855_Seq
g++ -std=c++17 -pthread Lab3_2411855_Par.cpp -o Lab3_2411855_Par

# Then run each program
echo "Running Sequential Computation ..."
./Lab3_2411855_Seq
echo "Running Parallel Computation ..."
./Lab3_2411855_Par