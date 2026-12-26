#!/bin/sh
cd "$(dirname "$0")"
for f in lat filt ev; do g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -shared -fPIC $f.cpp -o $f.so; done
g++ -std=c++17 -O3 -fopenmp -shared -fPIC ../trajectory/integrate.cpp -o integrate.so
