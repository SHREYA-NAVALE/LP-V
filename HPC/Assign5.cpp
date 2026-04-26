// Implement HPC application for AI/ML domain. Linear Regression

#include <iostream>
#include <omp.h>
using namespace std;

#define N 1000

double x[N], y[N];

// Initialize dataset
void initialize() {
    for(int i = 0; i < N; i++) {
        x[i] = i;
        y[i] = 2 * i + 5;  // y = 2x + 5
    }
}

// Sequential Linear Regression
void sequentialLR() {
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;

    for(int i = 0; i < N; i++) {
        sum_x += x[i];
        sum_y += y[i];
        sum_xy += x[i] * y[i];
        sum_x2 += x[i] * x[i];
    }

    double m = (N * sum_xy - sum_x * sum_y) / (N * sum_x2 - sum_x * sum_x);
    double c = (sum_y - m * sum_x) / N;

    cout << "Sequential -> m: " << m << " c: " << c << endl;
}

// Parallel Linear Regression
void parallelLR() {
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;

    #pragma omp parallel for reduction(+:sum_x, sum_y, sum_xy, sum_x2)
    for(int i = 0; i < N; i++) {
        sum_x += x[i];
        sum_y += y[i];
        sum_xy += x[i] * y[i];
        sum_x2 += x[i] * x[i];
    }

    double m = (N * sum_xy - sum_x * sum_y) / (N * sum_x2 - sum_x * sum_x);
    double c = (sum_y - m * sum_x) / N;

    cout << "Parallel -> m: " << m << " c: " << c << endl;
}

// MAIN
int main() {
    initialize();

    double start, end;

    // Sequential
    start = omp_get_wtime();
    sequentialLR();
    end = omp_get_wtime();
    cout << "Sequential Time: " << end - start << endl;

    // Parallel
    start = omp_get_wtime();
    parallelLR();
    end = omp_get_wtime();
    cout << "Parallel Time: " << end - start << endl;

    return 0;
}