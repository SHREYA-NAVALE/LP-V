// Implement Min, Max, Sum and Average operations using Parallel Reduction.

#include <iostream>
#include <omp.h>
using namespace std;

#define MAX 1000

int main() {
    int n = 10;
    int arr[MAX] = {10, 20, 5, 8, 25, 3, 15, 30, 2, 18};

    int sum = 0;
    int min_val = arr[0];
    int max_val = arr[0];

    // Parallel Reduction
    #pragma omp parallel for reduction(+:sum) reduction(min:min_val) reduction(max:max_val)
    for(int i = 0; i < n; i++) {
        sum += arr[i];

        if(arr[i] < min_val)
            min_val = arr[i];

        if(arr[i] > max_val)
            max_val = arr[i];
    }

    float avg = (float)sum / n;

    cout << "Sum = " << sum << endl;
    cout << "Min = " << min_val << endl;
    cout << "Max = " << max_val << endl;
    cout << "Average = " << avg << endl;

    return 0;
}