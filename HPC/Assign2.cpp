// Write a program to implement Parallel Bubble Sort and Merge sort using OpenMP. Use 
// existing algorithms and measure the performance of sequential and parallel algorithms.

#include <iostream>
#include <omp.h>
using namespace std;

#define MAX 1000

// Utility function
void printArray(int arr[], int n) {
    for(int i = 0; i < n; i++)
        cout << arr[i] << " ";
    cout << endl;
}

// ---------------- BUBBLE SORT ----------------

// Sequential Bubble Sort
void bubbleSortSeq(int arr[], int n) {
    for(int i = 0; i < n-1; i++) {
        for(int j = 0; j < n-i-1; j++) {
            if(arr[j] > arr[j+1]) {
                int temp = arr[j];
                arr[j] = arr[j+1];
                arr[j+1] = temp;
            }
        }
    }
}

// Parallel Bubble Sort (Odd-Even Sort)
void bubbleSortPar(int arr[], int n) {
    for(int i = 0; i < n; i++) {

        // Even phase
        #pragma omp parallel for
        for(int j = 0; j < n-1; j += 2) {
            if(arr[j] > arr[j+1]) {
                int temp = arr[j];
                arr[j] = arr[j+1];
                arr[j+1] = temp;
            }
        }

        // Odd phase
        #pragma omp parallel for
        for(int j = 1; j < n-1; j += 2) {
            if(arr[j] > arr[j+1]) {
                int temp = arr[j];
                arr[j] = arr[j+1];
                arr[j+1] = temp;
            }
        }
    }
}

// ---------------- MERGE SORT ----------------

// Merge function
void merge(int arr[], int l, int m, int r) {
    int temp[MAX];
    int i = l, j = m+1, k = l;

    while(i <= m && j <= r) {
        if(arr[i] < arr[j])
            temp[k++] = arr[i++];
        else
            temp[k++] = arr[j++];
    }

    while(i <= m) temp[k++] = arr[i++];
    while(j <= r) temp[k++] = arr[j++];

    for(int i = l; i <= r; i++)
        arr[i] = temp[i];
}

// Sequential Merge Sort
void mergeSortSeq(int arr[], int l, int r) {
    if(l < r) {
        int m = (l + r) / 2;
        mergeSortSeq(arr, l, m);
        mergeSortSeq(arr, m+1, r);
        merge(arr, l, m, r);
    }
}

// Parallel Merge Sort
void mergeSortPar(int arr[], int l, int r) {
    if(l < r) {
        int m = (l + r) / 2;

        #pragma omp parallel sections
        {
            #pragma omp section
            mergeSortPar(arr, l, m);

            #pragma omp section
            mergeSortPar(arr, m+1, r);
        }

        merge(arr, l, m, r);
    }
}

// ---------------- MAIN ----------------

int main() {
    int n = 10;
    int arr1[MAX] = {10,9,8,7,6,5,4,3,2,1};
    int arr2[MAX], arr3[MAX], arr4[MAX];

    // Copy arrays
    for(int i=0;i<n;i++){
        arr2[i]=arr1[i];
        arr3[i]=arr1[i];
        arr4[i]=arr1[i];
    }

    double start, end;

    // Sequential Bubble
    start = omp_get_wtime();
    bubbleSortSeq(arr1, n);
    end = omp_get_wtime();
    cout << "Sequential Bubble Time: " << end - start << endl;

    // Parallel Bubble
    start = omp_get_wtime();
    bubbleSortPar(arr2, n);
    end = omp_get_wtime();
    cout << "Parallel Bubble Time: " << end - start << endl;

    // Sequential Merge
    start = omp_get_wtime();
    mergeSortSeq(arr3, 0, n-1);
    end = omp_get_wtime();
    cout << "Sequential Merge Time: " << end - start << endl;

    // Parallel Merge
    start = omp_get_wtime();
    mergeSortPar(arr4, 0, n-1);
    end = omp_get_wtime();
    cout << "Parallel Merge Time: " << end - start << endl;

    return 0;
}