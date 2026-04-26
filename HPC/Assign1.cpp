// 1. Design and implement Parallel Breadth First Search and Depth First Search based on existing 
// algorithms using OpenMP. Use a Tree or an undirected graph for BFS and DFS .


#include <iostream>
#include <omp.h>
using namespace std;

#define MAX 10

int graph[MAX][MAX];
int visited[MAX];
int n;

// Parallel BFS using manual queue
void parallelBFS(int start) {
    int queue[MAX];
    int front = 0, rear = 0;

    queue[rear++] = start;
    visited[start] = 1;

    cout << "Parallel BFS: ";

    while (front < rear) {
        int current = queue[front++];
        cout << current << " ";

        // Parallel processing of neighbors
        #pragma omp parallel for
        for (int i = 0; i < n; i++) {
            if (graph[current][i] == 1 && visited[i] == 0) {

                #pragma omp critical
                {
                    if (visited[i] == 0) {
                        visited[i] = 1;
                        queue[rear++] = i;
                    }
                }
            }
        }
    }
}

// Parallel DFS using recursion
void parallelDFS(int node) {
    visited[node] = 1;

    #pragma omp critical
    cout << node << " ";

    // Parallel exploration
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        if (graph[node][i] == 1 && visited[i] == 0) {
            parallelDFS(i);
        }
    }
}

int main() {
    n = 6;

    // Adjacency Matrix
    int temp[6][6] = {
        {0,1,1,0,0,0},
        {1,0,0,1,1,0},
        {1,0,0,0,0,1},
        {0,1,0,0,0,0},
        {0,1,0,0,0,0},
        {0,0,1,0,0,0}
    };

    // Copy graph
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            graph[i][j] = temp[i][j];
        }
    }

    // Initialize visited
    for(int i = 0; i < n; i++) {
        visited[i] = 0;
    }

    // Run BFS
    parallelBFS(0);

    // Reset visited
    for(int i = 0; i < n; i++) {
        visited[i] = 0;
    }

    cout << endl;

    // Run DFS
    cout << "Parallel DFS: ";
    parallelDFS(0);

    return 0;
}


// g++ -fopenmp bfs_dfs_openmp.cpp 
// ./a.out