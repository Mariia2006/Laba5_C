#include <iostream>
#include <climits>
#include <utility>
#include "omp.h"

using namespace std;

const int ROWS = 15000;
const int COLS = 15000;

int* arr;

void init_arr();
long long total_sum_matrix(int num_threads);
pair<long long, int> min_row_sum_matrix(int num_threads);

int main() {
    arr = new int[ROWS * COLS];
    
    init_arr();

    omp_set_nested(1); 
    
    double t1 = omp_get_wtime();
    
#pragma omp parallel sections
    {
#pragma omp section
        {
            cout << "--- Testing Total Sum ---" << endl;
            int threads[] = {1, 2, 4, 8, 16};
            for (int t : threads) {
                long long sum = total_sum_matrix(t);
                cout << "Result sum (" << t << " th): " << sum << endl;
            }
        }
        
#pragma omp section
        {
            cout << "--- Testing Min Row Sum ---" << endl;
            int threads[] = {1, 2, 4, 8, 16};
            for (int t : threads) {
                pair<long long, int> result = min_row_sum_matrix(t);
                cout << "Result min sum (" << t << " th): " << result.first 
                     << " at row " << result.second << endl;
            }
        }
    }
    double t2 = omp_get_wtime();
    
    cout << "\nTotal execution time - " << t2 - t1 << " seconds" << endl;
    
    delete[] arr;
    return 0;
}

void init_arr() {
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) {
            arr[i * COLS + j] = 1;
        }
    }

    int target_row = ROWS / 2;
    for (int j = 0; j < COLS; j++) {
        arr[target_row * COLS + j] = -5;
    }
}

long long total_sum_matrix(int num_threads) {
    long long sum = 0;
    int total_elements = ROWS * COLS;
    
    double t1 = omp_get_wtime();
    
#pragma omp parallel for reduction(+:sum) num_threads(num_threads)
    for (int i = 0; i < total_elements; i++) {
        sum += arr[i];
    }
    
    double t2 = omp_get_wtime();
    cout << "sum " << num_threads << " threads worked - \t" << t2 - t1 << " seconds\n";

    return sum;
}

pair<long long, int> min_row_sum_matrix(int num_threads) {
    long long global_min_sum = LLONG_MAX;
    int global_min_row = -1;

    double t1 = omp_get_wtime();

#pragma omp parallel num_threads(num_threads)
    {
        long long local_min_sum = LLONG_MAX;
        int local_min_row = -1;

#pragma omp for
        for (int i = 0; i < ROWS; i++) {
            long long current_row_sum = 0;

            for (int j = 0; j < COLS; j++) {
                current_row_sum += arr[i * COLS + j];
            }

            if (current_row_sum < local_min_sum) {
                local_min_sum = current_row_sum;
                local_min_row = i;
            }
        }

#pragma omp critical
        {
            if (local_min_sum < global_min_sum) {
                global_min_sum = local_min_sum;
                global_min_row = local_min_row;
            }
        }
    }

    double t2 = omp_get_wtime();
    cout << "min_row " << num_threads << " threads worked - \t" << t2 - t1 << " seconds\n";

    return make_pair(global_min_sum, global_min_row);
}