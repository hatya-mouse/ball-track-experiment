#include <vector>

std::vector<int> hungarian(const std::vector<std::vector<double>> &a) {
    // Check if the input matrix is empty
    int n = static_cast<int>(a.size());
    if (n == 0)
        return {};

    int m = static_cast<int>(a[0].size());
    if (m == 0)
        return std::vector<int>(n, -1);

    int n = (int)a.size();
    int m = (int)a[0].size(); // n <= m

    std::vector<double> u(n + 1), v(m + 1);
    std::vector<int> p(m + 1), way(m + 1);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;

        std::vector<double> minv(m + 1, 1e18);
        std::vector<bool> used(m + 1, false);

        do {
            used[j0] = true;
            int i0 = p[j0];
            double delta = 1e18;
            int j1 = 0;

            for (int j = 1; j <= m; ++j) {
                if (used[j])
                    continue;

                double cur = a[i0 - 1][j - 1] - u[i0] - v[j];

                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }

                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }

            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    // Assign columns of the nonzero values to the result vector
    std::vector<int> result(n, -1);

    for (int j = 1; j <= m; ++j) {
        if (p[j] != 0) {
            result[p[j] - 1] = j - 1;
        }
    }

    return result;
}
