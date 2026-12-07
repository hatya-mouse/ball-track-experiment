#include <stdexcept>
#include <vector>

using CostMatrix = std::vector<std::vector<double>>;

std::vector<int> hungarian(const CostMatrix &a) {
    int n = static_cast<int>(a.size());
    if (n == 0)
        return {};

    int m = static_cast<int>(a[0].size());
    if (m == 0)
        return std::vector<int>(n, -1);

    // Validate matrix dimensions
    for (const auto &row : a) {
        if (static_cast<int>(row.size()) != m)
            throw std::invalid_argument(
                "Hungarian: matrix must be rectangular");
    }

    // Transpose when rows > columns
    if (n > m) {
        CostMatrix transposed(m, std::vector<double>(n));

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                transposed[j][i] = a[i][j];
            }
        }

        auto reversed = hungarian(transposed);

        std::vector<int> result(n, -1);

        for (int j = 0; j < m; ++j) {
            if (reversed[j] != -1) {
                result[reversed[j]] = j;
            }
        }

        return result;
    }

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

    std::vector<int> result(n, -1);

    for (int j = 1; j <= m; ++j) {
        if (p[j] != 0) {
            result[p[j] - 1] = j - 1;
        }
    }

    return result;
}
