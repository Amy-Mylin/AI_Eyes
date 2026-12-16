/* 盒端对照。每个纵深截面独立累加，使用与原NumPy判据相同的双精度公式。 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void count_rays(const double *x, const double *y, const double *z, size_t points,
                double ox, double oy, double oz, double left, double near,
                double cell, double body_height, int levels, int rows, int cols,
                int workers, int32_t *counts) {
    #pragma omp parallel for num_threads(workers) schedule(static)
    for (int row = 0; row < rows; ++row) {
        const double plane = near + (row + 0.5) * cell;
        const double distance = plane - oz;
        for (size_t i = 0; i < points; ++i) {
            const double dz = z[i] - oz;
            const double abs_dz = fabs(dz);
            if (abs_dz <= 1e-9) continue;
            const double fraction = distance / dz;
            const double end = 1.0 - cell / (2.0 * abs_dz);
            if (!(fraction > 0.0 && fraction < end)) continue;
            const double px = ox + fraction * (x[i] - ox);
            const double py = oy + fraction * (y[i] - oy);
            const double col_value = (px - left) / cell;
            const double level_value = py / cell;
            if (!(col_value >= 0.0 && col_value < cols &&
                  level_value >= 0.0 && level_value < levels && py < body_height)) continue;
            const int col = (int)col_value;
            const int level = (int)level_value;
            const int sub = (int)((col_value - col) * 3.0);
            const size_t index = ((size_t)level * rows * cols + row * cols + col) * 3;
            counts[index + (sub < 2 ? sub : 2)]++;
        }
    }
}
