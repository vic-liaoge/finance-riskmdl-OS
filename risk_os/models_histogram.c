/*
 * Optional in-process kernel for CART and logistic GBDT.
 * Same traversal order and double-precision additions as _histogram().
 * This translation unit is self-contained, requiring no external headers.
 */
int risk_os_histogram(
    const unsigned char *bins, const double *response, unsigned long long rows,
    const unsigned int *index, unsigned long long selected,
    unsigned int *counts, double *totals, unsigned int width)
{
    for (unsigned long long t = 0; t < selected; ++t) {
        const unsigned int i = index[t];
        if (i >= rows) return 1;
        const unsigned int bucket = bins[i];
        if (bucket >= width) return 2;
        ++counts[bucket];
        totals[bucket] += response[i];
    }
    return 0;
}
