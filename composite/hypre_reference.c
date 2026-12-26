/* hypre's conjugate gradient with its own multigrid, as an outside reference for composite.kernels3.

   mpicc -O3 -march=native -I/usr/include/hypre hypre_reference.c -lHYPRE -lm -o hypre_reference
   ./hypre_reference FILE METHOD OPTION TOLERANCE

   FILE holds int64 n and steps, then float64 arrays without padding: d, x, y, z, and for every time step the right-hand
   side and the starting guess. METHOD is pfmg, smg or boomer. OPTION is the relaxation type for pfmg (0 to 3) and the
   strength threshold in percent for boomer. Prints set-up ms, solve ms, iterations and the largest true relative residual. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <HYPRE.h>
#include <HYPRE_krylov.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_struct_ls.h>
#include <mpi.h>

static double *d, *x, *y, *z;
static long n;

static double largest_residual(const double *b, const double *u) {
    double r2 = 0, b2 = 0;
    for (long i = 0, k = 0; i < n; i++)
        for (long j = 0; j < n; j++)
            for (long l = 0; l < n; l++, k++) {
                double v = b[k] - d[k] * u[k];
                if (l + 1 < n) v += x[k] * u[k + 1];
                if (l > 0) v += x[k - 1] * u[k - 1];
                if (j + 1 < n) v += y[k] * u[k + n];
                if (j > 0) v += y[k - n] * u[k - n];
                if (i + 1 < n) v += z[k] * u[k + n * n];
                if (i > 0) v += z[k - n * n] * u[k - n * n];
                r2 += v * v;
                b2 += b[k] * b[k];
            }
    return sqrt(r2 / b2);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    HYPRE_Init();
    MPI_Comm comm = MPI_COMM_SELF;
    long head[2];
    FILE *file = fopen(argv[1], "rb");
    if (argc < 5 || !file || fread(head, 8, 2, file) != 2) return 1;
    n = head[0];
    long steps = head[1], size = n * n * n;
    double *all = malloc(sizeof(double) * size * (4 + 2 * steps));
    if (fread(all, 8, size * (4 + 2 * steps), file) != (size_t)(size * (4 + 2 * steps))) return 1;
    fclose(file);
    d = all, x = all + size, y = all + 2 * size, z = all + 3 * size;
    double tol = atof(argv[4]), setup, solve = 0, worst = 0, *u = malloc(8 * size);
    int option = atoi(argv[3]), total = 0;

    if (strcmp(argv[2], "boomer")) {
        int smg = !strcmp(argv[2], "smg"), low[3] = {0, 0, 0}, high[3] = {n - 1, n - 1, n - 1}, entries[4] = {0, 1, 2, 3};
        int offsets[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, ghost[6] = {1, 1, 1, 1, 1, 1};
        HYPRE_StructGrid grid;
        HYPRE_StructStencil stencil;
        HYPRE_StructMatrix A;
        HYPRE_StructVector b, v;
        HYPRE_StructSolver cg, inner;
        HYPRE_StructGridCreate(comm, 3, &grid);
        HYPRE_StructGridSetExtents(grid, low, high);
        HYPRE_StructGridAssemble(grid);
        HYPRE_StructStencilCreate(3, 4, &stencil);
        for (int k = 0; k < 4; k++) HYPRE_StructStencilSetElement(stencil, k, offsets[k]);
        HYPRE_StructMatrixCreate(comm, grid, stencil, &A);
        HYPRE_StructMatrixSetSymmetric(A, 1);
        HYPRE_StructMatrixSetNumGhost(A, ghost);
        HYPRE_StructMatrixInitialize(A);
        double *values = malloc(8 * size * 4);
        for (long k = 0; k < size; k++) values[4 * k] = d[k], values[4 * k + 1] = -x[k], values[4 * k + 2] = -y[k], values[4 * k + 3] = -z[k];
        HYPRE_StructMatrixSetBoxValues(A, low, high, 4, entries, values);
        HYPRE_StructMatrixAssemble(A);
        HYPRE_StructVectorCreate(comm, grid, &b);
        HYPRE_StructVectorCreate(comm, grid, &v);
        HYPRE_StructVectorInitialize(b);
        HYPRE_StructVectorInitialize(v);
        HYPRE_StructPCGCreate(comm, &cg);
        HYPRE_StructPCGSetMaxIter(cg, 500);
        HYPRE_StructPCGSetTol(cg, tol);
        HYPRE_StructPCGSetTwoNorm(cg, 1);
        if (smg) {
            HYPRE_StructSMGCreate(comm, &inner);
            HYPRE_StructSMGSetMaxIter(inner, 1);
            HYPRE_StructSMGSetTol(inner, 0);
            HYPRE_StructSMGSetZeroGuess(inner);
            HYPRE_StructPCGSetPrecond(cg, HYPRE_StructSMGSolve, HYPRE_StructSMGSetup, inner);
        } else {
            HYPRE_StructPFMGCreate(comm, &inner);
            HYPRE_StructPFMGSetMaxIter(inner, 1);
            HYPRE_StructPFMGSetTol(inner, 0);
            HYPRE_StructPFMGSetZeroGuess(inner);
            HYPRE_StructPFMGSetRelaxType(inner, option);
            HYPRE_StructPCGSetPrecond(cg, HYPRE_StructPFMGSolve, HYPRE_StructPFMGSetup, inner);
        }
        for (long t = 0; t < steps + 1; t++) {
            long s = t ? t - 1 : 0;
            HYPRE_StructVectorSetBoxValues(b, low, high, all + size * (4 + 2 * s));
            HYPRE_StructVectorSetBoxValues(v, low, high, all + size * (5 + 2 * s));
            HYPRE_StructVectorAssemble(b);
            HYPRE_StructVectorAssemble(v);
            double begin = MPI_Wtime();
            if (!t) {
                HYPRE_StructPCGSetup(cg, A, b, v);
                setup = MPI_Wtime() - begin;
                continue;
            }
            int count;
            HYPRE_StructPCGSolve(cg, A, b, v);
            solve += MPI_Wtime() - begin;
            HYPRE_StructPCGGetNumIterations(cg, &count);
            HYPRE_StructVectorGetBoxValues(v, low, high, u);
            total += count;
            worst = fmax(worst, largest_residual(all + size * (4 + 2 * s), u));
        }
    } else {
        HYPRE_IJMatrix ij;
        HYPRE_IJVector right, left;
        HYPRE_ParCSRMatrix A;
        HYPRE_ParVector b, v;
        HYPRE_Solver cg, inner;
        HYPRE_IJMatrixCreate(comm, 0, size - 1, 0, size - 1, &ij);
        HYPRE_IJMatrixSetObjectType(ij, HYPRE_PARCSR);
        HYPRE_IJMatrixInitialize(ij);
        int *rows = malloc(4 * size);
        for (long i = 0, k = 0; i < n; i++)
            for (long j = 0; j < n; j++)
                for (long l = 0; l < n; l++, k++) {
                    int columns[7], count = 0, row = k;
                    double values[7];
                    rows[k] = k;
#define ADD(test, where, what) if ((test) && (what) != 0) columns[count] = (where), values[count++] = (what)
                    ADD(1, k, d[k]);
                    ADD(l + 1 < n, k + 1, -x[k]);
                    ADD(l > 0, k - 1, -x[k - 1]);
                    ADD(j + 1 < n, k + n, -y[k]);
                    ADD(j > 0, k - n, -y[k - n]);
                    ADD(i + 1 < n, k + n * n, -z[k]);
                    ADD(i > 0, k - n * n, -z[k - n * n]);
                    HYPRE_IJMatrixSetValues(ij, 1, &count, &row, columns, values);
                }
        HYPRE_IJMatrixAssemble(ij);
        HYPRE_IJMatrixGetObject(ij, (void **)&A);
        HYPRE_IJVector *both[2] = {&right, &left};
        for (int k = 0; k < 2; k++) {
            HYPRE_IJVectorCreate(comm, 0, size - 1, both[k]);
            HYPRE_IJVectorSetObjectType(*both[k], HYPRE_PARCSR);
        }
        HYPRE_ParCSRPCGCreate(comm, &cg);
        HYPRE_PCGSetMaxIter(cg, 500);
        HYPRE_PCGSetTol(cg, tol);
        HYPRE_PCGSetTwoNorm(cg, 1);
        HYPRE_BoomerAMGCreate(&inner);
        HYPRE_BoomerAMGSetPrintLevel(inner, 0);
        HYPRE_BoomerAMGSetStrongThreshold(inner, option / 100.0);
        HYPRE_BoomerAMGSetMaxIter(inner, 1);
        HYPRE_BoomerAMGSetTol(inner, 0);
        HYPRE_PCGSetPrecond(cg, (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSolve, (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSetup, inner);
        for (long t = 0; t < steps + 1; t++) {
            long s = t ? t - 1 : 0;
            for (int k = 0; k < 2; k++) {
                HYPRE_IJVectorInitialize(*both[k]);
                HYPRE_IJVectorSetValues(*both[k], size, rows, all + size * (4 + k + 2 * s));
                HYPRE_IJVectorAssemble(*both[k]);
            }
            HYPRE_IJVectorGetObject(right, (void **)&b);
            HYPRE_IJVectorGetObject(left, (void **)&v);
            double begin = MPI_Wtime();
            if (!t) {
                HYPRE_ParCSRPCGSetup(cg, A, b, v);
                setup = MPI_Wtime() - begin;
                continue;
            }
            int count;
            HYPRE_ParCSRPCGSolve(cg, A, b, v);
            solve += MPI_Wtime() - begin;
            HYPRE_PCGGetNumIterations(cg, &count);
            HYPRE_IJVectorGetValues(left, size, rows, u);
            total += count;
            worst = fmax(worst, largest_residual(all + size * (4 + 2 * s), u));
        }
    }
    printf("%.3f %.3f %d %.3e\n", 1e3 * setup, 1e3 * solve, total, worst);
    MPI_Finalize();
    return 0;
}
