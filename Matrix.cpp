#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#define N 4   //Matrix Size
#define Q 15  //15 fractional bits.
#define FIXED_SCALE (1 << Q)   //32768 for Q15
#define SWEEPS 10 //Number of sweeps 

//Fixed-point Converters
#define TO_FIXED(x) ((int32_t)((x) * FIXED_SCALE))  //This converts a float or dooble into fixed-point integer form. 
#define TO_FLOAT(x) ((float)(x) / FIXED_SCALE)      //This converts a in32 into a float. 
static inline double f32(int32_t q) { return (double)q / FIXED_SCALE; } //Returns a double instead of a float. 

/***Approximations: arctan, sin, cos (Q15)***/
//Piecewise linear arctan
//Coeffs are slopes/intercepts scaled by 2^15.
static inline int32_t fixed_arctan(int32_t X) {
    if (X > TO_FIXED(1.0))  X = TO_FIXED(1.0);
    if (X < -TO_FIXED(1.0)) X = -TO_FIXED(1.0);

    // slopes/intercept in Q15
    // 0.644 ≈ 0.644 * 32768 = 21103
    // 0.928 ≈ 0.928 * 32768 = 30409
    // 0.142 ≈ 0.142 * 32768 =  4653
    const int32_t S_LO = 21103;  // 0.644 in Q15
    const int32_t S_MD = 30409;  // 0.928 in Q15
    const int32_t B = 4653;  // 0.142 in Q15

    if (X > TO_FIXED(0.5)) {
        // ~0.644*x + 0.142
        return (int32_t)(((int64_t)S_LO * X) >> Q) + B;
    }
    else if (X >= -TO_FIXED(0.5)) {
        // ~0.928*x
        return (int32_t)(((int64_t)S_MD * X) >> Q);
    }
    else {
        // ~0.644*x - 0.142
        return (int32_t)(((int64_t)S_LO * X) >> Q) - B;
    }
}

// Small-angle approximation in Q15:
// sin(x) ≈ x, cos(x) ≈ 1 - x^2/2
static inline int32_t fixed_sin(int32_t theta) {
    return theta; // Q15
}
static inline int32_t fixed_cos(int32_t theta) {
    // x^2 -> Q30; >>Q -> Q15; then /2
    int64_t theta_sq_q30 = (int64_t)theta * (int64_t)theta; // Q15*Q15 = Q30
    int32_t theta_sq_q15 = (int32_t)(theta_sq_q30 >> Q);    // -> Q15
    return FIXED_SCALE - (theta_sq_q15 >> 1);               // 1 - x^2/2
}

// ---- Linear algebra helpers (Q15) ----
static inline void set_identity(int32_t A[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (i == j) ? FIXED_SCALE : 0;
        }
    }
}
static inline void print_matrix(const int32_t M[N][N]) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j)
            printf("%10.6f ", TO_FLOAT(M[i][j]));
        printf("\n");
    }
    printf("\n");
}

static inline double offdiag_sse(const int32_t M[N][N]) {
    double s = 0.0;
    for (int i = 0; i < N; i++) {

        for (int j = 0; j < N; j++) {

            if (i != j) {
                double v = f32(M[i][j]);
                s += v * v;
            }
        }
    }
    return s;
}

static inline double max_offdiag_abs(const int32_t M[N][N]) {
    double m = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i != j) {
                double a = fabs(f32(M[i][j]));
                if (a > m) m = a;
            }
        }
    }
    return m;
}

// ||A^T A - I||_F
static inline double ortho_err(const int32_t A[N][N]) {
    double s = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double dot = 0.0;
            for (int k = 0; k < N; k++) dot += f32(A[k][i]) * f32(A[k][j]);
            double t = dot - (i == j ? 1.0 : 0.0);
            s += t * t;
        }
    }
    return sqrt(s);
}

static inline void matmul_AB(const int32_t A[N][N], const int32_t B[N][N], int32_t C[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int64_t acc = 0;
            for (int k = 0; k < N; k++) {
                acc += (int64_t)A[i][k] * B[k][j]; // Q15*Q15 -> Q30
            }
            C[i][j] = (int32_t)(acc >> Q); // -> Q15
        }
    }
}
static inline void matmul_ABt(const int32_t A[N][N], const int32_t Bt[N][N], int32_t C[N][N]) {
    for (int i = 0; i < N; i++) {

        for (int j = 0; j < N; j++) {
            int64_t acc = 0;
            for (int k = 0; k < N; k++) {
                acc += (int64_t)A[i][k] * Bt[j][k]; // Q30
            }
            C[i][j] = (int32_t)(acc >> Q); // -> Q15
        }
    }
}

static inline double frob_norm_diff(const int32_t X[N][N], const int32_t Y[N][N]) {
    double s = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double d = f32(X[i][j]) - f32(Y[i][j]);
            s += d * d;
        }
        return sqrt(s);
    }
}
//Rotations (Givens-like), left and right (Q15)

// Left-multiply rows i,j of target T by G(i,j,theta)
static inline void apply_left_rotation_to(int32_t T[N][N], int i, int j, int32_t theta) {

    int32_t c = fixed_cos(theta), s = fixed_sin(theta);

    for (int k = 0; k < N; k++) {
        
        int64_t ci = (int64_t)c * T[i][k];
        int64_t sj = (int64_t)s * T[j][k];
        int64_t si = (int64_t)s * T[i][k];
        int64_t cj = (int64_t)c * T[j][k];
        
        int32_t ti = (int32_t)((ci - sj) >> Q);
        int32_t tj = (int32_t)((si + cj) >> Q);
        T[i][k] = ti; T[j][k] = tj;
    }
}

// Right rotation on M is left rotation on its columns (equivalently accumulate into V)
static inline void apply_right_rotation(int32_t M[N][N], int i, int j, int32_t theta) {

    int32_t c = fixed_cos(theta), s = fixed_sin(theta);

    for (int k = 0; k < N; k++) {

        //multiple M by the right rotation matrix
        //values are scaled to int64 to avoid overflow
        int64_t cki = (int64_t)c * M[k][i];
        int64_t skj = (int64_t)s * M[k][j];
        int64_t ski = (int64_t)s * M[k][i];
        int64_t ckj = (int64_t)c * M[k][j];
        
        //values are rescaled down to int32 and input back to the matrix M. 
        int32_t ti = (int32_t)((cki - skj) >> Q);
        int32_t tj = (int32_t)((ski + ckj) >> Q);
        M[k][i] = ti; M[k][j] = tj;
    }
}

static inline void apply_rotation_accum(int32_t M[N][N], int32_t U[N][N], int32_t V[N][N],
    int i, int j, int32_t thetaL, int32_t thetaR)
{
    /*
    * The jacobi method requires multiple iterations, and cannot be simply rotated once. So the diagonalization occurs after multiple iterations within the sweep.
    * 
    * As such, the U and V also act to accumulate over time. 
    */

    // Left rotation on M and accumulate in U: U <- G_L * U
    apply_left_rotation_to(M, i, j, thetaL);
    apply_left_rotation_to(U, i, j, thetaL);

    // Right rotation on M and accumulate in V: V <- G_R * V
    apply_right_rotation(M, i, j, thetaR);
    apply_left_rotation_to(V, i, j, thetaR);
}

//Diagonalization with diagnostics (Q15)

void diagonalize_with_checks(const int32_t M0[N][N], int32_t M[N][N]) {
    // Working copy of M0 -> M
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) M[i][j] = M0[i][j];

    int32_t U[N][N], V[N][N];
    set_identity(U); set_identity(V);

    const int pairs[6][2] = { {0,1},{0,2},{0,3},{1,2},{1,3},{2,3} };

    printf("Off-Diag SSE Before: %.2f\n", offdiag_sse(M));

    for (int sweep = 0; sweep < SWEEPS; ++sweep) {
        for (int p = 0; p < 6; ++p) {
            int i = pairs[p][0], j = pairs[p][1];

            int32_t mii = M[i][i], mjj = M[j][j], mij = M[i][j], mji = M[j][i];

            // thetaSum = atan( (mji+mij) / (mjj-mii) )
            int32_t num1 = mji + mij;
            int32_t den1 = mjj - mii;
            int32_t ratio1 = (den1 == 0) ? 0 : (int32_t)(((int64_t)num1 << Q) / den1);
            int32_t thetaSum = fixed_arctan(ratio1);

            // thetaDiff = atan( (mji-mij) / (mjj+mii) )
            int32_t num2 = mji - mij;
            int32_t den2 = mjj + mii;
            int32_t ratio2 = (den2 == 0) ? 0 : (int32_t)(((int64_t)num2 << Q) / den2);
            int32_t thetaDiff = fixed_arctan(ratio2);

            int32_t thetaR = (thetaSum + thetaDiff) >> 1;
            int32_t thetaL = (thetaSum - thetaDiff) >> 1;

            apply_rotation_accum(M, U, V, i, j, thetaL, thetaR);
        }
        printf("After sweep %d: Off-Diag SSE=%.3f, max(offdiag)=%.3g\n",
            sweep + 1, offdiag_sse(M), max_offdiag_abs(M));
    }

    // Orthogonality of U and V
    //printf("Orthogonality Error of (U) = %.3e\n", ortho_err(U));       //Frobenius Norm=(U^T U - I)
    //printf("Orthogonality Error of (V) = %.3e\n", ortho_err(V));       //Frobenius Norm=(V^T V - I)

    // Reconstruction: S = U * M0 * V^T
    //int32_t UM[N][N], S[N][N];
    //matmul_AB(U, M0, UM);
    //matmul_ABt(UM, V, S);

    //printf("Reconstruction error ||U*M0*V^T - M_final||_F = %.3e\n", frob_norm_diff(S, M));
}

//  Demo main 

int main(void) {
    // Original matrix in Q15 fixed-point
    int32_t M0[N][N] = {
        {TO_FIXED(31), TO_FIXED(77),  TO_FIXED(-11), TO_FIXED(26)},
        {TO_FIXED(-42),TO_FIXED(14),  TO_FIXED(79),  TO_FIXED(-53)},
        {TO_FIXED(-68),TO_FIXED(-10), TO_FIXED(45),  TO_FIXED(90)},
        {TO_FIXED(34), TO_FIXED(16),  TO_FIXED(38),  TO_FIXED(-19)}
    };

    int32_t M[N][N]; //This is the working Matrix. 

    printf("Original Matrix (float view):\n");
    print_matrix(M0);

    diagonalize_with_checks(M0, M);

    printf("\nDiagonalized Matrix (approx, float view):\n");
    print_matrix(M);

    printf("Final Maximum Off-Diag = %.5g\n", max_offdiag_abs(M));
    return 0;
}

