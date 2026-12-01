#include <iostream>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <Eigen/SparseCholesky>
#include <Eigen/IterativeLinearSolvers>
#include <unsupported/Eigen/IterativeSolvers> 
#ifdef _WIN32
#define NOMINMAX       
#include <windows.h>   
#endif

using namespace Eigen;
using Clock = std::chrono::steady_clock;
const double PI = 3.141592;
using DMat = MatrixXd;
using CSR = SparseMatrix<double, RowMajor>;
using CSC = SparseMatrix<double, ColMajor>;

struct Problem
{
    CSR A;
    VectorXd b;
    VectorXd uExact;
};

Problem makeHelmholtz(int n, double k)
{
    const int N = n * n;
    const double h = 1.0 / (n + 1);
    const double theta = PI / 6;
    auto g = [&](double x, double y) { return std::sin(k * (x * std::cos(theta) + y * std::sin(theta))); };
    Problem p;
    p.b = VectorXd::Zero(N);
    p.uExact.resize(N);
    std::vector<Triplet<double>> t;
    t.reserve(5 * N);
    auto id = [n](int i, int j) { return i * n + j; };

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
        {
            const int row = id(i, j);
            const double x = (j + 1) * h, y = (i + 1) * h;
            p.uExact[row] = g(x, y);
            t.emplace_back(row, row, 4.0 - k * k * h * h);
            if (j > 0) t.emplace_back(row, id(i, j - 1), -1.0); else p.b[row] += g(0.0, y);
            if (j < n - 1) t.emplace_back(row, id(i, j + 1), -1.0); else p.b[row] += g(1.0, y);
            if (i > 0) t.emplace_back(row, id(i - 1, j), -1.0); else p.b[row] += g(x, 0.0);
            if (i < n - 1) t.emplace_back(row, id(i + 1, j), -1.0); else p.b[row] += g(x, 1.0);
        }
    p.A.resize(N, N);
    p.A.setFromTriplets(t.begin(), t.end());
    p.A.makeCompressed();
    return p;
}

struct RunInfo
{
    VectorXd x;
    int iters = -1;      // -1 - прямой метод
    bool ok = true;      // 0 - не разложилось 
};

struct Row
{
    std::string name;
    double t1 = 0, tN = 0;
    int iters = -1;
    bool ok = true;
    double resid = 0, err = 0;
};

template <class F>
double bestTime(F&& f, int reps, RunInfo& out)
{
    double best = 1e300;
    for (int r = 0; r < reps; r++)
    {
        auto s = Clock::now();
        out = f();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - s).count());
    }
    return best;
}

template <class MatA>
Row bench(const std::string& name, const MatA& A, const Problem& p,
    std::function<RunInfo()> solve, int nThreads, int reps)
{
    Row r; r.name = name;
    RunInfo info;
    Eigen::setNbThreads(1);
    omp_set_num_threads(1);
    r.t1 = bestTime(solve, reps, info);

    Eigen::setNbThreads(nThreads);
    omp_set_num_threads(nThreads);
    r.tN = bestTime(solve, reps, info);

    r.iters = info.iters;
    r.ok = info.ok && info.x.allFinite();
    r.resid = info.x.allFinite() ? (A * info.x - p.b).norm() / p.b.norm() : NAN;
    r.err = info.x.allFinite() ? (info.x - p.uExact).cwiseAbs().maxCoeff() : NAN;
    return r;
}

std::string pad(const std::string& s, int w, bool right = false)
{
    int len = 0;
    for (unsigned char c : s) if ((c & 0xC0) != 0x80) ++len;
    std::string sp(std::max(0, w - len), ' ');
    return right ? sp + s : s + sp;
}

void printTable(const char* title, const std::vector<Row>& rows, int nThreads)
{
    std::printf("\n%s\n", title);
    std::string thr = std::to_string(nThreads) + " пот., с";
    std::printf("%s%s%s%s%s%s\n", pad("Метод", 40).c_str(), pad("1 пот., с", 11, true).c_str(),
        pad(thr, 13, true).c_str(), pad("Ускор.", 9, true).c_str(), pad("Итер.", 9, true).c_str(),
        pad("Невязка", 11, true).c_str());
    std::printf("%s\n", std::string(93, '-').c_str());
    for (auto& r : rows)
    {
        char buf[128];
        std::string it = r.iters < 0 ? "прям." : std::to_string(r.iters);
        if (!r.ok) it = r.iters < 0 ? "СБОЙ" : "НЕ СХ.";
        std::snprintf(buf, sizeof buf, "%11.4f%13.4f%8.2fx", r.t1, r.tN, r.t1 / r.tN);
        std::string mid = buf + pad(it, 9, true);
        std::snprintf(buf, sizeof buf, "%11.1e", r.resid);
        std::printf("%s%s%s\n", pad(r.name, 40).c_str(), mid.c_str(), buf);
    }
}

const double TOL = 1e-10;
const int MAX_IT = 20000;

template <class Solver, class M>
RunInfo iterSolve(const M& A, const VectorXd& b, int restart = 0, int maxIt = MAX_IT)
{
    Solver s;
    if constexpr (requires { s.set_restart(1); })
        if (restart > 0)
            s.set_restart(restart);
    s.setTolerance(TOL);
    s.setMaxIterations(maxIt);
    s.compute(A);
    RunInfo r;
    r.x = s.solve(b);
    r.iters = (int)s.iterations();
    r.ok = s.info() == Success;
    return r;
}

template <class Solver, class M>
RunInfo directSolve(const M& A, const VectorXd& b)
{
    Solver s(A);
    RunInfo r;
    r.x = s.solve(b);
    if constexpr (requires { s.info(); }) r.ok = s.info() == Success;
    return r;
}

RunInfo sparseLU(const CSR& A, const VectorXd& b)
{
    CSC Acsc = A;
    return directSolve<SparseLU<CSC>>(Acsc, b);
}

using Diag = DiagonalPreconditioner<double>;
using ILUT = IncompleteLUT<double>;
using IC = IncompleteCholesky<double>;

void runSmall(const char* title, const Problem& p, int nThreads)
{
    const CSR& A = p.A;
    DMat Ad = DMat(A);
    const VectorXd& b = p.b;
    const int reps = 3;
    std::vector<Row> rows;
    rows.push_back(bench("Dense  PartialPivLU (общий)", Ad, p, [&] { return directSolve<PartialPivLU<DMat>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Dense  HouseholderQR (общий)", Ad, p, [&] { return directSolve<HouseholderQR<DMat>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Dense  LLT  (Холецкий, только SPD)", Ad, p, [&] { return directSolve<LLT<DMat>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Dense  LDLT (симметричная)", Ad, p, [&] { return directSolve<LDLT<DMat>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Sparse SparseLU (общий)", A, p, [&] { return sparseLU(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse SimplicialLLT (только SPD)", A, p, [&] { return directSolve<SimplicialLLT<CSR>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse SimplicialLDLT (симметричная)", A, p, [&] { return directSolve<SimplicialLDLT<CSR>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse CG (только SPD)", A, p, [&] { return iterSolve<ConjugateGradient<CSR, Lower | Upper>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse CG + IncompleteCholesky", A, p, [&] { return iterSolve<ConjugateGradient<CSR, Lower | Upper, IC>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse BiCGSTAB", A, p, [&] { return iterSolve<BiCGSTAB<CSR>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse BiCGSTAB + ILUT", A, p, [&] { return iterSolve<BiCGSTAB<CSR, ILUT>>(A, b); }, nThreads, reps));
    rows.push_back(bench("Sparse GMRES(30)", A, p, [&] { return iterSolve<GMRES<CSR, Diag>>(A, b, 30); }, nThreads, reps));
    rows.push_back(bench("Sparse GMRES(30) + ILUT", A, p, [&] { return iterSolve<GMRES<CSR, ILUT>>(A, b, 30); }, nThreads, reps));
    rows.push_back(bench("Dense  CG", Ad, p, [&] { return iterSolve<ConjugateGradient<DMat, Lower | Upper>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Dense  BiCGSTAB", Ad, p, [&] { return iterSolve<BiCGSTAB<DMat>>(Ad, b); }, nThreads, reps));
    rows.push_back(bench("Dense  GMRES(30)", Ad, p, [&] { return iterSolve<GMRES<DMat>>(Ad, b, 30); }, nThreads, reps));
    printTable(title, rows, nThreads);
}

void runLarge(const char* title, const Problem& p, int nThreads)
{
    const CSR& A = p.A;
    const VectorXd& b = p.b;
    const int reps = 1;
    std::vector<Row> rows;
    rows.push_back(bench("SparseLU (общий)", A, p, [&] { return sparseLU(A, b); }, nThreads, reps));
    rows.push_back(bench("SimplicialLDLT (симметричная)", A, p, [&] { return directSolve<SimplicialLDLT<CSR>>(A, b); }, nThreads, reps));
    rows.push_back(bench("CG (только SPD)", A, p, [&] { return iterSolve<ConjugateGradient<CSR, Lower | Upper>>(A, b); }, nThreads, reps));
    rows.push_back(bench("CG + IncompleteCholesky", A, p, [&] { return iterSolve<ConjugateGradient<CSR, Lower | Upper, IC>>(A, b); }, nThreads, reps));
    rows.push_back(bench("BiCGSTAB", A, p, [&] { return iterSolve<BiCGSTAB<CSR>>(A, b); }, nThreads, reps));
    rows.push_back(bench("BiCGSTAB + ILUT", A, p, [&] { return iterSolve<BiCGSTAB<CSR, ILUT>>(A, b); }, nThreads, reps));
    rows.push_back(bench("GMRES(30), макс. 2000 итер.", A, p, [&] { return iterSolve<GMRES<CSR, Diag>>(A, b, 30, 2000); }, nThreads, reps));
    rows.push_back(bench("GMRES(30) + ILUT", A, p, [&] { return iterSolve<GMRES<CSR, ILUT>>(A, b, 30); }, nThreads, reps));
    printTable(title, rows, nThreads);
}

int main(int argc, char** argv)
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    int nSmall = argc > 1 ? std::atoi(argv[1]) : 55;
    int nLarge = argc > 2 ? std::atoi(argv[2]) : 300;
    int nThreads = argc > 3 ? std::atoi(argv[3]) : omp_get_max_threads();

    const double kSPD = PI;
    const double kIndef = 8.0;

    std::printf("OpenMP потоков доступно: %d, используется: %d\n", omp_get_max_threads(), nThreads);
    std::printf("Уравнение Гельмгольца Δu + k²u = 0, u = sin(k(x·cos30° + y·sin30°))\n");


    // одна и та же СЛАУ: плотные vs разреженные решатели
    {
        std::printf("\n================ N = %d (сетка %dx%d) ================\n",
            nSmall * nSmall, nSmall, nSmall);
        Problem pS = makeHelmholtz(nSmall, kSPD);
        std::printf("Плотная матрица: %.1f МБ, CSR: nnz = %ld, %.3f МБ (values + col_idx + row_ptr)\n",
            double(pS.A.rows()) * pS.A.cols() * 8 / 1e6, (long)pS.A.nonZeros(), (pS.A.nonZeros() * 12.0 + (pS.A.rows() + 1) * 4.0) / 1e6);
        runSmall(" k = π: симметричная положительно определённая", pS, nThreads);

        Problem pI = makeHelmholtz(nSmall, kIndef);
        runSmall(" k = 8: симметричная знаконеопределённая", pI, nThreads);
    }

    // большая разреженная СЛАУ (плотная не поместится в память)
    {
        const double N = double(nLarge) * nLarge;
        std::printf("\n================ N = %.0f (сетка %dx%d) ================\n",
            N, nLarge, nLarge);
        std::printf("Плотная матрица заняла бы %.1f ГБ -> плотные методы невозможны\n", N * N * 8 / 1e9);
        runLarge(" k = π: симметричная положительно определённая", makeHelmholtz(nLarge, kSPD), nThreads);
        runLarge(" k = 8: симметричная знаконеопределённая", makeHelmholtz(nLarge, kIndef), nThreads);
    }

    //пакет независимых СЛАУ
    // Гельмгольц с разными волновыми числами решаем одновременно
    // внутри потока Eigen работает однопоточно, чтобы не было вложенного параллелизма
    {
        const int n = nSmall * 2, K = 4 * nThreads;
        std::printf("\n================ %d независимых СЛАУ N = %d ================\n",
            K, n * n);
        std::vector<Problem> probs(K);
        for (int i = 0; i < K; ++i) probs[i] = makeHelmholtz(n, kSPD * (i + 1) / K);   // k ∈ (0, π]
        std::vector<int> iters(K);

        auto runBatch = [&](int th)
            {
                Eigen::setNbThreads(1);
                auto s = Clock::now();
#pragma omp parallel for num_threads(th) schedule(dynamic)
                for (int i = 0; i < K; ++i) {
                    BiCGSTAB<CSR, ILUT> solver;
                    solver.setTolerance(TOL);
                    solver.compute(probs[i].A);
                    VectorXd x = solver.solve(probs[i].b);
                    iters[i] = (int)solver.iterations();
                }
                return std::chrono::duration<double>(Clock::now() - s).count();
            };
        double t1 = runBatch(1), tN = runBatch(nThreads);
        std::printf("BiCGSTAB+ILUT, %d систем: 1 поток %.3f с, %d потоков %.3f с, ускорение %.2fx (эффективность %.0f%%)\n",
            K, t1, nThreads, tN, t1 / tN, 100.0 * t1 / tN / nThreads);
    }
    return 0;
}