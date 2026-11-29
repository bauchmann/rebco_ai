// Project-Rat's MLFMM on the same N point sources and targets as PointHMatrix: the benchmark's RAT side.
//
//   rat_bench IN OUT cpu|gpu NUM_EXP NUM_REFINE REPS [LARGE_ILIST -1|0|1] [VERBOSE 0|1] [FIELD A|B]
//   rat_bench IN OUT direct 0 0 0 -1 0 [FIELD A|B]
//   rat_bench - - serve-cpu|serve-gpu NUM_EXP NUM_REFINE 0 LARGE_ILIST 0 [FIELD A|B]
//
// serve-*: a persistent far-field operator for linalg.mlfmm (MLFMM_FARFIELD.md, a prototype). On stdin, binary:
// int64 ns, int64 nt, Xs (ns x 3), Xt (nt x 3); the tree is set up once and an int64 0 is written to stdout. Then
// per product: int64 1, Q (ns x 3) -> nt x 3 doubles on stdout, sum_j Q_j / |x_i - y_j| (pairs within RAT's 1 um
// mask dropped); int64 0 ends it. Timings on stderr.
//
// IN: int64 n, then X (n x 3, C order, metres), then Q (n x 3, C order). OUT: the field, n x 3 doubles, as
// sum_{j != i} Q_j / |x_i - x_j| (RAT's 'A' divided by mu0 / 4 pi, so that it is the H-matrix's product).
// FIELD B: the Biot-Savart field instead, sum_{j != i} Q_j x (x_i - x_j) / |x_i - x_j|^3 (RAT's 'B' divided by
// mu0 / 4 pi): what em3d.field.SheetField's tree computes for Kc(B), sources and targets the same points.
// Prints one line of JSON: set-up, first product, mean of REPS products after set_currents, peak RSS.
//
// The sources are RAT's point-current elements (CurrentSources with the van Lanen kernel off: A = 1e-7 I dR /
// rho, Savart::calc_I2A_s), Is dRs = Q, the element length 1e-6 m and the softening 1e-9 m, which RAT clamps to
// 1e-6 m. Its point kernel drops pairs closer than 1e-6 m: the point sets of the benchmark keep a minimum
// spacing of tens of micrometres, so it drops exactly i = j, as PointHMatrix does.
//
// Written for this benchmark against RAT's public API (MIT); it links RAT and copies none of its code.

#include <armadillo>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

#include "rat/common/log.hh"
#include "rat/mlfmm/currentsources.hh"
#include "rat/mlfmm/mgntargets.hh"
#include "rat/mlfmm/mlfmm.hh"
#include "rat/mlfmm/settings.hh"

using rat::fltp;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double peak_rss_mb() {
	struct rusage ru;
	getrusage(RUSAGE_SELF, &ru);
	return ru.ru_maxrss / 1024.0;  // kB on Linux
}

static int serve(const bool gpu, const int num_exp, const double num_refine, const int large_ilist, const char field) {
	// the protocol gets its own descriptor; anything RAT or CUDA prints to stdout goes to stderr instead
	FILE *out = fdopen(dup(1), "wb");
	dup2(2, 1);
	long long hdr[2];
	if (std::fread(hdr, 8, 2, stdin) != 2) return 2;
	const long long ns = hdr[0], nt = hdr[1];
	std::vector<double> Xs(3 * ns), Xt(3 * nt), Q(3 * ns), Y(3 * nt);
	if (std::fread(Xs.data(), 8, 3 * ns, stdin) != (size_t)(3 * ns) || std::fread(Xt.data(), 8, 3 * nt, stdin) != (size_t)(3 * nt)) return 2;
	const fltp ell = 1e-6;
	arma::Mat<fltp> Rs(3, ns), dRs(3, ns), Rt(3, nt);
	arma::Row<fltp> Is(ns), eps(ns);
	for (long long j = 0; j < ns; j++) {
		for (int k = 0; k < 3; k++) Rs(k, j) = Xs[3 * j + k];
		dRs(0, j) = 0.0; dRs(1, j) = 0.0; dRs(2, j) = ell;
		Is(j) = 1.0;
		eps(j) = 1e-9;
	}
	for (long long i = 0; i < nt; i++)
		for (int k = 0; k < 3; k++) Rt(k, i) = Xt[3 * i + k];
	const double t0 = now();
	auto src = rat::fmm::CurrentSources::create(Rs, dRs, Is, eps);
	src->set_van_Lanen(false);
	auto tar = rat::fmm::MgnTargets::create(Rt);
	tar->set_field_request(field);
	auto mlfmm = rat::fmm::Mlfmm::create(src, tar);
	auto st = mlfmm->settings();
	st->set_allow_subdivision(false);
	st->set_fmm_enable_gpu(gpu);
	st->set_so2ta_enable_gpu(gpu);
	if (gpu) st->set_gpu_device(0);
	st->set_num_exp(num_exp);
	st->set_num_refine(num_refine);
	if (large_ilist >= 0) st->set_large_ilist(large_ilist == 1);
	rat::cmn::ShLogPr lg = rat::cmn::NullLog::create();
	try {
		mlfmm->setup(lg);
	} catch (const std::exception &e) {
		std::fprintf(stderr, "{\"error\": \"%s\"}\n", e.what());
		return 1;
	}
	std::fprintf(stderr, "{\"serve_setup_s\": %.6f, \"ns\": %lld, \"nt\": %lld}\n", now() - t0, ns, nt);
	long long ok = 0;
	std::fwrite(&ok, 8, 1, out);
	std::fflush(out);
	long long cmd, nprod = 0;
	double tsum = 0.0;
	while (std::fread(&cmd, 8, 1, stdin) == 1 && cmd == 1) {
		if (std::fread(Q.data(), 8, 3 * ns, stdin) != (size_t)(3 * ns)) return 2;
		const double t1 = now();
		for (long long j = 0; j < ns; j++) {
			double q = 0.0;
			for (int k = 0; k < 3; k++) q += Q[3 * j + k] * Q[3 * j + k];
			q = std::sqrt(q);
			for (int k = 0; k < 3; k++) dRs(k, j) = q > 0 ? ell * Q[3 * j + k] / q : (k == 2 ? ell : 0.0);
			Is(j) = q / ell;
		}
		src->set_direction(dRs);
		src->set_currents(Is);
		try {
			mlfmm->calculate(lg);
		} catch (const std::exception &e) {
			std::fprintf(stderr, "{\"error\": \"%s\"}\n", e.what());
			return 1;
		}
		const arma::Mat<fltp> A = tar->get_field(field);
		for (long long i = 0; i < nt; i++)
			for (int k = 0; k < 3; k++) Y[3 * i + k] = A(k, i) / 1e-7;
		tsum += now() - t1;
		nprod++;
		std::fwrite(Y.data(), 8, 3 * nt, out);
		std::fflush(out);
	}
	std::fprintf(stderr, "{\"serve_products\": %lld, \"serve_product_s\": %.6f, \"peak_rss_mb\": %.1f}\n", nprod, nprod ? tsum / nprod : 0.0, peak_rss_mb());
	return 0;
}

int main(int argc, char **argv) {
	if (argc < 4) {
		std::fprintf(stderr, "usage: rat_bench IN OUT cpu|gpu|direct [NUM_EXP NUM_REFINE REPS LARGE_ILIST VERBOSE]\n");
		return 2;
	}
	const std::string in = argv[1], out = argv[2], mode = argv[3];
	const int num_exp = argc > 4 ? std::atoi(argv[4]) : 5;
	const double num_refine = argc > 5 ? std::atof(argv[5]) : 64.0;
	const int reps = argc > 6 ? std::atoi(argv[6]) : 5;
	const int large_ilist = argc > 7 ? std::atoi(argv[7]) : -1;
	const int verbose = argc > 8 ? std::atoi(argv[8]) : 0;
	const char field = argc > 9 ? argv[9][0] : 'A';
	if (mode == "serve-cpu" || mode == "serve-gpu") return serve(mode == "serve-gpu", num_exp, num_refine, large_ilist, field);

	std::ifstream f(in, std::ios::binary);
	long long n = 0;
	f.read(reinterpret_cast<char *>(&n), sizeof(n));
	std::vector<double> X(3 * n), Q(3 * n);
	f.read(reinterpret_cast<char *>(X.data()), 8 * 3 * n);
	f.read(reinterpret_cast<char *>(Q.data()), 8 * 3 * n);
	if (!f) {
		std::fprintf(stderr, "could not read %s\n", in.c_str());
		return 2;
	}

	const fltp ell = 1e-6;
	arma::Mat<fltp> Rs(3, n), dRs(3, n);
	arma::Row<fltp> Is(n), eps(n);
	for (long long j = 0; j < n; j++) {
		double q = 0.0;
		for (int k = 0; k < 3; k++) {
			Rs(k, j) = X[3 * j + k];
			q += Q[3 * j + k] * Q[3 * j + k];
		}
		q = std::sqrt(q);
		for (int k = 0; k < 3; k++) dRs(k, j) = q > 0 ? ell * Q[3 * j + k] / q : (k == 2 ? ell : 0.0);
		Is(j) = q / ell;
		eps(j) = 1e-9;
	}

	const double t0 = now();
	auto src = rat::fmm::CurrentSources::create(Rs, dRs, Is, eps);
	src->set_van_Lanen(false);
	auto tar = rat::fmm::MgnTargets::create(Rs);
	tar->set_field_request(field);
	auto mlfmm = rat::fmm::Mlfmm::create(src, tar);
	auto st = mlfmm->settings();
	const bool gpu = mode == "gpu";
	st->set_allow_subdivision(false);
	st->set_fmm_enable_gpu(gpu);
	st->set_so2ta_enable_gpu(gpu);
	if (gpu) st->set_gpu_device(0);
	rat::cmn::ShLogPr lg;
	if (verbose)
		lg = rat::cmn::Log::create();
	else
		lg = rat::cmn::NullLog::create();

	double t_setup = 0.0, t_first = 0.0, t_rep = 0.0;
	try {
		if (mode == "direct") {
			mlfmm->calculate_direct(lg);
			t_first = now() - t0;
		} else {
			st->set_num_exp(num_exp);
			st->set_num_refine(num_refine);
			if (large_ilist >= 0) st->set_large_ilist(large_ilist == 1);
			mlfmm->setup(lg);
			t_setup = now() - t0;
			const double t1 = now();
			mlfmm->calculate(lg);
			t_first = now() - t1;
			const double t2 = now();
			for (int r = 0; r < reps; r++) {
				src->set_currents(Is);  // what a solver does before each product
				mlfmm->calculate();
			}
			t_rep = reps > 0 ? (now() - t2) / reps : 0.0;
		}
	} catch (const std::exception &e) {
		std::printf("{\"error\": \"%s\"}\n", e.what());
		return 1;
	}

	const arma::Mat<fltp> A = tar->get_field(field);
	std::vector<double> Y(3 * n);
	for (long long i = 0; i < n; i++)
		for (int k = 0; k < 3; k++) Y[3 * i + k] = A(k, i) / 1e-7;
	std::ofstream g(out, std::ios::binary);
	g.write(reinterpret_cast<const char *>(Y.data()), 8 * 3 * n);

	std::printf("{\"mode\": \"%s\", \"field\": \"%c\", \"n\": %lld, \"num_exp\": %d, \"num_refine\": %g, \"large_ilist\": %d, \"setup_s\": %.6f, "
	            "\"first_s\": %.6f, \"product_s\": %.6f, \"reps\": %d, \"peak_rss_mb\": %.1f, \"sizeof_fltp\": %d}\n",
	            mode.c_str(), field, n, num_exp, num_refine, large_ilist, t_setup, t_first, t_rep, reps, peak_rss_mb(), (int)sizeof(fltp));
	return 0;
}
