// Project-Rat's MLFMM on the same N point sources and targets as PointHMatrix: the benchmark's RAT side.
//
//   rat_bench IN OUT cpu|gpu NUM_EXP NUM_REFINE REPS [LARGE_ILIST -1|0|1] [VERBOSE 0|1] [FIELD A|B]
//   rat_bench IN OUT direct 0 0 0 -1 0 [FIELD A|B]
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
