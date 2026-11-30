// rebco_ai's in-process binding of Project-Rat's MLFMM: the far field of linalg.mlfmm (MLFMM_FARFIELD.md, D34
// point 4). It replaces the pipe to rat_bench's serve mode. Our own code against RAT's public API (MIT): it links
// rat-common and rat-mlfmm and copies none of their code.
//
//   Far(T (M, 3), R (n_img, 3, 3), t (n_img, 3), w (n_img,), gpu, num_exp, num_refine, large_ilist, factor)
//   Far.apply(q (M, 3), out (M, 3))      out_i = factor * sum_m sum_j w_m q_j / |T_i - (R_m T_j + t_m)| / ...
//
// The sources are the n_img copies of the targets T, R_m T_j + t_m, made here once (image m, point j at column
// m M + j); per product each copy carries w_m q_j, filled here from q alone. Python hands over q (M x 3) and gets
// M x 3 back, both float64 numpy arrays read and written in place: nothing of size n_img x M crosses into Python.
// The point kernel is that of rat_bench.cpp: RAT's point-current elements with the van Lanen kernel off, I dR = the
// vector, length 1e-6 m, softening 1e-9 m; RAT drops pairs closer than 1e-6 m (the caller scales past that, F2).
// out = factor * A, factor = scale / 1e-7 (A in RAT's units, mu0 / 4 pi = 1e-7).
//
// Built twice, against RAT's fp32 and fp64 device builds (module _rebco_rat_fp32 / _rebco_rat_fp64); the two RAT
// libraries share a soname, so a process can load only one of them (linalg.mlfmm checks this).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <armadillo>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rat/common/log.hh"
#include "rat/mlfmm/currentsources.hh"
#include "rat/mlfmm/mgntargets.hh"
#include "rat/mlfmm/mlfmm.hh"
#include "rat/mlfmm/settings.hh"

namespace nb = nanobind;
using rat::fltp;

using Pts = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Rot = nb::ndarray<const double, nb::shape<-1, 3, 3>, nb::c_contig, nb::device::cpu>;
using Vec = nb::ndarray<const double, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Out = nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// f(lo, hi) over [0, n) in nthreads contiguous chunks
template <class F>
static void chunks(size_t n, unsigned nthreads, F f) {
	nthreads = std::max(1u, std::min<unsigned>(nthreads, (unsigned)((n + 65535) / 65536)));
	if (nthreads == 1) {
		f(size_t(0), n);
		return;
	}
	std::vector<std::thread> th;
	const size_t step = (n + nthreads - 1) / nthreads;
	for (unsigned c = 0; c < nthreads; c++) {
		const size_t lo = c * step, hi = std::min(n, lo + step);
		if (lo < hi) th.emplace_back(f, lo, hi);
	}
	for (auto &t : th) t.join();
}

class Far {
	static constexpr fltp ell = 1e-6;
	size_t M_, nimg_;
	std::vector<double> w_;
	double factor_;
	unsigned nthreads_;
	arma::Mat<fltp> dRs_;
	arma::Row<fltp> Is_;
	rat::fmm::ShCurrentSourcesPr src_;
	rat::fmm::ShMgnTargetsPr tar_;
	rat::fmm::ShMlfmmPr mlfmm_;
	rat::cmn::ShLogPr lg_;
	double t_setup_ = 0.0, t_fill_ = 0.0, t_rat_ = 0.0, t_out_ = 0.0;
	long long nprod_ = 0;

   public:
	Far(Pts T, Rot R, Pts t, Vec w, bool gpu, int num_exp, double num_refine, int large_ilist, double factor, int threads)
	    : M_(T.shape(0)), nimg_(R.shape(0)), factor_(factor) {
		if (t.shape(0) != nimg_ || w.shape(0) != nimg_ || nimg_ == 0) throw std::invalid_argument("rat_ext: R, t and w must have one entry per image");
		if (M_ == 0) throw std::invalid_argument("rat_ext: no points");
		const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
		nthreads_ = threads > 0 ? std::min<unsigned>(threads, hw) : hw;
		w_.assign(w.data(), w.data() + nimg_);
		const double t0 = now();
		const size_t ns = nimg_ * M_;
		const double *pT = T.data(), *pR = R.data(), *pt = t.data();
		arma::Mat<fltp> Rs(3, ns), Rt(3, M_);
		dRs_.set_size(3, ns);
		Is_.set_size(ns);
		arma::Row<fltp> eps(ns);
		chunks(ns, nthreads_, [&](size_t lo, size_t hi) {
			for (size_t c = lo; c < hi; c++) {
				const size_t m = c / M_, j = c % M_;
				const double *Rm = pR + 9 * m, *x = pT + 3 * j;
				for (int k = 0; k < 3; k++) Rs(k, c) = Rm[3 * k] * x[0] + Rm[3 * k + 1] * x[1] + Rm[3 * k + 2] * x[2] + pt[3 * m + k];
				dRs_(0, c) = 0.0;
				dRs_(1, c) = 0.0;
				dRs_(2, c) = ell;
				Is_(c) = 1.0;
				eps(c) = 1e-9;
			}
		});
		for (size_t i = 0; i < M_; i++)
			for (int k = 0; k < 3; k++) Rt(k, i) = pT[3 * i + k];
		{
			nb::gil_scoped_release nogil;
			src_ = rat::fmm::CurrentSources::create(Rs, dRs_, Is_, eps);
			src_->set_van_Lanen(false);
			tar_ = rat::fmm::MgnTargets::create(Rt);
			tar_->set_field_request('A');
			mlfmm_ = rat::fmm::Mlfmm::create(src_, tar_);
			auto st = mlfmm_->settings();
			st->set_allow_subdivision(false);
			st->set_fmm_enable_gpu(gpu);
			st->set_so2ta_enable_gpu(gpu);
			if (gpu) st->set_gpu_device(0);
			st->set_num_exp(num_exp);
			st->set_num_refine(num_refine);
			if (large_ilist >= 0) st->set_large_ilist(large_ilist == 1);
			lg_ = rat::cmn::NullLog::create();
			mlfmm_->setup(lg_);
		}
		t_setup_ = now() - t0;
	}

	void apply(Pts q, Out out) {
		if (q.shape(0) != M_ || out.shape(0) != M_) throw std::invalid_argument("rat_ext: q and out must be (M, 3)");
		const double t0 = now();
		const double *pq = q.data();
		{
			nb::gil_scoped_release nogil;
			chunks(nimg_ * M_, nthreads_, [&](size_t lo, size_t hi) {
				for (size_t c = lo; c < hi; c++) {
					const size_t m = c / M_, j = c % M_;
					const double w = w_[m], v0 = w * pq[3 * j], v1 = w * pq[3 * j + 1], v2 = w * pq[3 * j + 2];
					const double a = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
					if (a > 0) {
						dRs_(0, c) = ell * v0 / a;
						dRs_(1, c) = ell * v1 / a;
						dRs_(2, c) = ell * v2 / a;
					} else {
						dRs_(0, c) = 0.0;
						dRs_(1, c) = 0.0;
						dRs_(2, c) = ell;
					}
					Is_(c) = a / ell;
				}
			});
			const double t1 = now();
			src_->set_direction(dRs_);
			src_->set_currents(Is_);
			mlfmm_->calculate(lg_);
			const arma::Mat<fltp> A = tar_->get_field('A');
			const double t2 = now();
			double *po = out.data();
			for (size_t i = 0; i < M_; i++)
				for (int k = 0; k < 3; k++) po[3 * i + k] = factor_ * A(k, i);
			t_fill_ += t1 - t0;
			t_rat_ += t2 - t1;
			t_out_ += now() - t2;
		}
		nprod_++;
	}

	nb::dict stats() const {
		nb::dict d;
		d["setup_s"] = t_setup_;
		d["products"] = nprod_;
		const double n = nprod_ > 0 ? (double)nprod_ : 1.0;
		d["fill_s"] = t_fill_ / n;
		d["rat_product_s"] = t_rat_ / n;
		d["out_s"] = t_out_ / n;
		d["sources"] = (long long)(nimg_ * M_);
		d["targets"] = (long long)M_;
		d["threads"] = (int)nthreads_;
		return d;
	}
};

#define RAT_EXT_STR2(x) #x
#define RAT_EXT_STR(x) RAT_EXT_STR2(x)
#define RAT_EXT_MODULE(name, m) NB_MODULE(name, m)

RAT_EXT_MODULE(RAT_EXT_NAME, m) {
	m.doc() = "Project-Rat's MLFMM in process, for rebco_ai.linalg.mlfmm (ext/rat, D34 point 4)";
	m.attr("precision") = RAT_EXT_STR(RAT_EXT_PREC);
	m.attr("sizeof_fltp") = (int)sizeof(fltp);
	nb::class_<Far>(m, "Far")
	    .def(nb::init<Pts, Rot, Pts, Vec, bool, int, double, int, double, int>(), nb::arg("T"), nb::arg("R"), nb::arg("t"), nb::arg("w"), nb::arg("gpu"),
	         nb::arg("num_exp"), nb::arg("num_refine") = 64.0, nb::arg("large_ilist") = 0, nb::arg("factor") = 1e7, nb::arg("threads") = 0)
	    .def("apply", &Far::apply, nb::arg("q"), nb::arg("out"))
	    .def("stats", &Far::stats);
}
