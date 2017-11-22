//
//  Rinterface.cpp
//  fastplasso
//
//  Created by David Kepplinger on 2016-02-03.
//  Copyright © 2016 David Kepplinger. All rights reserved.
//
#include "config.h"
#include <RcppArmadillo.h>

#include <stdexcept>
#include "Rinterface.hpp"

#include "Options.hpp"
#include "LassoEstimator.hpp"

using namespace Rcpp;
using namespace arma;


static const double DEFAULT_EPS = 1e-12;
static const bool DEFAULT_USE_GRAM = true;


static inline Options listToOptions(SEXP list);
static inline void getMatDims(SEXP matrix, int* nrows, int* ncols);

/**
 * .C entry point definitions for R
 */
static const R_CallMethodDef exportedCallMethods[] = {
    {"C_fastplasso", (DL_FUNC) &C_fastplasso, 6},
    {NULL, NULL, 0}
};


void R_init_fastplasso(DllInfo *dll)
{
    R_registerRoutines(dll, NULL, exportedCallMethods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}

/***************************************************************************************************
 *
 * Elasitc Net with unweighted observations
 *
 **************************************************************************************************/
RcppExport SEXP C_fastplasso(
    SEXP Rx,
    SEXP Ry,
    SEXP Rintercept,
    SEXP Rkeep,
    SEXP Rlambda,
    SEXP Roptions
)
{
    int nobs, nvar;
    const R_len_t nkeep = Rf_length(Rkeep);
    const R_len_t nlambda = Rf_length(Rlambda);
    getMatDims(Rx, &nobs, &nvar);

    const mat x(REAL(Rx), nobs, nvar, false, true);
    const vec y(REAL(Ry), nobs, false, true);
    const std::vector<uword> keep(INTEGER(Rkeep), INTEGER(Rkeep) + nkeep);
    const std::vector<double> lambda_seq(REAL(Rlambda), REAL(Rlambda) + nlambda);
    const Options opts = listToOptions(Roptions);
    List retList;
    const bool estimate_intercept = (bool) *INTEGER(Rintercept);

    BEGIN_RCPP

    LassoEstimator est(x, y, estimate_intercept, opts.get("eps", DEFAULT_EPS), opts.get("use_gram", DEFAULT_USE_GRAM));
    est.compute_full_path(keep, lambda_seq);

    retList = List::create(
        Named("lasso_coefficients") = est.get_lasso_estimates(),
        Named("plasso_coefficients") = est.get_postlasso_estimates(),
        Named("lambda_seq") = est.get_lambda_seq()
    );

    VOID_END_RCPP

    return wrap(retList);
}

static inline Options listToOptions(SEXP Rlist)
{
    const List values = List(Rlist);
    const List names = values.attr("names");

    Options opts;
    List::const_iterator valuesIt = values.begin();
    List::const_iterator namesIt = names.begin();
    for (; valuesIt != values.end(); ++valuesIt, ++namesIt) {
        switch (TYPEOF(*valuesIt)) {
        case INTSXP:
            opts.set(as<std::string>(*namesIt), as<int>(*valuesIt));
            break;
        case REALSXP:
            opts.set(as<std::string>(*namesIt), as<double>(*valuesIt));
            break;
        case LGLSXP:
            opts.set(as<std::string>(*namesIt), as<bool>(*valuesIt));
            break;
        default:
            break;
        }
    }

    return opts;
}

static inline void getMatDims(SEXP matrix, int* nrows, int* ncols)
{
    SEXP Rdims;
    int* dims;
    PROTECT(Rdims = Rf_getAttrib(matrix, R_DimSymbol));
    dims = INTEGER(Rdims);
    *nrows = dims[0];
    *ncols = dims[1];
    UNPROTECT(1);
}
