//
//  Rinterface.cpp
//  fastplasso
//
//  Created by David Kepplinger on 2016-02-03.
//  Copyright © 2016 David Kepplinger. All rights reserved.
//
#include <stdexcept>
#include <memory>
#include <forward_list>
#include <R_ext/Rdynload.h>

#include "./config.h"
#include "./nsoptim.h"

using namespace nsoptim;
using namespace arma;
using Coefficients = nsoptim::RegressionCoefficients<arma::sp_vec>;
using CoefsPtrList = std::forward_list< std::unique_ptr<Coefficients> >;

extern "C" void R_init_fastplasso(DllInfo *dll);

namespace {
/**
 *
 *
 * @param x         numeric The transpose of the numeric X matrix (size `nvar` x `nobs`)
 * @param y         numeric The numeric y vector (size `nobs`)
 * @param intercept bool Should an intercept be included?
 * @param keep      integer What steps (nr. of active predictors) to keep. If empty (length=0), keep all steps.
 * @param lambda    numeric What steps (in terms of the regularizatin parameter lambda) to keep,
 *                          additionally to the ones kept for `keep`. If empty, no additional
 *                          steps are retained.
 *
 * @return List Returns a list with two elements:
 *      lasso: list of coefficients with lasso estimates
 *      plasso: list of coefficients with plasso estimates
 */
SEXP C_fastplasso(SEXP x, SEXP y, SEXP intercept, SEXP keep, SEXP lambda);

struct MatrixDimensions {
  int n_rows;
  int n_cols;
};

MatrixDimensions GetMatrixDimensions(SEXP matrix) noexcept;
std::unique_ptr<const PredictorResponseData> MakePredictorResponseData(SEXP x, SEXP y);
std::unique_ptr<const vec> MakeVectorView(SEXP numeric_vector) noexcept;
std::unique_ptr<const uvec> MakeIntegerVectorView(SEXP integer_vector) noexcept;

template<typename InputIterator>
SEXP WrapList(const CoefsPtrList& list, const std::string& other_slot, InputIterator other) noexcept;
SEXP WrapList(const CoefsPtrList& list) noexcept;

template <typename T>
SEXP WrapSparseVector(const arma::SpCol<T>& svec);

const R_CallMethodDef exportedCallMethods[] = {
  {"C_fastplasso", (DL_FUNC) &C_fastplasso, 5},
  {NULL, NULL, 0}
};
}  // namespace


extern "C" void R_init_fastplasso(DllInfo *dll) {
  R_registerRoutines(dll, NULL, exportedCallMethods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}


namespace {
SEXP C_fastplasso(SEXP x, SEXP y, SEXP intercept, SEXP Rkeep, SEXP Rlambda) {
  LsRegressionLoss loss(MakePredictorResponseData(x, y), Rcpp::as<bool>(intercept));
  auto nkeep_vec = MakeIntegerVectorView(Rkeep);
  auto lambda_vec = MakeVectorView(Rlambda);
  Rcpp::List ret_list;

  BEGIN_RCPP

  AugmentedLarsOptimizer optimizer(loss);
  CoefsPtrList keep_coefs;
  CoefsPtrList lambda_coefs;
  std::forward_list<double> lambda_coefs_lambda_seq;

  const auto nkeep_end = nkeep_vec->end();
  const auto lambda_end = lambda_vec->end();
  auto nkeep_it = nkeep_vec->begin();
  auto lambda_it = lambda_vec->begin();

  const arma::uword max_nkeep = std::max(loss.data().n_pred(), loss.data().n_obs()) + 1;
  while (nkeep_it != nkeep_end || lambda_it != lambda_end) {
    const arma::uword next_nkeep = (nkeep_it != nkeep_end) ? *nkeep_it : max_nkeep;
    const double next_lambda = (lambda_it != lambda_end) ? *lambda_it : 0;
    auto optim = optimizer.Optimize(next_lambda, next_nkeep);

    if (optim.interpolated_coefs) {
      // the lambda threshold is reached
      lambda_coefs.push_front(std::move(optim.interpolated_coefs));
      lambda_coefs_lambda_seq.push_front(optim.lambda);
      if (lambda_it != lambda_end) {
        ++lambda_it;
      }
    }

    if (optim.coefs) {
      // the nkeep threshold is reached
      keep_coefs.push_front(std::move(optim.coefs));
    }
    if (optim.nnz >= next_nkeep && nkeep_it != nkeep_end) {
      ++nkeep_it;
    }
  }

  ret_list = Rcpp::List::create(Rcpp::Named("lasso") = WrapList(lambda_coefs, "lambda",
                                                                lambda_coefs_lambda_seq.begin()),
                                Rcpp::Named("plasso") = WrapList(keep_coefs));

  VOID_END_RCPP

  return Rcpp::wrap(ret_list);
}

MatrixDimensions GetMatrixDimensions(SEXP matrix) noexcept {
  SEXP r_dims;
  PROTECT(r_dims = Rf_getAttrib(matrix, R_DimSymbol));
  int const * const dims = INTEGER(r_dims);
  MatrixDimensions mat_dims {dims[0], dims[1]};
  UNPROTECT(1);
  return mat_dims;
}

std::unique_ptr<const PredictorResponseData> MakePredictorResponseData(SEXP x, SEXP y) {
  const int nobs_y = Rf_length(y);
  const MatrixDimensions x_dims = GetMatrixDimensions(x);

  // Check that x and y have the same nr. of observations
  if (nobs_y != x_dims.n_rows) {
    throw std::invalid_argument("y and x have differing number of observations");
  }

  // Check that x and y have the required data type
  if (TYPEOF(x) != REALSXP || TYPEOF(y) != REALSXP) {
    throw std::invalid_argument("y and x must be numeric");
  }

  return std::unique_ptr<const PredictorResponseData>(
    new PredictorResponseData(mat(REAL(x), x_dims.n_rows, x_dims.n_cols, false, true),
                              vec(REAL(y), nobs_y, false, true)));
}

std::unique_ptr<const vec> MakeVectorView(SEXP numeric_vector) noexcept {
  if (TYPEOF(numeric_vector) != REALSXP) {
    return std::unique_ptr<const vec>(new vec());
  }
  return std::unique_ptr<const vec>(new vec(REAL(numeric_vector), Rf_length(numeric_vector), false, true));
}

std::unique_ptr<const uvec> MakeIntegerVectorView(SEXP int_vector) noexcept {
  if (TYPEOF(int_vector) != INTSXP) {
    return std::unique_ptr<const uvec>(new uvec());
  }
  return std::unique_ptr<const uvec>(new uvec(reinterpret_cast<arma::uword*>(INTEGER(int_vector)),
                                              Rf_length(int_vector), false, true));
}

template<typename InputIterator>
SEXP WrapList(const CoefsPtrList& list, const std::string& other_slot, InputIterator other) noexcept {
  Rcpp::List r_list;
  for (auto&& element : list) {
    if (element) {
      auto coef_list = Rcpp::List::create(Rcpp::Named("intercept") = element->intercept,
                                          Rcpp::Named("beta") = WrapSparseVector(element->beta));
      coef_list.push_back(*other++, other_slot);
      r_list.push_back(coef_list);
    } else {
      r_list.push_back(R_NilValue);
      ++other;
    }
  }
  return r_list;
}

SEXP WrapList(const CoefsPtrList& list) noexcept {
  Rcpp::List r_list;
  for (auto&& element : list) {
    if (element) {
      auto coef_list = Rcpp::List::create(Rcpp::Named("intercept") = element->intercept,
                                          Rcpp::Named("beta") = WrapSparseVector(element->beta));
      r_list.push_back(coef_list);
    } else {
      r_list.push_back(R_NilValue);
    }
  }
  return r_list;
}

// SEXP WrapList(const std::forward_list<double>& list) noexcept {
//   Rcpp::List r_list;
//   for (auto&& element : list) {
//     r_list.push_back(Rcpp::wrap(element));
//   }
//   return r_list;
// }

//! Wrap a sparse vector into a Matrix::sparseVector object
template <typename T>
SEXP WrapSparseVector(const arma::SpCol<T>& svec) {
  const int  RTYPE = Rcpp::traits::r_sexptype_traits<T>::rtype;

  // important: update internal state of SpMat object
  svec.sync();
  auto length = Rcpp::IntegerVector::create(svec.n_elem);

  // copy the data into R objects
  const Rcpp::Vector<RTYPE> values(svec.values, svec.values + svec.n_nonzero);
  Rcpp::IntegerVector rowind(svec.row_indices, svec.row_indices + svec.n_nonzero);

  // the sparseVector uses 1-based row indices.
  for (arma::uword i = 0; i < svec.n_nonzero; ++i) {
    rowind[i] += 1;
  }

  Rcpp::S4 r_sparse_vector("dsparseVector");
  r_sparse_vector.slot("length") = length;
  r_sparse_vector.slot("i") = rowind;
  r_sparse_vector.slot("x") = values;
  return r_sparse_vector;
}

}  // namespace
