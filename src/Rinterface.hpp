//
//  Rinterface.hpp
//  fastplasso
//
//  Created by David Kepplinger on 2016-02-03.
//  Copyright © 2016 David Kepplinger. All rights reserved.
//

#ifndef Rinterface_hpp
#define Rinterface_hpp

#include "config.h"
#include <RcppArmadillo.h>

extern "C" void R_init_fastplasso(DllInfo *dll);


/**
 *
 *
 * @param x         numeric The transpose of the numeric X matrix (size `nvar` x `nobs`)
 * @param y         numeric The numeric y vector (size `nobs`)
 * @param intercept integer Should an intercept be estimated be done (1=yes, 0=no)
 * @param keep      integer What steps (nr. of active predictors) to keep. If empty (length=0), keep all steps.
 * @param lambda    numeric What steps (in terms of the regularizatin parameter lambda) to keep,
 *                          additionally to the ones kept for `keep`. If empty, no additional
 *                          steps are retained.
 * @param options   list    A list with options for the algorithm
 *
 * @return List Returns a list with two elements:
 *      lasso_coefficients: sparse matrix (dgCMatrix) with lasso coefficient estimates
 *      plasso_coefficients: sparse matrix (dgCMatrix) with plasso coefficient estimates
 *      lambda_seq: sequence of lambda values pertaining to `lasso_coefficients`
 */

RcppExport SEXP C_fastplasso(
    SEXP x,
    SEXP y,
    SEXP intercept,
    SEXP keep,
    SEXP lambda,
    SEXP options
);

#endif /* Rinterface_hpp */
