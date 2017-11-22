//
//  LassoEstimator.cpp
//  fastplasso
//
//  Created by David Kepplinger on 2016-01-31.
//  Copyright © 2016 David Kepplinger. All rights reserved.
//  Parts of the augmented LARS algorithm are Copyright (C) Andreas Alfons <alfons@ese.eur.nl>
#include "config.h"
#include <RcppArmadillo.h>
#include <cfloat>
#include <vector>
#include <forward_list>
#include <algorithm>

#include <Rmath.h>

#include "LassoEstimator.hpp"


#define ARMA_UVEC_VIEW(std_x) arma::uvec(std_x.data(), (uword) std_x.size(), false, true)
#define ARMA_UROWVEC_VIEW(std_x) arma::urowvec(std_x.data(), (uword) std_x.size(), false, true)
#define ARMA_VEC_VIEW(std_x) arma::vec(std_x.data(), (uword) std_x.size(), false, true)

#ifdef STL_ERASE_CONSTITERATOR_BUG
    #define CONST_CAST_ITERATOR(const_it, container) (container.begin() + (const_it - container.cbegin()))
#else
    #define CONST_CAST_ITERATOR(const_it, container) const_it
#endif

using namespace arma;

/**
 * Static inline functions only used in this compile unit
 */
static inline sword sign(const double x);

/**
 * Erase the element at `from` from the vector `obj`. The order is not preserved!
 * The `from` iterator will afterwards point to the next element!
 */
static inline void erase(
    std::vector<uword>& obj,
    const std::vector<uword>::const_iterator& from
);

static inline sp_mat make_sp_coef(
    std::vector<uword>& indices,
    std::vector<double>& values,
    const bool intercept,
    const uword nrows
);

static inline double find_step_gram(
    const double cor_active_y,
    const vec& cor_y,
    const std::vector<uword>& inactive,
    const double cor_active_equi,
    const vec& cor_equi_v,
    const double eps
);

static inline double find_step_nogram(
    const double cor_active_y,
    const vec& cor_y,
    const std::vector<uword>& inactive,
    const double cor_active_equi,
    const vec& cor_inactive_equi_v,
    const double eps
);

static inline void find_drops(
    uvec &drops,
    const vec& active_beta,
    const vec& w,
    const double eps,
    double& step
);

static inline void downdate_cholesky(
    const uvec& drops,
    mat *const L,
    uword& rank
);

static inline void update_cholesky_gram(
    mat *L,
    uword &rank_L,
    const uword new_pred,
    const mat& gram_mat,
    std::vector<uword>& active,
    const double eps
);

static inline void update_cholesky_nogram(
    mat *L,
    uword &rank_L,
    const uword new_pred,
    const mat& x,
    std::vector<uword>& active,
    const double eps
);


/****************************************************************************
 *
 * LASSO using the Least Angular Regression (LARS) method
 *
 ***************************************************************************/

LassoEstimator::LassoEstimator(const mat &x, const vec &y, const bool intercept, const double eps, const bool use_gram) :
    x_orig(x), y_orig(y), est_intercept(intercept), eps(eps), use_gram(use_gram)
{
}


LassoEstimator::~LassoEstimator()
{}


void LassoEstimator::compute_full_path(const std::vector<uword>& keep_active, const std::vector<double>& keep_lambda)
{
    /*
     * START of fastLasso algorithm from Andreas Alfons from
     * R package robustHD
     */
    const uword n = this->x_orig.n_rows;
    const uword p = this->x_orig.n_cols;
    const bool apply_filter = (keep_active.size() > 0) || (keep_lambda.size() > 0);

    uword j;
    sword ri;

    this->mean_y = 0;
    double max_cor;
    double lambda;
    double tmp;

    vec cor_y;
    mat chol_gram;
    uword rank_chol_gram = 0;
    uword max_active = std::min(n - this->est_intercept, p);
    uword remaining_usable_variables = p;
    uvec drops;
    std::vector<double> active_coef_vals;
    std::vector<double> cor_signs;
    std::vector<uword> active;
    std::vector<uword> inactive;
    auto keep_active_it = keep_active.cbegin();
    auto keep_lambda_it = keep_lambda.cbegin();

    /*
     * Center response if requested
     * (the predictors are already centered)
     */
    if (this->est_intercept) {
    	this->mean_y = mean(this->y_orig);
    	this->y = this->y_orig - this->mean_y;

		this->mean_x = mean(this->x_orig, 0);
        this->x = this->x_orig.each_row() - this->mean_x;
    } else {
        this->y = this->y_orig;
        this->x = this->x_orig;
        this->mean_x.zeros(p);
    }

    /*
     * Initialize inactive set. At the beginng, all predictors are inactive.
     */
    inactive.resize(p);
    for (j = 0; j < p; ++j) {
        inactive[j] = j;
    }

    /*
     * Reserve enough space for the other vectors as well.
     */
    active.reserve(p);
    active_coef_vals.reserve(p);
    cor_signs.reserve(p);

    const mat gram_mat = (this->use_gram ? (this->x.t() * this->x) : mat());

    cor_y = this->x.t() * this->y;

    /*
     * The first solution is always the zero-vector and an intercept
     */
    max_cor = norm(cor_y, "inf");
    this->lambda_seq.push_front(max_cor / n);

    if (this->est_intercept) {
        const vec::fixed<1> mean_y_vec { this->mean_y };
        const umat::fixed<2, 1> locations {0, 0};
        this->lasso_coefs.push_front(sp_mat(
            locations,
            mean_y_vec,
            p + 1,
            1,
            false,
            false
        ));
    } else {
        this->lasso_coefs.push_front(sp_mat(p + 1, 1));
    }

    if (p == 1) {
        /*
         * special case of only one variable (with sufficiently large norm)
         * set maximum step size in the direction of that variable
         */
        double max_step = cor_y[0];
        if (max_step < 0) {
            max_step = -max_step; // absolute value
        }

        /* compute coefficients for least squares solution */
        vec::fixed<2> beta_ols { 0, norm(this->x.unsafe_col(0)) } ;
        beta_ols[1] = as_scalar(dot(this->x.unsafe_col(0), this->y) / (beta_ols[1] * beta_ols[1]));
    
        if (this->est_intercept) {
            beta_ols[0] = this->mean_y - this->mean_x[0] * beta_ols[1];
        }

        const umat::fixed<2, 2> locations { {0, 1}, {0, 0} };

        this->lambda_seq.push_front(std::abs(cor_y(0)));
        this->lasso_coefs.push_front(sp_mat(
            locations,
            beta_ols,
            p + 1,
            1,
            false,
            false
        ));

        return;
    }

    while (active.size() < max_active) {
        if (drops.n_elem == 0) {
            auto inactive_it = inactive.cbegin();
            while (inactive_it != inactive.cend()) {
                if (max_cor - eps > std::abs(cor_y(*inactive_it))) {
                    /* This one won't be activated -- skip */
                    ++inactive_it;
                    continue;
                }

                if (this->use_gram) {
                    update_cholesky_gram(&chol_gram, rank_chol_gram, *inactive_it, gram_mat, active, this->eps);
                } else {
                    update_cholesky_nogram(&chol_gram, rank_chol_gram, *inactive_it, this->x, active, this->eps);
                }

                if (rank_chol_gram == active.size()) {
                    /*
                     * singularity: drop variable for good
                     * --> - decrease number of usable variables
                     *     - adjust maximum number of active variables
                     */
                    --remaining_usable_variables;
                    if(remaining_usable_variables < max_active) {
                        max_active = remaining_usable_variables;
                    }
                } else {
                    /*
                     * no singularity: add variable to active set
                     */
                    active.push_back(*inactive_it);
                    /*
                     * keep track of sign of correlation for new active variable
                     */
                    cor_signs.push_back(sign(cor_y(*inactive_it)));
                }

                /* Remove variable from the inactive set. */
                erase(inactive, inactive_it);
            }
        }

        /*
         * Prepare for computation of step size
         */
        const vec b = solve(trimatl(chol_gram), ARMA_VEC_VIEW(cor_signs));
        vec w = solve(trimatu(chol_gram), b);
        /* correlation of active variable with equiangular vector: */
        const double cor_active_equi = 1 / sqrt(dot(w, ARMA_VEC_VIEW(cor_signs)));

        /*
         * Coefficients of active variables in linear combination forming the
         * equiangular vector.
         *
         * Note that this has the right signs
         */
        w *= cor_active_equi;

        const vec equiangular_vec = (!this->use_gram ? (this->x.cols(ARMA_UVEC_VIEW(active)) * w) : vec());
        /* correlations between the equiangular vector and
         *  - all variables (if we use the gram matrix)
         *  - inactive variables (if we don't use the gram matrix)
         */
        const vec cor_equi_v = (this->use_gram ?
            (gram_mat.cols(ARMA_UVEC_VIEW(active)) * w) :
            static_cast<vec>(this->x.cols(ARMA_UVEC_VIEW(inactive)).t() * equiangular_vec)
        );

        /* compute step size in equiangular direction */
        double step;
        if (active.size() < max_active) {
            if (this->use_gram) {
                /*
                 * compute step size in the direction of the equiangular vector
                 */
                step = find_step_gram(max_cor, cor_y, inactive, cor_active_equi, cor_equi_v, this->eps);
            } else {
                /* compute step size in the direction of the equiangular vector */
                step = find_step_nogram(max_cor, cor_y, inactive, cor_active_equi, cor_equi_v, this->eps);
            }
        } else {
            /* last step: take maximum possible step */
            step = max_cor / cor_active_equi;
        }

        /*
         * Adjust step size if any sign changes and drop corresponding variables
         */
        active_coef_vals.resize(active.size(), 0);
        find_drops(drops, ARMA_VEC_VIEW(active_coef_vals), w, this->eps, step);

        /*
         * Compute new coefficients
         */
        ARMA_VEC_VIEW(active_coef_vals) += step * w;

        /*
         * Update correlations
         */
        if (this->use_gram) {
            /*
             * Here we also need the correlation for active variables, since they may be
             * dropped at a later stage
             */
            cor_y -= step * cor_equi_v;
        } else {
            this->y -= step * equiangular_vec;	// take step in equiangular direction
            cor_y = this->x.t() * this->y;
        }

        /*
         * Drop variables if necessary
         */
        if (drops.n_elem > 0) {
            /*
             * Downdate Cholesky decomposition `L`
             */
            downdate_cholesky(drops, &chol_gram, rank_chol_gram);
            /* mirror lower triangular part */
            chol_gram = symmatu(chol_gram);

            /*
             * add dropped variables to inactive set and make sure
             * coefficients are 0
             */
            for (ri = drops.n_elem - 1; ri >= 0; --ri) {
                auto active_it = active.cbegin() + drops[ri];
                active_coef_vals.erase(active_coef_vals.begin() + drops[ri]);
                cor_signs.erase(cor_signs.begin() + drops[ri]);
                inactive.push_back(*active_it);
                active.erase(CONST_CAST_ITERATOR(active_it, active));
            }
        }

        /* Find new maximum correlation */
        max_cor = this->eps;
        for (auto inactive_it = inactive.cbegin(); inactive_it != inactive.cend(); inactive_it++) {
            tmp = std::abs(cor_y(*inactive_it));
            if (max_cor < tmp) {
                max_cor = tmp;
            }
        }

        /*
         * add current coefs to list
         */
        bool add_to_list = !apply_filter;
        lambda = max_cor / n;

        if (apply_filter) {
            while (keep_active_it != keep_active.cend() && active.size() > *keep_active_it) {
                ++keep_active_it;
            }
            while (keep_lambda_it != keep_lambda.cend() && lambda < *keep_lambda_it) {
                ++keep_lambda_it;
                add_to_list = true;
            }

            /*
             * The number of active variables is larger than all `keep_active` and lambda is smaller
             * then all `keep_lambda`.
             * --> We can stop!
             */
            if (!add_to_list) {
                if (keep_active_it == keep_active.cend()) {
                    if (keep_lambda_it == keep_lambda.cend()) {
                        break;
                    }
                } else {
                    add_to_list = (active.size() == *keep_active_it);
                }
            }
        }

        if (add_to_list) {
            this->lambda_seq.push_front(lambda);
            this->lasso_coefs.push_front(make_sp_coef(active, active_coef_vals, this->est_intercept, p));
            if (this->est_intercept) {
                (*this->lasso_coefs.begin())(0) = this->mean_y -
                    as_scalar(this->mean_x.cols(ARMA_UVEC_VIEW(active)) * ARMA_VEC_VIEW(active_coef_vals));
            }
        }
    }
}


sp_mat LassoEstimator::get_lasso_estimates() const
{
    uword non_zero_elements = 0;
    uword num_cols = 0;
    std::vector<uword> rowind;
    std::vector<uword> colptr;
    std::vector<double> values;

    /* Determine the total number of non-zero elements */
    for (auto coef_it = this->lasso_coefs.cbegin(); coef_it != this->lasso_coefs.cend(); ++coef_it) {
        non_zero_elements += coef_it->n_nonzero;
        ++num_cols;
    }

    colptr.reserve(num_cols + 1);
    rowind.resize(non_zero_elements);
    values.resize(non_zero_elements);

    /* Create rowind, colptr, and values */
    colptr.push_back(0);
    auto rowind_it = rowind.begin();
    auto values_it = values.begin();

    for (auto coef_it = this->lasso_coefs.cbegin(); coef_it != this->lasso_coefs.cend(); ++coef_it) {
        const sp_mat& current_coef = *coef_it;
        std::copy(current_coef.row_indices, current_coef.row_indices + current_coef.n_nonzero, rowind_it);
        std::copy(current_coef.begin(), current_coef.end(), values_it);
        colptr.push_back(colptr.back() + current_coef.n_nonzero);
//        std::copy(coef_it->row_indices, coef_it->row_indices + coef_it->n_nonzero, rowind_it);
//        std::copy(coef_it->begin(), coef_it->end(), values_it);
//        colptr.push_back(colptr.back() + coef_it->n_nonzero);

        rowind_it += coef_it->n_nonzero;
        values_it += coef_it->n_nonzero;
    }

    return sp_mat(
        ARMA_UVEC_VIEW(rowind),
        ARMA_UVEC_VIEW(colptr),
        ARMA_VEC_VIEW(values),
        this->lasso_coefs.begin()->n_rows,
        num_cols
    );
}


sp_mat LassoEstimator::get_postlasso_estimates() const
{
    const vec y_centered = this->y_orig - this->mean_y;
    uword num_cols = 0;
    uword non_zero_elements = 0;
    std::vector<uword> rowind;
    std::vector<uword> colptr;
    std::vector<double> values;

    /* Determine the total number of non-zero elements */
    for (auto coef_it = this->lasso_coefs.cbegin(); coef_it != this->lasso_coefs.cend(); ++coef_it) {
        non_zero_elements += coef_it->n_nonzero;
        ++num_cols;
    }

    colptr.reserve(num_cols + 1);
    rowind.resize(non_zero_elements);
    values.resize(non_zero_elements);

    /* Create rowind, colptr, and values */
    non_zero_elements = 0;
    colptr.push_back(0);
    auto rowind_it = rowind.begin();
    auto values_it = values.begin();

    for (auto coef_it = this->lasso_coefs.cbegin(); coef_it != this->lasso_coefs.cend(); ++coef_it) {
        /* Check if the current active set is a duplicate of the previous active set */
        if (rowind_it != rowind.begin()) {
            if (std::equal(
                    coef_it->row_indices,
                    coef_it->row_indices + coef_it->n_nonzero,
                    rowind_it - coef_it->n_nonzero  /* this is guaranteed to be a valid iterator since the nr. of non-zero elements is <= to the previous nr */
                )) {
                continue;
            }
        }

        /* Copy/append row indices and column pointer */
        std::copy(coef_it->row_indices, coef_it->row_indices + coef_it->n_nonzero, rowind_it);
        colptr.push_back(colptr.back() + coef_it->n_nonzero);

        /* Re-estimate active coefficients using OLS */
        if (coef_it->n_nonzero > this->est_intercept) {
            vec plasso_coefs(&*(values_it + this->est_intercept), coef_it->n_nonzero - this->est_intercept, false, true);
            const uvec active_variables(&*(rowind_it + this->est_intercept), coef_it->n_nonzero - this->est_intercept, false, true);
            solve(plasso_coefs, this->x.cols(active_variables - 1), y_centered);
            if (this->est_intercept) {
                *values_it = this->mean_y - as_scalar(this->mean_x.cols(active_variables - 1) * plasso_coefs);
            }
        } else {
            std::copy(coef_it->begin(), coef_it->end(), values_it);
        }

        rowind_it += coef_it->n_nonzero;
        values_it += coef_it->n_nonzero;
        non_zero_elements += coef_it->n_nonzero;
    }

    rowind.resize(non_zero_elements);
    values.resize(non_zero_elements);

    return sp_mat(
        ARMA_UVEC_VIEW(rowind),
        ARMA_UVEC_VIEW(colptr),
        ARMA_VEC_VIEW(values),
        this->lasso_coefs.begin()->n_rows,
        (uword) colptr.size() - 1
    );
}


/****************************************************************************
 *
 * Static helper functions
 *
 ***************************************************************************/



/**
 * get the sign of the double x (either -1 if x < 0, +1 if x > 0, 0 if x == 0)
 *
 * x ... the number to compute the sign from
 */
static inline sword sign(const double x) {
	return (x > 0) - (x < 0);
}


/**
 * adjust step size if any sign changes before the designated step size,
 * and return the corresponding variables to be dropped
 *
 * drops ......... vector of indices which will be dropped (OUT parameter)
 * active_beta ... coefficients of active variables
 * w ............. coefficients of active variables in linear combination forming
 *                 the equiangular vector
 * eps ........... small numerical value (effective zero)
 * step .......... step size in direction of equiangular vector (OUT parameter)
 */
static inline void find_drops(
    uvec& drops,
    const vec& active_beta,
    const vec& w,
    const double eps,
    double& step
)
{
	/*
     * for each variable, compute step size where sign change would take place,
	 * and keep track of indices of variables that are potentially dropped
     */
    double smallestPositive = 0;
	vec steps = -active_beta / w;
	drops = find(steps > eps);
	if(drops.n_elem > 0) {
		/*
         * check if sign change occurs before the designated step size
		 * if so, adjust step size and find variables to be dropped
         */
		steps = steps.elem(drops);
		smallestPositive = steps.min();
		if (smallestPositive < step) {
			step = smallestPositive;
			drops = drops.elem(find(steps < smallestPositive + eps));
		} else {
            drops.reset();
        }
	}
    /*
     * if there are no sign changes or sign change would occur after the
	 * designated step size, drops is an empty vector
     */
}


static inline void update_cholesky_gram(
    mat *const L,
    uword &rank_L,
    const uword new_pred,
    const mat& gram_mat,
    std::vector<uword>& active,
    const double eps
)
{
    /*
     * update Cholesky L of Gram matrix of active variables
     */

    const vec x_new_pred = gram_mat.unsafe_col(new_pred);
    const double new_x = x_new_pred(new_pred);

    if (active.size() == 0) {
        /* no active variables, L is empty */
        L->set_size(1, 1);
        (*L)(0) = sqrt(new_x);
        rank_L = 1;
    } else {
        vec l = solve(trimatl(*L), x_new_pred.elem(ARMA_UVEC_VIEW(active)));
        vec::fixed<1> tmp { norm(l) };
        tmp[0] = new_x - tmp[0] * tmp[0];

        /*
         * check if L is machine singular
         */
        if (tmp[0] > eps) {
            /*
             * no singularity: update Cholesky L
             */
            tmp[0] = sqrt(tmp[0]);
            l.insert_rows((uword) active.size(), tmp);
            ++rank_L;

            /*
             * add new row and column to Cholesky L
             * this is a little trick: sometimes we need
             * lower triangular matrix, sometimes upper
             * hence we define a quadratic matrix and use
             * triangularView() to interpret the matrix in
             * correct way
             */
            L->resize((uword) active.size() + 1, (uword) active.size() + 1);
            L->col((uword) active.size()) = l;
            L->row((uword) active.size()) = l.t();
        }
    }
}

static inline void update_cholesky_nogram(
    mat *const L,
    uword &rank_L,
    const uword new_pred,
    const mat& x,
    std::vector<uword>& active,
    const double eps
)
{
    /*
     * update Cholesky L of Gram matrix of active variables
     */

    const vec x_new_pred = x.unsafe_col(new_pred);
    const double norm_new_x = norm(x_new_pred);
    const double new_x = norm_new_x * norm_new_x;

    if (active.size() == 0) {
        /* no active variables, L is empty */
        L->set_size(1, 1);
        (*L)(0) = norm_new_x;
        rank_L = 1;
    } else {
        vec l = solve(trimatl(*L), x.cols(ARMA_UVEC_VIEW(active)).t() * x_new_pred);
        vec::fixed<1> tmp { norm(l) };
        tmp[0] = new_x - tmp[0] * tmp[0];

        /*
         * check if L is machine singular
         */
        if (tmp[0] > eps) {
            /*
             * no singularity: update Cholesky L
             */
            tmp[0] = sqrt(tmp[0]);
            l.insert_rows((uword) active.size(), tmp);
            ++rank_L;

            /*
             * add new row and column to Cholesky L
             * this is a little trick: sometimes we need
             * lower triangular matrix, sometimes upper
             * hence we define a quadratic matrix and use
             * triangularView() to interpret the matrix in
             * correct way
             */
            L->resize((uword) active.size() + 1, (uword) active.size() + 1);
            L->col((uword) active.size()) = l;
            L->row((uword) active.size()) = l.t();
        }
    }
}

/*
 * downdate Cholesky L
 */
static inline void downdate_cholesky(
    const uvec& drops,
    mat *const L,
    uword& rank_L
)
{
    double a, b, tau, s, c;
    uword i, j, drop;
    sword ri;

    for(ri = drops.n_elem - 1; ri >= 0; --ri) {
        /* variables need to be dropped in descending order */
        drop = drops(ri);	// index with respect to active set

        /*
         * modify upper triangular part as in R package 'lars'
         * simply deleting columns is not enough, other computations
         * necessary but complicated due to Fortran code
         */
        L->shed_col(drop);
        for(i = drop; i < L->n_cols; ++i) {
            a = L->at(i, i);
            b = L->at(i + 1, i);

            if(b != 0.0) {
                /* compute the rotation */
                if(std::abs(b) > std::abs(a)) {
                    tau = -a / b;
                    s = 1.0 / sqrt(1.0 + tau * tau);
                    c = s * tau;
                } else {
                    tau = -b / a;
                    c = 1.0 / sqrt(1.0 + tau * tau);
                    s = c * tau;
                }

                /*
                 * update 'L'
                 */
                L->at(i,i) = c * a - s * b;
                for(j = i + 1; j < L->n_cols; ++j) {
                    a = L->at(i, j);
                    b = L->at(i + 1, j);
                    L->at(i, j) = c * a - s * b;
                    L->at(i + 1, j) = s * a + c * b;
                }
            }
        }

        L->shed_row(L->n_cols);
        --rank_L;
    }
}

static inline sp_mat make_sp_coef(
    std::vector<uword>& indices,
    std::vector<double>& values,
    const bool intercept,
    const uword nrows
)
{
    uvec ordered_rowind(static_cast<uword>(indices.size() + intercept));
    vec ordered_values(static_cast<uword>(indices.size() + intercept));
    const uvec::fixed<2> colptr { 0, static_cast<uword>(values.size() + 1) };

    std::copy(indices.cbegin(), indices.cend(), ordered_rowind.memptr() + intercept);
    std::copy(values.cbegin(), values.cend(), ordered_values.memptr() + intercept);

    ++ordered_rowind;

    if (intercept) {
        ordered_rowind[0] = 0;
        ordered_values[0] = 1;
    }

    const uvec order = sort_index(ordered_rowind);

    return sp_mat(
        ordered_rowind(order),
        colptr,
        ordered_values(order),
        nrows + 1,
        1
    );
}


/**
 * compute step size in the direction of the equiangular vector when all correlations are available
 *
 * cor_active_y ...... correlation of active variable with current response
 * cor_y ............. correlations of all variables with current response
 * inactive .......... inactive variables
 * cor_active_equi ... correlation of active variable with equiangular vector
 * cor_equi_v ........ correlations of all variables with equiangular vector
 * eps ............... small numerical value (effective zero)
 */
static inline double find_step_gram(
    const double cor_active_y,
    const vec& cor_y,
    const std::vector<uword>& inactive,
    const double cor_active_equi,
    const vec& cor_equi_v,
    const double eps
)
{
    double step = cor_active_y / cor_active_equi; // maximum possible step;
    double cor_with_y, cor_with_equi_v;
    double tmp;

    for (auto inactive_it = inactive.cbegin(); inactive_it != inactive.cend(); ++inactive_it) {
        cor_with_y = cor_y(*inactive_it);
        cor_with_equi_v = cor_equi_v(*inactive_it);

        tmp = (cor_active_y - cor_with_y) / (cor_active_equi - cor_with_equi_v);

        if ((tmp > eps) && (tmp < step)) {
            step = tmp;
        }

        tmp = (cor_active_y + cor_with_y) / (cor_active_equi + cor_with_equi_v);

        if ((tmp > eps) && (tmp < step)) {
            step = tmp;
        }
    }

	return step;
}

/**
 * compute step size in the direction of the equiangular vector when only "inactvie" correlations
 * are available
 *
 * cor_active_y .......... correlation of active variable with current response
 * cor_y ................. correlations of all variables with current response
 * inactive .............. inactive variables
 * cor_active_equi ....... correlation of active variable with equiangular vector
 * cor_inactive_equi_v ... correlations of inactive variables with equiangular vector
 * eps ................... small numerical value (effective zero)
 */
static inline double find_step_nogram(
    const double cor_active_y,
    const vec& cor_y,
    const std::vector<uword>& inactive,
    const double cor_active_equi,
    const vec& cor_inactive_equi_v,
    const double eps
)
{
    double step = cor_active_y / cor_active_equi;      // maximum possible step;
    double cor_with_y;
    double tmp;

    auto cor_inact_it = cor_inactive_equi_v.begin();
    for (auto inactive_it = inactive.cbegin(); inactive_it != inactive.cend(); ++inactive_it, ++cor_inact_it) {
        cor_with_y = cor_y(*inactive_it);

        tmp = (cor_active_y - cor_with_y) / (cor_active_equi - *cor_inact_it);

        if ((tmp > eps) && (tmp < step)) {
            step = tmp;
        }

        tmp = (cor_active_y + cor_with_y) / (cor_active_equi + *cor_inact_it);

        if ((tmp > eps) && (tmp < step)) {
            step = tmp;
        }
    }

	return step;
}


static inline void erase(
    std::vector<uword>& obj,
    const std::vector<uword>::const_iterator& from
)
{
    if (from != obj.cend()) {
        auto from_write = obj.begin() + (from - obj.cbegin());
        *from_write = obj.back();
    }
    obj.pop_back();
}

